"""On-disk working saves of in-progress annotation state.

A working save is a ``working.yaml`` manifest plus a Zarr payload
(``working.zarr``) holding one sample's image, masks, objects and centerlines
before it is finalized into a sample package. Saves live under
``<workspace_root>/working-annotations/``.

Notes
-----
Three places hold working saves:

- ``<store key>/generations/<id>/``: the working copy of an open image, one
  immutable generation per save, in the recovery store
  (:mod:`ciliascope.io.workspace.recovery_store`). The store writes each
  generation through
  :func:`write_and_read_back_working_annotation_snapshot_directory` and owns
  the renames and head updates around it.
- ``current/<working_key>/``: a single mutable slot per source, keyed
  ``source-<first 24 hex digits of the source fingerprint>``
  (:func:`working_key_for_source`) and written by
  :func:`write_working_annotation_snapshot`. Finalizing moves a save found
  there to ``archive/finalized/<working_key>/<UTC timestamp>/``
  (:func:`archive_current_working_annotation_snapshot`).
- ``.pre-finalize/<source fingerprint>/<transaction id>/``: the copy
  :func:`snapshot_pre_finalize` writes before a Finalize commit, atomically
  (temporary directory, read-back, flush, then rename). Unfinalize reads it
  through ``unfinalize_with_recovery`` in
  ``ciliascope.finalization.recovery_transactions`` when the package has no
  Finalize receipt in its recovery store, and does not remove it; it stays
  until the person removes superseded copies.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import zarr

from ciliascope.contracts.channels import SpecOverrides
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.serde import require_schema
from ciliascope.data.labels import label_ids
from ciliascope.hashing import hash_bbox_as_full_canvas, hash_sample_array
from ciliascope.io.atomic import fsync_parent_best_effort
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.knowledge.markers import MarkerLibraryEntry, marker_library_entry_from_dict
from ciliascope.contracts.validators import (
    optional_positive_int,
    optional_provenance_text,
    present_text_or_none,
    require_mapping,
    require_sha256,
    require_text,
    validated_pixel_size_stated_by_channel,
)
from ciliascope.contracts.mask_schemas import get_mask_schema
from ciliascope.contracts.provenance import (
    METADATA_SOURCE_VALUES,
    MetadataSource,
    is_placeholder_provenance_text,
)
from ciliascope.contracts.sample_package import (
    OBJECT_CARDINALITIES,
    BasalBodyAnnotation,
    CiliumObject,
    CiliumPolyline,
    NucleusInstanceProvenance,
    NucleusObject,
    ObjectCardinality,
    ParentLink,
    ProducingModelIdentity,
    hash_cilium_polyline_points,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.io.package.cilium_polyline_store import write_cilium_polyline_group
from ciliascope.io.workspace.durable_fs import (
    DurabilityCapabilityError,
    ensure_directory_durably,
    ensure_path_not_reparse_point,
    flush_tree_required,
    promote_tree_durably,
)
from ciliascope.io.package.naming import utc_timestamp_token
from ciliascope.io.workspace.ciliaml_workspace import declares_ciliaml_schema
from ciliascope.io.package.source_fingerprints import (
    source_fingerprint_for_paths as source_fingerprint_for_paths,
)

WORKING_ANNOTATION_SCHEMA = "ciliascope-working-annotation-v1"
WORKING_ANNOTATIONS_DIRNAME = "working-annotations"
_SAFE_WORKING_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ALLOWED_CHANNEL_MARKER_SOURCES = {
    "inferred",
    "user_confirmed",
    "cohort_manifest",
}
WORKING_IDENTITY_FIELDS: tuple[str, ...] = ("sample_id", "slide_id", "annotator", "experiment_id")
"""Identity fields whose origin a working snapshot records beside the value."""


@dataclass(frozen=True)
class WorkingIdentitySource:
    """Where one identity value held in a working snapshot came from.

    ``source`` is a metadata-source value (a filename pattern, a sidecar, the
    loader form, ...). ``source_recipe_id`` names the pattern or folder recipe
    that produced the value when the source is recipe-based, so a sample id
    captured from a filename still reads as captured, with its recipe, after
    the working copy is reopened.
    """

    source: MetadataSource
    source_recipe_id: str | None = None

    def __post_init__(self) -> None:
        if self.source not in METADATA_SOURCE_VALUES:
            raise ValueError(
                f"identity source must be one of {list(METADATA_SOURCE_VALUES)}, "
                f"got {self.source!r}"
            )
        if self.source_recipe_id is not None:
            require_text(self.source_recipe_id, "source_recipe_id")

    def to_dict(self) -> dict[str, str]:
        payload = {"source": str(self.source)}
        if self.source_recipe_id is not None:
            payload["recipe_id"] = self.source_recipe_id
        return payload

    @classmethod
    def from_dict(cls, payload: object, *, field_name: str) -> WorkingIdentitySource:
        entry = require_mapping(payload, f"identity_sources.{field_name}")
        raw_recipe = entry.get("recipe_id")
        return cls(
            source=cast(
                MetadataSource,
                require_text(entry.get("source"), f"identity_sources.{field_name}.source"),
            ),
            source_recipe_id=None if raw_recipe is None else str(raw_recipe),
        )


@dataclass(frozen=True)
class FolderPackageMasks:
    """What the folder's package of an image recorded of its masks when a working copy was saved.

    The digests of the cilium and the nucleus mask (``None`` for a mask the
    package does not hold) and whether the package declared that the image
    has no cilia, or no nuclei, read from the package's manifest. A working
    copy carries
    them so that which of the two is later is told by what each holds, not
    by file times: while the package still records these masks, it has not
    been replaced since the working copy was saved.
    """

    cilium_mask_sha256: str | None
    nucleus_mask_sha256: str | None
    confirmed_no_cilia: bool
    confirmed_no_nuclei: bool = False


def nucleus_mask_identity(
    nucleus_mask_sha256: str | None, *, confirmed_no_nuclei: bool
) -> str | None:
    """What two records must agree on for their nucleus masks to be the same.

    Parameters
    ----------
    nucleus_mask_sha256 : str | None
        Digest of the record's nucleus mask, ``None`` when it holds none.
    confirmed_no_nuclei : bool
        Whether the record states that the field holds no nuclei.

    Returns
    -------
    str | None
        ``"no nuclei"`` when ``confirmed_no_nuclei`` is true, otherwise
        ``nucleus_mask_sha256``.

    Notes
    -----
    A field stated to hold no nuclei has an empty nucleus mask wherever the
    statement is held (the package writer refuses one holding a nucleus), but
    the package writer adds an empty mask of its own where the canvas or a
    working copy holds none, so the digests differ while the masks say the
    same thing. The statement stands for the mask then.
    """

    return "no nuclei" if confirmed_no_nuclei else nucleus_mask_sha256


@dataclass(frozen=True)
class WorkingAnnotationSnapshot:
    """One frozen working-annotation snapshot.

    The on-disk schema is **additive-only**: the reader treats a missing
    optional key as the dataclass default and ignores unknown top-level
    keys, so a field can join without a schema-version bump. The cache
    key ``filtered_nucleus_prediction_key`` that
    :class:`ciliascope.state.registries.prediction_registry.PredictionRegistry`
    holds in memory is absent from the on-disk schema because the
    persisted filtered mask is a recomputable baseline, not a cached
    artifact: the next filter read after a reopen recomputes the key
    from the raw predicted mask under the current filter parameters.
    """

    sample_id: str
    working_key: str
    source_fingerprint: str
    saved_at: datetime
    image: np.ndarray
    slide_id: str | None = None
    experiment_id: str | None = None
    mask_schema_id: str | None = None
    cilium_mask: np.ndarray | None = None
    nucleus_mask: np.ndarray | None = None
    predicted_cilium_mask: np.ndarray | None = None
    predicted_nucleus_mask: np.ndarray | None = None
    filtered_nucleus_prediction_mask: np.ndarray | None = None
    imported_cilium_masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    cilium_imported_from_prediction_source: Mapping[str, Any] | None = None
    cilium_imported_from_prediction_source_key_present: bool | None = None
    cilium_imported_from_prediction_preserves_on_rerun: bool = True
    imported_nucleus_masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    nucleus_imported_from_prediction_source: Mapping[str, Any] | None = None
    nucleus_imported_from_prediction_source_key_present: bool | None = None
    nucleus_objects: tuple[NucleusObject | Mapping[str, Any], ...] = ()
    nucleus_object_masks: Mapping[int, BBoxMask] = field(default_factory=dict)
    cilium_objects: tuple[CiliumObject | Mapping[str, Any], ...] = ()
    cilium_object_masks: Mapping[int, BBoxMask] = field(default_factory=dict)
    parent_links: tuple[ParentLink, ...] = ()
    basal_body_annotations: tuple[BasalBodyAnnotation, ...] = ()
    cilium_polylines: tuple[CiliumPolyline, ...] = ()
    prediction_source_model_ids: Mapping[str, str] = field(default_factory=dict)
    prediction_source_model_identities: Mapping[str, ProducingModelIdentity] = field(
        default_factory=dict
    )
    prediction_settings_by_type: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    source_paths: Mapping[str, str] = field(default_factory=dict)
    overlay_derived: bool = False
    overlay_source_planes: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    source_plane_count: int | None = None
    channel_marker_ids: Mapping[str, str] = field(default_factory=dict)
    channel_marker_sources: Mapping[str, str] | str | None = None
    channel_source_plane_indices: Mapping[str, int] = field(default_factory=dict)
    deferred_contested_indices: tuple[int, ...] = ()
    pixel_size_um: float | None = None
    pixel_size_source: str | None = None
    # The other sources the pixel size was compared with, and how far apart
    # they were when that exceeded their rounding: the image's metadata for a
    # value typed and kept over it. A package written after this working
    # copy is restored records them, as one written before it does.
    pixel_size_cross_checked_sources: tuple[str, ...] = ()
    pixel_size_cross_check_drift_um_per_px: float | None = None
    # The value each of those sources states, keyed by source.
    pixel_size_cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    # What each channel file of the image states, by the channel's position,
    # for channel files that do not state one pixel size; empty when they do.
    # A package written after this working copy is restored records it as
    # ``pixel_size_um_stated_by_channel``, whether or not the files are at
    # hand then.
    pixel_size_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] = ()
    # The length-bound record of the prediction the cilia came from, and
    # whether they were edited by hand since it, as a package carries them;
    # both ``None`` when the cilia came from no bounded prediction.
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    cilium_filter_state: Mapping[str, Any] = field(default_factory=dict)
    nucleus_filter_state: Mapping[str, Any] = field(default_factory=dict)
    cohort_metadata: Mapping[str, Any] = field(default_factory=dict)
    cohort_metadata_sources: Mapping[str, str] = field(default_factory=dict)
    annotator: str | None = None
    identity_sources: Mapping[str, WorkingIdentitySource] = field(default_factory=dict)
    """Origin of ``sample_id``, ``slide_id``, ``annotator`` and ``experiment_id``.

    Keyed by field name and present only for fields that carry a value with a
    known origin. A manifest without an ``identity_sources`` key reads as no
    entries, and a reopen then reports those values as unattested rather than
    as typed by hand.
    """
    dirty_revision: int | None = None
    confirmed_no_cilia: bool = False
    """Annotator confirmed this field of view genuinely contains no cilia.

    Distinguishes a true-negative field (cells present, zero cilia, a valid
    training example) from an unfinished one. Set only through Save for training's
    explicit confirmation when the cilium mask exists but is empty; never
    inferred from an empty mask alone, which would conflate the two.
    """
    confirmed_no_nuclei: bool = False
    """Annotator stated this field of view holds no nuclei.

    Set only through Save for training's explicit statement, while the
    nucleus mask is absent or empty; it makes the empty nucleus mask complete
    and records every cilium as an orphan when the field is finalized.
    """
    object_cardinality: ObjectCardinality = "one_per_nucleus"
    """Declared relationship cardinality used while linking this field."""
    spec_overrides: SpecOverrides = field(default_factory=SpecOverrides)
    """The person's exceptions for this image: the channel named as the one
    the cilium model reads, and whether basal-body suggestions are skipped.

    A package written from this snapshot records them, so an image whose
    masks are kept in a package keeps them too."""
    source_lab: str | None = None
    """The lab the package this field was opened from names as its sender.

    Held here so a package written from the working copy names that lab
    again; ``None`` when the package named none or the field was never a
    package.
    """
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    """Marker definitions the package this field was opened from carried.

    A received package carries the definition of each bound marker the
    built-in library lacks; holding them here lets a package written from
    this working copy carry them again on a machine that never declared them.
    """
    folder_package_recorded: bool = False
    """Whether this snapshot records the folder's package of the image as it was when saved.

    ``False`` for an image not opened from a folder, for a package that
    could not be read, and for a manifest without a ``folder_package``
    key."""
    folder_package_masks: FolderPackageMasks | None = None
    """The folder's package of the image when the snapshot was saved
    (:class:`FolderPackageMasks`); ``None`` with ``folder_package_recorded``
    when the folder had no package of it."""

    def instance_inventory(self) -> WorkingAnnotationInventory:
        """Count the annotated instances this snapshot captured.

        Reports what a working-copy save actually wrote, so a checkpoint
        holding only nucleus work reads as zero cilia rather than a bare
        success. For an instance mask each count is the union of the per-object
        mask ids (the canonical truth) and the distinct non-zero labels of the
        integer projection, so a projection-only mask not yet backed by object
        masks is still counted. A semantic mask (a multi-class encoding or
        a cilium/nucleus binary) carries class labels, not instance ids, so the
        cilium count comes from the object-backed masks alone and the inventory
        flags the mask as semantic rather than reporting a class count as an
        instance count. A link is a record that names a parent nucleus; a
        record of a cilium without one (an orphan mark, no nucleus in range,
        a withdrawn parent) is not counted as a link.
        """

        cilium_is_semantic = self._cilium_mask_is_semantic()
        cilium_projection = None if cilium_is_semantic else self.cilium_mask
        # Only the cilium mask needs a semantic guard. The nucleus mask in a
        # working snapshot is always an instance projection: the nucleus is the
        # companion target, hardwired to the nucleus-instance schema, and the
        # semantic schemas only ever reach this snapshot through the primary
        # cilium slot. So the nucleus projection labels are always instance ids.
        return WorkingAnnotationInventory(
            cilia=_instance_count(cilium_projection, self.cilium_object_masks),
            nuclei=_instance_count(self.nucleus_mask, self.nucleus_object_masks),
            links=sum(
                1 for link in self.parent_links if link.parent_nucleus_id is not None
            ),
            cilium_is_semantic=cilium_is_semantic,
        )

    def _cilium_mask_is_semantic(self) -> bool:
        """Whether the captured cilium mask encodes semantic classes, not instances."""

        if self.cilium_mask is None or self.mask_schema_id is None:
            return False
        try:
            return get_mask_schema(self.mask_schema_id).foreground_kind != "instance"
        except KeyError:
            return False


def detach_snapshot_for_memory(
    snapshot: WorkingAnnotationSnapshot,
) -> WorkingAnnotationSnapshot:
    """Return an independent in-memory copy a later edit cannot mutate.

    Parameters
    ----------
    snapshot : WorkingAnnotationSnapshot
        Snapshot captured from the open image's live state.

    Returns
    -------
    WorkingAnnotationSnapshot
        A copy whose every field except ``image`` is deep-copied, with every
        NumPy array reachable from it marked read-only.

    Notes
    -----
    A working-copy restore that keeps the checkpoint in memory (rather than
    round-tripping it through disk) must hold arrays the live editing state
    cannot reach back into. The mask projections a brush stroke edits in
    place, and the per-object masks, share their array buffers with the live
    state at capture time; without a copy a stroke after capture would
    silently rewrite the checkpoint and a restore would be a no-op. The disk
    path gets this independence because serialization copies; this is the
    in-memory equivalent.

    The image is the one array shared by reference: annotation never mutates
    the source image, only masks and derived state, so copying it would only
    duplicate the largest buffer for no safety gain. It is marked read-only
    in place, so the caller's own image array also becomes read-only. Every
    other field is deep-copied, which detaches the mask projections, the
    per-object ``BBoxMask`` buffers, the prediction masks, and the mutable
    record containers in one pass.
    """

    detached = {
        f.name: copy.deepcopy(getattr(snapshot, f.name))
        for f in fields(snapshot)
        if f.name != "image"
    }
    _mark_arrays_read_only(snapshot.image)
    for value in detached.values():
        _mark_arrays_read_only(value)
    return replace(snapshot, **detached)


def _mark_arrays_read_only(value: object, seen: set[int] | None = None) -> None:
    """Recursively freeze every NumPy buffer reachable from ``value``."""

    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _mark_arrays_read_only(key, seen)
            _mark_arrays_read_only(item, seen)
        return
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            _mark_arrays_read_only(item, seen)
        return
    if is_dataclass(value):
        for descriptor in fields(value):
            _mark_arrays_read_only(getattr(value, descriptor.name), seen)


@dataclass(frozen=True)
class WorkingAnnotationInventory:
    """Captured-instance counts for one working-annotation snapshot."""

    cilia: int
    nuclei: int
    links: int
    cilium_is_semantic: bool = False

    def describe(self) -> str:
        """Human-readable summary of what the checkpoint captured.

        Reads as ``"1 cilium, 2 nuclei, 1 link"`` for an instance mask.
        Zeros stay whenever anything was captured, so a checkpoint that
        captured no cilia says so rather than implying everything was kept;
        only the fully empty checkpoint collapses to ``"no annotations"``.
        A semantic cilium mask has no instance count, so its term reads
        ``"semantic cilium mask"`` rather than a misleading number.
        """

        if not self.cilium_is_semantic and not (self.cilia or self.nuclei or self.links):
            return "no annotations"
        cilium_term = (
            "semantic cilium mask"
            if self.cilium_is_semantic
            else _count_phrase(self.cilia, "cilium", "cilia")
        )
        return ", ".join(
            (
                cilium_term,
                _count_phrase(self.nuclei, "nucleus", "nuclei"),
                _count_phrase(self.links, "link", "links"),
            )
        )


def _count_phrase(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _instance_count(
    projection: np.ndarray | None,
    object_masks: Mapping[int, BBoxMask],
) -> int:
    ids: set[int] = {int(object_id) for object_id in object_masks}
    if projection is not None:
        ids.update(label_ids(np.asarray(projection)))
    return len(ids)


def working_key_for_source(source_fingerprint: str) -> str:
    """Return the working key of a source, ``source-`` plus its first 24 hex digits.

    Parameters
    ----------
    source_fingerprint : str
        SHA-256 fingerprint of the source images.

    Returns
    -------
    str
        ``"source-"`` followed by the first 24 characters of
        ``source_fingerprint``.

    Raises
    ------
    TypeError, ValueError
        From ``require_sha256`` when ``source_fingerprint`` is not a SHA-256
        hex digest.
    """
    require_sha256(source_fingerprint, "source_fingerprint")
    return f"source-{source_fingerprint[:24]}"


def write_working_annotation_snapshot(
    workspace_root: str | Path,
    snapshot: WorkingAnnotationSnapshot,
    *,
    slot: str = "current",
) -> Path:
    """Write a snapshot into a mutable slot, replacing the save already there.

    Parameters
    ----------
    workspace_root : str | Path
        Workspace root folder.
    snapshot : WorkingAnnotationSnapshot
        Snapshot to write; its ``working_key`` names the slot entry.
    slot : str
        Folder under ``working-annotations/`` to write into.

    Returns
    -------
    Path
        ``<workspace_root>/working-annotations/<slot>/<working_key>``.

    Raises
    ------
    TypeError, ValueError
        When the snapshot fails validation (unsafe working key, invalid
        source fingerprint, naive ``saved_at``, placeholder annotator, ...)
        or does not read back as written.

    Notes
    -----
    The snapshot is written to a sibling temporary directory, read back and
    compared, then renamed over the target, with the prior save kept as a
    hidden backup until the rename succeeds and restored on failure.
    Leftover temporaries and backups of an interrupted write are resolved
    first: temporaries are removed, and the newest backup is restored when
    the target is missing. The array chunk data is not flushed, so the save
    survives a process kill but not a power loss.
    """
    return _write_working_annotation_snapshot(workspace_root, snapshot, slot=slot)


def write_working_annotation_snapshot_directory(
    path: str | Path,
    snapshot: WorkingAnnotationSnapshot,
) -> Path:
    """Write and verify a snapshot inside one empty directory.

    Parameters
    ----------
    path : str | Path
        Destination directory; created when absent, and must be empty when
        present.
    snapshot : WorkingAnnotationSnapshot
        Snapshot to write.

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    TypeError, ValueError
        As :func:`write_and_read_back_working_annotation_snapshot_directory`.

    Notes
    -----
    Performs no rename, slot selection or head update; the recovery store
    owns those.
    """
    write_and_read_back_working_annotation_snapshot_directory(path, snapshot)
    return Path(path)


def write_and_read_back_working_annotation_snapshot_directory(
    path: str | Path,
    snapshot: WorkingAnnotationSnapshot,
) -> WorkingAnnotationSnapshot:
    """Write a snapshot into one empty directory and return it as read back.

    Parameters
    ----------
    path : str | Path
        Destination directory; created when absent, and must be empty when
        present.
    snapshot : WorkingAnnotationSnapshot
        Snapshot to write.

    Returns
    -------
    WorkingAnnotationSnapshot
        The snapshot read back whole from the written directory (every array
        decoded and its SHA-256 checked against the manifest, then compared
        field by field with ``snapshot``), so a caller needing the written
        copy does not read it a second time.

    Raises
    ------
    ValueError
        When ``path`` is a reparse point, a symlink, not a directory, or not
        empty; when the snapshot fails validation; or when the read-back
        differs from ``snapshot``.
    TypeError
        When the snapshot fails a type check during validation or read-back.
    """

    _validate_snapshot(snapshot)
    target = Path(path)
    try:
        ensure_path_not_reparse_point(target)
    except DurabilityCapabilityError as exc:
        raise ValueError(f"snapshot destination cannot be a reparse point: {target}") from exc
    if target.exists():
        if target.is_symlink() or not target.is_dir():
            raise ValueError(f"snapshot destination must be an empty directory: {target}")
        if any(target.iterdir()):
            raise ValueError(f"snapshot destination must be empty: {target}")
    else:
        target.mkdir(parents=True)
    _write_snapshot_directory_contents(target, snapshot)
    return _validate_snapshot_directory_readback(target, snapshot)


def _write_working_annotation_snapshot(
    workspace_root: str | Path,
    snapshot: WorkingAnnotationSnapshot,
    *,
    slot: str,
) -> Path:
    """Write a working snapshot through a sibling temp directory replacement.

    Process-kill durable: the snapshot is written to a sibling temp
    directory, validated by read-back, and renamed into place with the
    parent directory flushed where the platform allows (best effort), the
    prior save moved to a backup first and restored on failure. It does not
    fsync the array chunk *data*; the page cache preserves it across a
    process kill but not a power loss. :func:`snapshot_pre_finalize` flushes
    the data as well.
    """

    _validate_snapshot(snapshot)
    parent = Path(workspace_root) / WORKING_ANNOTATIONS_DIRNAME / slot
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / snapshot.working_key
    _recover_interrupted_snapshot_write(parent, snapshot.working_key)
    temp_dir = parent / f".{snapshot.working_key}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    backup_dir = parent / f".{snapshot.working_key}.backup-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        _write_snapshot_directory(temp_dir, snapshot)
        _validate_snapshot_directory_readback(temp_dir, snapshot)
        if target.exists():
            target.replace(backup_dir)
            fsync_parent_best_effort(parent)
        temp_dir.replace(target)
        fsync_parent_best_effort(parent)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
            fsync_parent_best_effort(parent)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        if backup_dir.exists() and not target.exists():
            backup_dir.replace(target)
            fsync_parent_best_effort(parent)
        elif backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
            fsync_parent_best_effort(parent)
        raise
    return target


def _recover_interrupted_snapshot_write(parent: Path, working_key: str) -> None:
    target = parent / working_key
    stale_temps = sorted(parent.glob(f".{working_key}.tmp-*"))
    backups = sorted(
        parent.glob(f".{working_key}.backup-*"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    changed = False
    for temp_dir in stale_temps:
        _remove_snapshot_sibling(temp_dir)
        changed = True
    if backups and not target.exists():
        newest, *backups = backups
        newest.replace(target)
        changed = True
    for backup_dir in backups:
        _remove_snapshot_sibling(backup_dir)
        changed = True
    if changed:
        fsync_parent_best_effort(parent)


def _validate_snapshot_directory_readback(
    path: Path,
    expected: WorkingAnnotationSnapshot,
) -> WorkingAnnotationSnapshot:
    readback = read_working_annotation_snapshot(path)
    normalized_expected = replace(
        expected,
        channel_marker_sources=_channel_marker_source_mapping(
            expected.channel_marker_sources,
            channel_marker_ids=expected.channel_marker_ids,
        ),
        nucleus_objects=_nucleus_object_tuple(expected.nucleus_objects),
        nucleus_object_masks=_normalized_object_mask_mapping(
            expected.nucleus_object_masks,
            noun="nucleus",
        ),
        cilium_objects=_cilium_object_tuple(expected.cilium_objects),
        cilium_object_masks=_normalized_object_mask_mapping(
            expected.cilium_object_masks,
            noun="cilium",
        ),
        cilium_imported_from_prediction_source_key_present=(
            _should_write_imported_source_key(
                source_payload=_optional_plain_mapping(
                    expected.cilium_imported_from_prediction_source
                ),
                source_key_present=(expected.cilium_imported_from_prediction_source_key_present),
                imported_masks=expected.imported_cilium_masks,
            )
        ),
        nucleus_imported_from_prediction_source_key_present=(
            _should_write_imported_source_key(
                source_payload=_optional_plain_mapping(
                    expected.nucleus_imported_from_prediction_source
                ),
                source_key_present=(expected.nucleus_imported_from_prediction_source_key_present),
                imported_masks=expected.imported_nucleus_masks,
            )
        ),
    )
    _assert_snapshot_value_matches(normalized_expected, readback, "snapshot")
    return readback


def _assert_snapshot_value_matches(expected: object, actual: object, path: str) -> None:
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        if not isinstance(expected, np.ndarray) or not isinstance(actual, np.ndarray):
            raise ValueError(f"working snapshot readback did not match at {path}")
        if (
            expected.dtype != actual.dtype
            or expected.shape != actual.shape
            or not np.array_equal(expected, actual, equal_nan=True)
        ):
            raise ValueError(f"working snapshot readback did not match at {path}")
        return
    if is_dataclass(expected) or is_dataclass(actual):
        if type(expected) is not type(actual):
            raise ValueError(f"working snapshot readback did not match at {path}")
        for item in fields(expected):
            _assert_snapshot_value_matches(
                getattr(expected, item.name),
                getattr(actual, item.name),
                f"{path}.{item.name}",
            )
        return
    if isinstance(expected, Mapping) or isinstance(actual, Mapping):
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            raise ValueError(f"working snapshot readback did not match at {path}")
        if set(expected) != set(actual):
            raise ValueError(f"working snapshot readback did not match at {path}.keys")
        for key in expected:
            _assert_snapshot_value_matches(expected[key], actual[key], f"{path}[{key!r}]")
        return
    if isinstance(expected, (tuple, list)) or isinstance(actual, (tuple, list)):
        if not isinstance(expected, (tuple, list)) or not isinstance(actual, (tuple, list)):
            raise ValueError(f"working snapshot readback did not match at {path}")
        if len(expected) != len(actual):
            raise ValueError(f"working snapshot readback did not match at {path}.length")
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            _assert_snapshot_value_matches(expected_item, actual_item, f"{path}[{index}]")
        return
    if expected != actual:
        raise ValueError(f"working snapshot readback did not match at {path}")


def _normalized_object_mask_mapping(
    masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    noun: str,
) -> dict[int, BBoxMask]:
    return {
        int(raw_id): _object_mask_as_bbox(
            raw_mask,
            noun=noun,
            object_id=int(raw_id),
        )
        for raw_id, raw_mask in masks.items()
    }


def _remove_snapshot_sibling(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def archive_current_working_annotation_snapshot(
    workspace_root: str | Path,
    *,
    working_key: str,
    finalized_at: datetime | None = None,
) -> Path | None:
    """Move the save in the ``current`` slot to the finalized archive slot.

    Parameters
    ----------
    workspace_root : str | Path
        Workspace root folder.
    working_key : str
        Key of the save under ``working-annotations/current/``.
    finalized_at : datetime | None
        Timezone-aware time naming the archive entry; now (UTC) when
        ``None``.

    Returns
    -------
    Path | None
        ``working-annotations/archive/finalized/<working_key>/<UTC
        timestamp>`` (made unique when taken), or ``None`` when there is no
        ``working.yaml`` to move or the working copy there declares
        CiliaML's schema.

    Raises
    ------
    ValueError
        When ``working_key`` has unsafe path characters or ``finalized_at``
        is naive.
    OSError
        When the ``working.yaml`` there cannot be read: who wrote the
        working copy cannot be told, so it is neither moved nor reported as
        absent.

    Notes
    -----
    A working copy CiliaML wrote is not this application's to move, so it
    is left where it is.
    """

    if not _SAFE_WORKING_KEY.match(working_key):
        raise ValueError(f"working_key has unsafe path characters: {working_key!r}")
    root = Path(workspace_root) / WORKING_ANNOTATIONS_DIRNAME
    current = root / "current" / working_key
    if not (current / "working.yaml").exists():
        return None
    with (current / "working.yaml").open("rb") as manifest:
        head = manifest.read(4096)
    if declares_ciliaml_schema(head):
        return None
    timestamp = finalized_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("finalized_at must be timezone-aware")
    archive_parent = root / "archive" / "finalized" / working_key
    archive_parent.mkdir(parents=True, exist_ok=True)
    target = _unique_archive_path(archive_parent / utc_timestamp_token(timestamp))
    current.replace(target)
    return target


def read_working_annotation_snapshot(
    snapshot_dir_or_manifest: str | Path,
) -> WorkingAnnotationSnapshot:
    """Read a working snapshot whole, checking every array against its digest.

    Parameters
    ----------
    snapshot_dir_or_manifest : str | Path
        The snapshot directory, or its ``working.yaml``.

    Returns
    -------
    WorkingAnnotationSnapshot
        The snapshot, with every array decoded from ``working.zarr``.

    Raises
    ------
    ValueError
        When the manifest does not declare the current schema
        (``ciliascope-working-annotation-v1``), an array's SHA-256 differs
        from the manifest, or a recorded value is out of range.
    TypeError
        When a manifest entry has the wrong type.
    """
    path = Path(snapshot_dir_or_manifest)
    manifest_path = path if path.name == "working.yaml" else path / "working.yaml"
    payload = read_yaml(manifest_path)
    return _working_snapshot_from_payload(payload, manifest_path=manifest_path)


@dataclass(frozen=True)
class WorkingSnapshotMaskRecord:
    """What a working snapshot's manifest records about its masks and its declaration.

    The digests are those of the cilium and the nucleus mask arrays, ``None``
    for a mask the snapshot does not hold. A sample package records the same
    digests for the same arrays, so the two can be compared without opening
    either. ``confirmed_no_cilia`` is the confirmation that the image has no
    cilia; a snapshot of such an image holds an empty cilium mask, and its
    instance counts cannot tell it apart from one that holds nothing.
    ``confirmed_no_nuclei`` is the statement that the image holds no nuclei.
    """

    saved_at: datetime
    cilium_mask_sha256: str | None
    nucleus_mask_sha256: str | None
    confirmed_no_cilia: bool
    confirmed_no_nuclei: bool = False
    folder_package_recorded: bool = False
    folder_package_masks: FolderPackageMasks | None = None
    """The folder's package of the image when the snapshot was saved, as
    :attr:`WorkingAnnotationSnapshot.folder_package_masks`."""


def read_working_snapshot_mask_record(
    snapshot_dir_or_manifest: str | Path,
) -> WorkingSnapshotMaskRecord:
    """Read a working snapshot's mask digests and declaration from its manifest alone.

    Parameters
    ----------
    snapshot_dir_or_manifest : str | Path
        The snapshot directory, or its ``working.yaml``.

    Returns
    -------
    WorkingSnapshotMaskRecord
        The recorded digests, declarations and folder-package record; no
        array is opened and the schema is not checked.

    Raises
    ------
    TypeError
        When ``arrays`` is not a mapping or the ``folder_package`` entry has
        the wrong type.
    KeyError
        When the manifest has no ``saved_at``.
    ValueError
        When ``saved_at`` is not an ISO-8601 time.
    """
    path = Path(snapshot_dir_or_manifest)
    manifest_path = path if path.name == "working.yaml" else path / "working.yaml"
    payload = read_yaml(manifest_path)
    arrays = require_mapping(payload.get("arrays"), "arrays")

    def digest(name: str) -> str | None:
        entry = arrays.get(name)
        return str(entry["sha256"]) if isinstance(entry, Mapping) else None

    return WorkingSnapshotMaskRecord(
        saved_at=datetime.fromisoformat(str(payload["saved_at"])),
        cilium_mask_sha256=digest("cilium_mask"),
        nucleus_mask_sha256=digest("nucleus_mask"),
        confirmed_no_cilia=payload.get("confirmed_no_cilia", False) is True,
        confirmed_no_nuclei=payload.get("confirmed_no_nuclei", False) is True,
        **_folder_package_from_payload(payload),
    )


_FOLDER_PACKAGE_KEY = "folder_package"


def _folder_package_payload(masks: FolderPackageMasks | None) -> dict[str, object] | None:
    if masks is None:
        return None
    return {
        "cilium_mask_sha256": masks.cilium_mask_sha256,
        "nucleus_mask_sha256": masks.nucleus_mask_sha256,
        "confirmed_no_cilia": masks.confirmed_no_cilia,
        "confirmed_no_nuclei": masks.confirmed_no_nuclei,
    }


def _folder_package_from_payload(payload: Mapping[str, Any]) -> dict[str, object]:
    """``folder_package_recorded`` and ``folder_package_masks`` as a manifest states them.

    The key is absent from a manifest that records nothing of the folder,
    ``null`` when the folder had no package of the image, and a mapping of
    the two digests and the declaration otherwise.
    """

    if _FOLDER_PACKAGE_KEY not in payload:
        return {"folder_package_recorded": False, "folder_package_masks": None}
    raw = payload[_FOLDER_PACKAGE_KEY]
    if raw is None:
        return {"folder_package_recorded": True, "folder_package_masks": None}
    entry = require_mapping(raw, _FOLDER_PACKAGE_KEY)

    def digest(name: str) -> str | None:
        value = entry.get(name)
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{_FOLDER_PACKAGE_KEY}.{name} must be text or null")
        return value

    declared = entry.get("confirmed_no_cilia", False)
    if not isinstance(declared, bool):
        raise TypeError(f"{_FOLDER_PACKAGE_KEY}.confirmed_no_cilia must be a bool")
    declared_no_nuclei = entry.get("confirmed_no_nuclei", False)
    if not isinstance(declared_no_nuclei, bool):
        raise TypeError(f"{_FOLDER_PACKAGE_KEY}.confirmed_no_nuclei must be a bool")
    return {
        "folder_package_recorded": True,
        "folder_package_masks": FolderPackageMasks(
            cilium_mask_sha256=digest("cilium_mask_sha256"),
            nucleus_mask_sha256=digest("nucleus_mask_sha256"),
            confirmed_no_cilia=declared,
            confirmed_no_nuclei=declared_no_nuclei,
        ),
    }


def _working_snapshot_from_payload(
    payload: Mapping[str, Any],
    *,
    manifest_path: Path,
) -> WorkingAnnotationSnapshot:
    """Parse supplied metadata against the existing read-only array payload."""
    require_schema(payload, WORKING_ANNOTATION_SCHEMA, source=manifest_path)
    payload_path = Path(str(payload.get("payload_path", "working.zarr")))
    zarr_dir = payload_path if payload_path.is_absolute() else manifest_path.parent / payload_path
    root = zarr.open_group(str(zarr_dir), mode="r")
    arrays = require_mapping(payload.get("arrays"), "arrays")
    image = _read_array(root, arrays, "image", required=True)

    raw_polylines = payload.get("cilium_polylines") or []
    if not isinstance(raw_polylines, list):
        raise TypeError("cilium_polylines must be a list")
    cilium_polylines = tuple(
        _cilium_polyline_from_manifest(root, raw_entry) for raw_entry in raw_polylines
    )
    saved_at = datetime.fromisoformat(str(payload["saved_at"]))
    channel_marker_ids = _string_mapping(payload.get("channel_marker_ids") or {})
    channel_source_plane_indices = _nonnegative_index_mapping(
        payload.get("channel_source_plane_indices") or {},
        "channel_source_plane_indices",
    )
    preserves_cilium_imported_prediction = payload.get(
        "cilium_imported_from_prediction_preserves_on_rerun",
        True,
    )
    if not isinstance(preserves_cilium_imported_prediction, bool):
        raise TypeError("cilium_imported_from_prediction_preserves_on_rerun must be a bool")
    confirmed_no_cilia = payload.get("confirmed_no_cilia", False)
    if not isinstance(confirmed_no_cilia, bool):
        raise TypeError("confirmed_no_cilia must be a bool")
    confirmed_no_nuclei = payload.get("confirmed_no_nuclei", False)
    if not isinstance(confirmed_no_nuclei, bool):
        raise TypeError("confirmed_no_nuclei must be a bool")
    overlay_derived, overlay_source_planes, overlay_source_plane_count = (
        _overlay_provenance_from_payload(
            payload,
            image_channel_count=_image_channel_count(image),
        )
    )
    source_plane_count = optional_positive_int(
        payload.get("source_plane_count"),
        "source_plane_count",
    )
    object_cardinality = payload.get("object_cardinality", "one_per_nucleus")
    if object_cardinality not in OBJECT_CARDINALITIES:
        raise ValueError(
            f"object_cardinality must be one of {OBJECT_CARDINALITIES}, got {object_cardinality!r}"
        )
    return WorkingAnnotationSnapshot(
        sample_id=str(payload["sample_id"]),
        slide_id=present_text_or_none(payload.get("slide_id"), "slide_id"),
        experiment_id=present_text_or_none(payload.get("experiment_id"), "experiment_id"),
        mask_schema_id=present_text_or_none(payload.get("mask_schema_id"), "mask_schema_id"),
        working_key=str(payload["working_key"]),
        source_fingerprint=str(payload["source_fingerprint"]),
        saved_at=saved_at,
        image=image,
        cilium_mask=_read_array(root, arrays, "cilium_mask", required=False),
        nucleus_mask=_read_array(root, arrays, "nucleus_mask", required=False),
        predicted_cilium_mask=_read_array(
            root,
            arrays,
            "predicted_cilium_mask",
            required=False,
        ),
        predicted_nucleus_mask=_read_array(
            root,
            arrays,
            "predicted_nucleus_mask",
            required=False,
        ),
        filtered_nucleus_prediction_mask=_read_array(
            root,
            arrays,
            "filtered_nucleus_prediction_mask",
            required=False,
        ),
        imported_cilium_masks=_read_named_arrays(
            root,
            payload.get("imported_cilium_masks") or [],
            "imported_cilium_masks",
        ),
        cilium_imported_from_prediction_preserves_on_rerun=(preserves_cilium_imported_prediction),
        cilium_imported_from_prediction_source=_optional_plain_mapping(
            payload.get("cilium_imported_from_prediction_source")
        ),
        cilium_imported_from_prediction_source_key_present=(
            "cilium_imported_from_prediction_source" in payload
        ),
        imported_nucleus_masks=_read_named_arrays(
            root,
            payload.get("imported_nucleus_masks") or [],
            "imported_nucleus_masks",
        ),
        nucleus_imported_from_prediction_source=_optional_plain_mapping(
            payload.get("nucleus_imported_from_prediction_source")
        ),
        nucleus_imported_from_prediction_source_key_present=(
            "nucleus_imported_from_prediction_source" in payload
        ),
        nucleus_objects=_nucleus_object_tuple(payload.get("nucleus_objects") or ()),
        nucleus_object_masks=_read_nucleus_object_masks(
            root,
            payload.get("nucleus_object_masks") or [],
        ),
        cilium_objects=_cilium_object_tuple(payload.get("cilium_objects") or ()),
        cilium_object_masks=_read_cilium_object_masks(
            root,
            payload.get("cilium_object_masks") or [],
        ),
        parent_links=tuple(
            ParentLink.from_dict(item) for item in _list_payload(payload, "parent_links")
        ),
        basal_body_annotations=tuple(
            BasalBodyAnnotation.from_dict(item)
            for item in _list_payload(payload, "basal_body_annotations")
        ),
        cilium_polylines=cilium_polylines,
        prediction_source_model_ids=_string_mapping(
            payload.get("prediction_source_model_ids") or {}
        ),
        prediction_source_model_identities=_model_identity_mapping(
            payload.get("prediction_source_model_identities") or {}
        ),
        prediction_settings_by_type=_plain_mapping(payload.get("prediction_settings_by_type") or {}),
        source_paths=_string_mapping(payload.get("source_paths") or {}),
        overlay_derived=overlay_derived,
        overlay_source_planes=overlay_source_planes,
        overlay_source_plane_count=overlay_source_plane_count,
        source_plane_count=source_plane_count,
        channel_marker_ids=channel_marker_ids,
        channel_marker_sources=_channel_marker_source_mapping(
            payload.get("channel_marker_sources") or payload.get("channel_roles_source"),
            channel_marker_ids=channel_marker_ids,
        ),
        channel_source_plane_indices=channel_source_plane_indices,
        deferred_contested_indices=_nonnegative_index_tuple(
            payload.get("deferred_contested_indices") or (),
            "deferred_contested_indices",
        ),
        pixel_size_um=(
            None if payload.get("pixel_size_um") is None else float(payload["pixel_size_um"])
        ),
        pixel_size_source=present_text_or_none(
            payload.get("pixel_size_source"), "pixel_size_source"
        ),
        pixel_size_cross_checked_sources=_text_tuple(
            payload.get("pixel_size_cross_checked_sources") or (),
            "pixel_size_cross_checked_sources",
        ),
        pixel_size_cross_check_drift_um_per_px=(
            None
            if payload.get("pixel_size_cross_check_drift_um_per_px") is None
            else float(payload["pixel_size_cross_check_drift_um_per_px"])
        ),
        pixel_size_cross_checked_stated_um_per_px={
            str(source): float(value)
            for source, value in dict(
                payload.get("pixel_size_cross_checked_stated_um_per_px") or {}
            ).items()
        },
        pixel_size_stated_by_channel=validated_pixel_size_stated_by_channel(
            payload.get("pixel_size_stated_by_channel")
        ),
        nucleus_instance_provenance=tuple(
            NucleusInstanceProvenance.from_dict(item)
            for item in _list_payload(payload, "nucleus_instance_provenance")
        ),
        cilium_length_bounds=(
            None
            if payload.get("cilium_length_bounds") is None
            else CiliumLengthBoundsReport.from_dict(payload["cilium_length_bounds"])
        ),
        # Read as written; a mark that is not true or false is refused where
        # the record is restored, not coerced into one.
        cilium_length_bounds_objects_edited_by_hand=payload.get(
            "cilium_length_bounds_objects_edited_by_hand"
        ),
        cilium_filter_state=_plain_mapping(payload.get("cilium_filter_state") or {}),
        nucleus_filter_state=_plain_mapping(payload.get("nucleus_filter_state") or {}),
        cohort_metadata=_plain_mapping(payload.get("cohort_metadata") or {}),
        cohort_metadata_sources=_string_mapping(payload.get("cohort_metadata_sources") or {}),
        annotator=present_text_or_none(payload.get("annotator"), "annotator"),
        identity_sources=_identity_sources_from_payload(payload.get("identity_sources")),
        dirty_revision=(
            None if payload.get("dirty_revision") is None else int(payload["dirty_revision"])
        ),
        confirmed_no_cilia=confirmed_no_cilia,
        confirmed_no_nuclei=confirmed_no_nuclei,
        marker_entries=tuple(
            marker_library_entry_from_dict(item, source="the working copy's markers")
            for item in _list_payload(payload, "markers")
        ),
        source_lab=optional_provenance_text(payload.get("source_lab"), "source_lab"),
        **_folder_package_from_payload(payload),
        object_cardinality=object_cardinality,
        spec_overrides=SpecOverrides.from_dict(payload.get("spec_overrides")),
    )


def assert_working_snapshot_readable(snapshot_dir_or_manifest: str | Path) -> None:
    """Raise unless a working snapshot is structurally readable.

    Parameters
    ----------
    snapshot_dir_or_manifest : str | Path
        The snapshot directory, or its ``working.yaml``.

    Raises
    ------
    ValueError
        When the manifest does not declare the current schema, declares no
        ``image`` array, or records overlay provenance that does not fit the
        image's channel count.
    TypeError
        When ``arrays`` or one of its entries is not a mapping.
    KeyError
        When an array entry has no ``path``.

    Notes
    -----
    Whatever zarr raises for a missing or unreadable store or array
    propagates unchanged. Parses the manifest and confirms the zarr store opens and every declared
    array is addressable, reading metadata only and never the stored chunk
    bytes. The launch-time recovery sweep and the authority-receipt checks
    run this over every working copy they inspect, so it stays O(metadata):
    a full :func:`read_working_annotation_snapshot` would decode every stored
    image. A snapshot is renamed into place only after a read-back
    validation, so it is wholly the prior one or wholly the new one, and the
    remaining corruption (missing or unparseable manifest, missing or garbled
    store) surfaces at the metadata level.
    """

    path = Path(snapshot_dir_or_manifest)
    manifest_path = path if path.name == "working.yaml" else path / "working.yaml"
    payload = read_yaml(manifest_path)
    require_schema(payload, WORKING_ANNOTATION_SCHEMA, source=manifest_path)
    payload_path = Path(str(payload.get("payload_path", "working.zarr")))
    zarr_dir = payload_path if payload_path.is_absolute() else manifest_path.parent / payload_path
    root = zarr.open_group(str(zarr_dir), mode="r")
    arrays = require_mapping(payload.get("arrays"), "arrays")
    if "image" not in arrays:
        raise ValueError("working annotation manifest is missing 'image' array")
    image_shape: tuple[int, ...] | None = None
    for name, entry in arrays.items():
        if not isinstance(entry, Mapping):
            raise TypeError(f"arrays.{name} must be a mapping")
        # Indexing the group reads the array's metadata document and raises if
        # it is absent or unreadable, without materializing any chunk.
        shape = tuple(int(size) for size in root[str(entry["path"])].shape)
        if name == "image":
            image_shape = shape
    if image_shape is None:
        raise ValueError("working annotation manifest is missing 'image' array")
    _overlay_provenance_from_payload(
        payload,
        image_channel_count=_image_channel_count_from_shape(image_shape),
    )


def _write_snapshot_directory(path: Path, snapshot: WorkingAnnotationSnapshot) -> None:
    path.mkdir(parents=True)
    _write_snapshot_directory_contents(path, snapshot)


def _write_snapshot_directory_contents(
    path: Path,
    snapshot: WorkingAnnotationSnapshot,
) -> None:
    zarr_dir = path / "working.zarr"
    root = zarr.open_group(str(zarr_dir), mode="w")
    arrays: dict[str, dict[str, str]] = {}
    _write_array(root, arrays, "image", "image", snapshot.image)
    _write_array(root, arrays, "cilium_mask", "labels/cilium", snapshot.cilium_mask)
    _write_array(root, arrays, "nucleus_mask", "labels/nucleus", snapshot.nucleus_mask)
    _write_array(
        root,
        arrays,
        "predicted_cilium_mask",
        "predictions/cilium",
        snapshot.predicted_cilium_mask,
    )
    _write_array(
        root,
        arrays,
        "predicted_nucleus_mask",
        "predictions/nucleus",
        snapshot.predicted_nucleus_mask,
    )
    _write_array(
        root,
        arrays,
        "filtered_nucleus_prediction_mask",
        "predictions/nucleus_filtered",
        snapshot.filtered_nucleus_prediction_mask,
    )
    imported_cilium_manifest = _write_named_arrays(
        root,
        "imported_cilium_masks",
        snapshot.imported_cilium_masks,
    )
    imported_nucleus_manifest = _write_named_arrays(
        root,
        "imported_nucleus_masks",
        snapshot.imported_nucleus_masks,
    )
    nucleus_object_mask_manifest = _write_nucleus_object_masks(
        root,
        snapshot.nucleus_object_masks,
    )
    cilium_object_mask_manifest = _write_cilium_object_masks(
        root,
        snapshot.cilium_object_masks,
    )
    cilium_polyline_manifest = _write_cilium_polylines(root, snapshot.cilium_polylines)
    manifest = _manifest_payload(
        snapshot,
        arrays=arrays,
        imported_cilium_masks=imported_cilium_manifest,
        imported_nucleus_masks=imported_nucleus_manifest,
        nucleus_object_masks=nucleus_object_mask_manifest,
        cilium_object_masks=cilium_object_mask_manifest,
        cilium_polylines=cilium_polyline_manifest,
    )
    write_yaml(path / "working.yaml", manifest)


def _manifest_payload(
    snapshot: WorkingAnnotationSnapshot,
    *,
    arrays: Mapping[str, Mapping[str, str]],
    imported_cilium_masks: list[dict[str, str]],
    imported_nucleus_masks: list[dict[str, str]],
    nucleus_object_masks: list[dict[str, object]],
    cilium_object_masks: list[dict[str, object]],
    cilium_polylines: list[dict[str, object]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": WORKING_ANNOTATION_SCHEMA,
        "sample_id": snapshot.sample_id,
        "working_key": snapshot.working_key,
        "source_fingerprint": snapshot.source_fingerprint,
        "saved_at": snapshot.saved_at.isoformat(),
        "payload_path": "working.zarr",
        "arrays": {name: dict(entry) for name, entry in sorted(arrays.items())},
    }
    _set_optional(payload, "slide_id", snapshot.slide_id)
    _set_optional(payload, "experiment_id", snapshot.experiment_id)
    _set_optional(payload, "mask_schema_id", snapshot.mask_schema_id)
    _set_optional(payload, "annotator", snapshot.annotator)
    _set_non_empty(
        payload,
        "identity_sources",
        _identity_sources_payload(snapshot.identity_sources),
    )
    _set_non_empty(
        payload,
        "channel_marker_sources",
        _channel_marker_source_mapping(
            snapshot.channel_marker_sources,
            channel_marker_ids=snapshot.channel_marker_ids,
        ),
    )
    _set_optional(payload, "pixel_size_um", snapshot.pixel_size_um)
    _set_optional(payload, "pixel_size_source", snapshot.pixel_size_source)
    _set_non_empty(
        payload,
        "pixel_size_cross_checked_sources",
        list(snapshot.pixel_size_cross_checked_sources),
    )
    _set_optional(
        payload,
        "pixel_size_cross_check_drift_um_per_px",
        snapshot.pixel_size_cross_check_drift_um_per_px,
    )
    _set_non_empty(
        payload,
        "pixel_size_cross_checked_stated_um_per_px",
        {
            str(source): float(value)
            for source, value in snapshot.pixel_size_cross_checked_stated_um_per_px.items()
        },
    )
    _set_non_empty(
        payload,
        "pixel_size_stated_by_channel",
        {
            int(channel): {str(source): float(value) for source, value in stated.items()}
            for channel, stated in snapshot.pixel_size_stated_by_channel.items()
        },
    )
    _set_optional(payload, "dirty_revision", snapshot.dirty_revision)
    if not snapshot.cilium_imported_from_prediction_preserves_on_rerun:
        payload["cilium_imported_from_prediction_preserves_on_rerun"] = False
    if snapshot.confirmed_no_cilia:
        payload["confirmed_no_cilia"] = True
    if snapshot.confirmed_no_nuclei:
        payload["confirmed_no_nuclei"] = True
    _set_non_empty(payload, "markers", [entry.to_dict() for entry in snapshot.marker_entries])
    if snapshot.source_lab is not None:
        payload["source_lab"] = snapshot.source_lab
    payload["object_cardinality"] = snapshot.object_cardinality
    if snapshot.spec_overrides.overrides_anything():
        payload["spec_overrides"] = snapshot.spec_overrides.to_dict()
    if snapshot.folder_package_recorded:
        payload[_FOLDER_PACKAGE_KEY] = _folder_package_payload(snapshot.folder_package_masks)
    _set_non_empty(payload, "imported_cilium_masks", imported_cilium_masks)
    cilium_source_payload = _optional_plain_mapping(snapshot.cilium_imported_from_prediction_source)
    if _should_write_imported_source_key(
        source_payload=cilium_source_payload,
        source_key_present=snapshot.cilium_imported_from_prediction_source_key_present,
        imported_masks=snapshot.imported_cilium_masks,
    ):
        payload["cilium_imported_from_prediction_source"] = cilium_source_payload
    _set_non_empty(payload, "imported_nucleus_masks", imported_nucleus_masks)
    nucleus_source_payload = _optional_plain_mapping(
        snapshot.nucleus_imported_from_prediction_source
    )
    if _should_write_imported_source_key(
        source_payload=nucleus_source_payload,
        source_key_present=snapshot.nucleus_imported_from_prediction_source_key_present,
        imported_masks=snapshot.imported_nucleus_masks,
    ):
        payload["nucleus_imported_from_prediction_source"] = nucleus_source_payload
    _set_non_empty(
        payload,
        "nucleus_objects",
        [_nucleus_object_to_dict(record) for record in snapshot.nucleus_objects],
    )
    _set_non_empty(payload, "nucleus_object_masks", nucleus_object_masks)
    _set_non_empty(
        payload,
        "cilium_objects",
        [_cilium_object_to_dict(record) for record in snapshot.cilium_objects],
    )
    _set_non_empty(payload, "cilium_object_masks", cilium_object_masks)
    _set_non_empty(payload, "parent_links", [link.to_dict() for link in snapshot.parent_links])
    _set_non_empty(
        payload,
        "basal_body_annotations",
        [annotation.to_dict() for annotation in snapshot.basal_body_annotations],
    )
    _set_non_empty(payload, "cilium_polylines", cilium_polylines)
    _set_non_empty(
        payload,
        "prediction_source_model_ids",
        dict(snapshot.prediction_source_model_ids),
    )
    _set_non_empty(
        payload,
        "prediction_source_model_identities",
        _model_identity_payloads(snapshot.prediction_source_model_identities),
    )
    _set_non_empty(payload, "prediction_settings_by_type", dict(snapshot.prediction_settings_by_type))
    _set_non_empty(payload, "source_paths", dict(snapshot.source_paths))
    if snapshot.overlay_derived:
        payload["overlay_derived"] = True
        payload["overlay_source_planes"] = list(snapshot.overlay_source_planes or ())
        payload["overlay_source_plane_count"] = snapshot.overlay_source_plane_count
    if snapshot.source_plane_count is not None:
        payload["source_plane_count"] = snapshot.source_plane_count
    _set_non_empty(payload, "channel_marker_ids", dict(snapshot.channel_marker_ids))
    _set_non_empty(
        payload,
        "channel_source_plane_indices",
        dict(snapshot.channel_source_plane_indices),
    )
    _set_non_empty(
        payload,
        "deferred_contested_indices",
        list(
            _nonnegative_index_tuple(
                snapshot.deferred_contested_indices,
                "deferred_contested_indices",
            )
        ),
    )
    _set_non_empty(
        payload,
        "nucleus_instance_provenance",
        [record.to_dict() for record in snapshot.nucleus_instance_provenance],
    )
    if snapshot.cilium_length_bounds is not None:
        payload["cilium_length_bounds"] = snapshot.cilium_length_bounds.to_dict()
        payload["cilium_length_bounds_objects_edited_by_hand"] = bool(
            snapshot.cilium_length_bounds_objects_edited_by_hand
        )
    _set_non_empty(payload, "cilium_filter_state", dict(snapshot.cilium_filter_state))
    _set_non_empty(payload, "nucleus_filter_state", dict(snapshot.nucleus_filter_state))
    _set_non_empty(payload, "cohort_metadata", dict(snapshot.cohort_metadata))
    _set_non_empty(
        payload,
        "cohort_metadata_sources",
        dict(snapshot.cohort_metadata_sources),
    )
    return payload


def _write_array(
    root: zarr.Group,
    manifest: dict[str, dict[str, str]],
    name: str,
    zarr_path: str,
    array: np.ndarray | None,
) -> None:
    if array is None:
        return
    array = np.asarray(array)
    _create_zarr_array(root, zarr_path, array)
    manifest[name] = {"path": zarr_path, "sha256": hash_sample_array(array)}


def _create_zarr_array(root: zarr.Group, zarr_path: str, array: np.ndarray) -> None:
    segments = zarr_path.split("/")
    group = root
    for segment in segments[:-1]:
        group = group.require_group(segment)
    group.create_array(segments[-1], data=np.asarray(array))


def _read_array(
    root: zarr.Group,
    manifest: Mapping[str, object],
    name: str,
    *,
    required: bool,
) -> np.ndarray | None:
    if name not in manifest:
        if required:
            raise ValueError(f"working annotation manifest is missing {name!r} array")
        return None
    raw_entry = manifest[name]
    if not isinstance(raw_entry, Mapping):
        raise TypeError(f"arrays.{name} must be a mapping")
    zarr_path = str(raw_entry["path"])
    array = np.asarray(root[zarr_path])
    expected = str(raw_entry["sha256"])
    actual = hash_sample_array(array)
    if actual != expected:
        raise ValueError(f"arrays.{name} sha256 mismatch: expected {expected}, got {actual}")
    return array


def _write_named_arrays(
    root: zarr.Group,
    group_name: str,
    arrays: Mapping[str, np.ndarray],
) -> list[dict[str, str]]:
    manifest: list[dict[str, str]] = []
    for index, (name, array) in enumerate(sorted(arrays.items())):
        payload_name = f"mask_{index:04d}"
        zarr_path = f"{group_name}/{payload_name}"
        array = np.asarray(array)
        _create_zarr_array(root, zarr_path, array)
        manifest.append(
            {
                "name": str(name),
                "payload_name": payload_name,
                "path": zarr_path,
                "sha256": hash_sample_array(array),
            }
        )
    return manifest


def _read_named_arrays(
    root: zarr.Group,
    records: object,
    field_name: str,
) -> dict[str, np.ndarray]:
    if not isinstance(records, list):
        raise TypeError(f"{field_name} must be a list")
    arrays: dict[str, np.ndarray] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"{field_name} entries must be mappings")
        name = str(record["name"])
        array = np.asarray(root[str(record["path"])])
        expected = str(record["sha256"])
        actual = hash_sample_array(array)
        if actual != expected:
            raise ValueError(f"{field_name}.{name} sha256 mismatch")
        arrays[name] = array
    return arrays


def _write_object_masks(
    root: zarr.Group,
    masks: Mapping[int, BBoxMask],
    *,
    noun: str,
    group_name: str,
    id_field: str,
) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    if not masks:
        return manifest
    group = root.create_group(group_name)
    for raw_id, raw_mask in sorted(masks.items(), key=lambda item: int(item[0])):
        object_id = int(raw_id)
        if object_id < 1:
            raise ValueError(f"{noun} object ids must be >= 1, got {object_id}")
        bbox = _object_mask_as_bbox(raw_mask, noun=noun, object_id=object_id)
        dense = np.ascontiguousarray(bbox.dense, dtype=np.bool_)
        object_group = group.create_group(str(object_id))
        object_group.create_array("dense", data=dense)
        manifest.append(
            {
                id_field: object_id,
                "path": f"{group_name}/{object_id}/dense",
                "storage": "bbox-dense",
                "origin_yx": [int(bbox.origin_yx[0]), int(bbox.origin_yx[1])],
                "canvas_shape": [
                    int(bbox.canvas_shape[0]),
                    int(bbox.canvas_shape[1]),
                ],
                "sha256": hash_bbox_as_full_canvas(bbox),
                "dense_sha256": hash_sample_array(dense),
            }
        )
    return manifest


def _read_object_masks(
    root: zarr.Group,
    records: object,
    *,
    noun: str,
    manifest_key: str,
    id_field: str,
) -> dict[int, BBoxMask]:
    if not isinstance(records, list):
        raise TypeError(f"{manifest_key} must be a list")
    masks: dict[int, BBoxMask] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"{manifest_key} entries must be mappings")
        object_id = int(record[id_field])
        array = np.asarray(root[str(record["path"])])
        expected = str(record["sha256"])
        if "origin_yx" in record and "canvas_shape" in record:
            dense_stored = np.asarray(array)
            if dense_stored.dtype != np.dtype(np.bool_):
                raise ValueError(
                    f"{manifest_key}.{object_id} dense dtype mismatch: "
                    f"expected bool, got {dense_stored.dtype}"
                )
            dense_stored = np.ascontiguousarray(dense_stored)
            dense_expected = str(record.get("dense_sha256", ""))
            dense_actual = hash_sample_array(dense_stored)
            if dense_expected and dense_actual != dense_expected:
                raise ValueError(f"{manifest_key}.{object_id} dense_sha256 mismatch")
            bbox = BBoxMask(
                origin_yx=_shape_pair(
                    record["origin_yx"],
                    f"{manifest_key}.{object_id}.origin_yx",
                ),
                dense=dense_stored,
                canvas_shape=_shape_pair(
                    record["canvas_shape"],
                    f"{manifest_key}.{object_id}.canvas_shape",
                ),
            )
            _validate_bbox_mask(bbox, noun=noun, object_id=object_id)
            actual = hash_bbox_as_full_canvas(bbox)
            if actual != expected:
                raise ValueError(f"{manifest_key}.{object_id} sha256 mismatch")
            masks[object_id] = bbox
            continue
        actual = hash_sample_array(array)
        if actual != expected:
            raise ValueError(f"{manifest_key}.{object_id} sha256 mismatch")
        _validate_object_mask(array, noun=noun, object_id=object_id)
        masks[object_id] = BBoxMask.from_full_canvas(
            np.ascontiguousarray(array, dtype=np.bool_),
            canvas_shape=tuple(int(d) for d in array.shape),
        )
    return masks


def _write_nucleus_object_masks(
    root: zarr.Group,
    masks: Mapping[int, BBoxMask],
) -> list[dict[str, object]]:
    return _write_object_masks(
        root,
        masks,
        noun="nucleus",
        group_name="nucleus_objects",
        id_field="nucleus_id",
    )


def _read_nucleus_object_masks(
    root: zarr.Group,
    records: object,
) -> dict[int, BBoxMask]:
    return _read_object_masks(
        root,
        records,
        noun="nucleus",
        manifest_key="nucleus_object_masks",
        id_field="nucleus_id",
    )


def _write_cilium_object_masks(
    root: zarr.Group,
    masks: Mapping[int, BBoxMask],
) -> list[dict[str, object]]:
    return _write_object_masks(
        root,
        masks,
        noun="cilium",
        group_name="cilium_objects",
        id_field="cilium_id",
    )


def _read_cilium_object_masks(
    root: zarr.Group,
    records: object,
) -> dict[int, BBoxMask]:
    return _read_object_masks(
        root,
        records,
        noun="cilium",
        manifest_key="cilium_object_masks",
        id_field="cilium_id",
    )


def _write_cilium_polylines(
    root: zarr.Group,
    polylines: tuple[CiliumPolyline, ...],
) -> list[dict[str, object]]:
    write_cilium_polyline_group(root, polylines)
    return [polyline.to_manifest_dict() for polyline in polylines]


def _cilium_polyline_from_manifest(
    root: zarr.Group,
    raw_entry: object,
) -> CiliumPolyline:
    if not isinstance(raw_entry, Mapping):
        raise TypeError("cilium_polylines entries must be mappings")
    entry = dict(raw_entry)
    cilium_id = int(entry["cilium_id"])
    points_array = np.asarray(root["cilium_polylines"][str(cilium_id)]["points"])
    points = tuple((float(row), float(col)) for row, col in points_array)
    expected = str(entry["points_sha256"])
    actual = hash_cilium_polyline_points(points)
    if actual != expected:
        raise ValueError(
            f"cilium_polylines.{cilium_id}.points_sha256 mismatch: "
            f"expected {expected}, got {actual}"
        )
    entry["points"] = [[row, col] for row, col in points]
    return CiliumPolyline.from_dict(entry)


def _validate_snapshot(snapshot: WorkingAnnotationSnapshot) -> None:
    require_text(snapshot.sample_id, "sample_id")
    require_text(snapshot.working_key, "working_key")
    if not _SAFE_WORKING_KEY.match(snapshot.working_key):
        raise ValueError(f"working_key has unsafe path characters: {snapshot.working_key!r}")
    require_sha256(snapshot.source_fingerprint, "source_fingerprint")
    if snapshot.saved_at.tzinfo is None:
        raise ValueError("saved_at must be timezone-aware")
    if is_placeholder_provenance_text(snapshot.annotator):
        raise ValueError("annotator must be real provenance text, not a placeholder")
    if snapshot.cilium_mask is not None and snapshot.mask_schema_id is None:
        raise ValueError("mask_schema_id is required when cilium_mask is present")
    if not isinstance(
        snapshot.cilium_imported_from_prediction_preserves_on_rerun,
        bool,
    ):
        raise TypeError("cilium_imported_from_prediction_preserves_on_rerun must be a bool")
    if not isinstance(snapshot.confirmed_no_cilia, bool):
        raise TypeError("confirmed_no_cilia must be a bool")
    if not isinstance(snapshot.confirmed_no_nuclei, bool):
        raise TypeError("confirmed_no_nuclei must be a bool")
    if not isinstance(snapshot.overlay_derived, bool):
        raise TypeError("overlay_derived must be a bool")
    image_channel_count = _image_channel_count(snapshot.image)
    source_plane_indices = _nonnegative_index_mapping(
        snapshot.channel_source_plane_indices,
        "channel_source_plane_indices",
    )
    out_of_range_channels = sorted(
        int(index)
        for index in source_plane_indices
        if int(index) >= image_channel_count
    )
    if out_of_range_channels:
        raise ValueError(
            "channel_source_plane_indices keys exceed image channel count "
            f"{image_channel_count}: {out_of_range_channels}"
        )
    source_plane_count = optional_positive_int(
        snapshot.source_plane_count,
        "source_plane_count",
    )
    effective_source_plane_count = source_plane_count or snapshot.overlay_source_plane_count
    if effective_source_plane_count is not None and any(
        index >= effective_source_plane_count for index in source_plane_indices.values()
    ):
        raise ValueError(
            "channel_source_plane_indices values must be within the source plane count"
        )
    if (
        source_plane_count is not None
        and snapshot.overlay_source_plane_count is not None
        and source_plane_count != snapshot.overlay_source_plane_count
    ):
        raise ValueError(
            "source_plane_count must match overlay_source_plane_count for an overlay"
        )
    _validate_overlay_provenance(
        overlay_derived=snapshot.overlay_derived,
        overlay_source_planes=snapshot.overlay_source_planes,
        overlay_source_plane_count=snapshot.overlay_source_plane_count,
        image_channel_count=image_channel_count,
    )
    if snapshot.overlay_derived and source_plane_indices:
        expected_keys = {str(index) for index in range(image_channel_count)}
        if set(source_plane_indices) != expected_keys:
            raise ValueError(
                "overlay-derived channel_source_plane_indices must cover every image channel"
            )
        expected = tuple(
            source_plane_indices[str(index)] for index in range(image_channel_count)
        )
        if expected != tuple(snapshot.overlay_source_planes or ()):
            raise ValueError(
                "channel_source_plane_indices must match overlay_source_planes"
            )
    _validate_nucleus_object_inventory(
        snapshot.nucleus_objects,
        snapshot.nucleus_object_masks,
    )
    _validate_cilium_object_inventory(
        snapshot.cilium_objects,
        snapshot.cilium_object_masks,
    )
    _channel_marker_source_mapping(
        snapshot.channel_marker_sources,
        channel_marker_ids=snapshot.channel_marker_ids,
    )


def _shape_pair(value: object, field_name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise TypeError(f"{field_name} must be a two-item sequence")
    return (int(value[0]), int(value[1]))


def _object_mask_as_bbox(
    raw_mask: BBoxMask | np.ndarray,
    *,
    noun: str,
    object_id: int,
) -> BBoxMask:
    if isinstance(raw_mask, BBoxMask):
        _validate_bbox_mask(raw_mask, noun=noun, object_id=object_id)
        return raw_mask
    mask = np.asarray(raw_mask)
    _validate_object_mask(mask, noun=noun, object_id=object_id)
    return BBoxMask.from_full_canvas(
        np.ascontiguousarray(mask, dtype=np.bool_),
        canvas_shape=tuple(int(d) for d in mask.shape),
    )


def _validate_bbox_mask(mask: BBoxMask, *, noun: str, object_id: int) -> None:
    _validate_object_mask(mask.dense, noun=noun, object_id=object_id)


def _validate_nucleus_object_inventory(
    objects: tuple[NucleusObject | Mapping[str, Any], ...],
    masks: Mapping[int, BBoxMask],
) -> None:
    nucleus_objects = _nucleus_object_tuple(objects)
    mask_ids = {int(raw_id) for raw_id in masks}
    object_ids = {int(record.nucleus_id) for record in nucleus_objects}
    if mask_ids != object_ids:
        raise ValueError(
            "nucleus_object_masks ids must match nucleus_objects ids, got "
            f"objects={sorted(object_ids)} masks={sorted(mask_ids)}"
        )
    for nucleus_object in nucleus_objects:
        raw_mask = masks[int(nucleus_object.nucleus_id)]
        bbox = _object_mask_as_bbox(
            raw_mask,
            noun="nucleus",
            object_id=int(nucleus_object.nucleus_id),
        )
        actual = hash_bbox_as_full_canvas(bbox)
        if actual != nucleus_object.mask_sha256:
            raise ValueError(
                f"nucleus object {nucleus_object.nucleus_id} mask_sha256 mismatch: "
                f"expected {nucleus_object.mask_sha256}, got {actual}"
            )


def _validate_object_mask(mask: np.ndarray, *, noun: str, object_id: int) -> None:
    if mask.dtype != np.dtype(bool):
        raise ValueError(f"{noun} object {object_id} mask must have bool dtype")
    if mask.ndim != 2:
        raise ValueError(f"{noun} object {object_id} mask must be 2-D")
    if not np.any(mask):
        raise ValueError(f"{noun} object {object_id} mask must not be empty")


def _nucleus_object_tuple(value: object) -> tuple[NucleusObject, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("nucleus_objects must be a list or tuple")
    return tuple(
        item if isinstance(item, NucleusObject) else NucleusObject.from_dict(dict(item))
        for item in value
    )


def _nucleus_object_to_dict(record: object) -> dict[str, object]:
    nucleus_object = (
        record
        if isinstance(record, NucleusObject)
        else NucleusObject.from_dict(_plain_mapping(record))
    )
    return nucleus_object.to_dict()


def _validate_cilium_object_inventory(
    objects: tuple[CiliumObject | Mapping[str, Any], ...],
    masks: Mapping[int, BBoxMask],
) -> None:
    cilium_objects = _cilium_object_tuple(objects)
    mask_ids = {int(raw_id) for raw_id in masks}
    object_ids = {int(record.cilium_id) for record in cilium_objects}
    if mask_ids != object_ids:
        raise ValueError(
            "cilium_object_masks ids must match cilium_objects ids, got "
            f"objects={sorted(object_ids)} masks={sorted(mask_ids)}"
        )
    for cilium_object in cilium_objects:
        raw_mask = masks[int(cilium_object.cilium_id)]
        bbox = _object_mask_as_bbox(
            raw_mask,
            noun="cilium",
            object_id=int(cilium_object.cilium_id),
        )
        actual = hash_bbox_as_full_canvas(bbox)
        if actual != cilium_object.mask_sha256:
            raise ValueError(
                f"cilium object {cilium_object.cilium_id} mask_sha256 mismatch: "
                f"expected {cilium_object.mask_sha256}, got {actual}"
            )


def _cilium_object_tuple(value: object) -> tuple[CiliumObject, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("cilium_objects must be a list or tuple")
    return tuple(
        item if isinstance(item, CiliumObject) else CiliumObject.from_dict(dict(item))
        for item in value
    )


def _cilium_object_to_dict(record: object) -> dict[str, object]:
    cilium_object = (
        record
        if isinstance(record, CiliumObject)
        else CiliumObject.from_dict(_plain_mapping(record))
    )
    return cilium_object.to_dict()


def _unique_archive_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10_000):
        candidate = path.with_name(f"{path.name}-{index:04d}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"could not allocate unique working archive path under {path.parent}")


def _channel_marker_source_mapping(
    value: object,
    *,
    channel_marker_ids: Mapping[str, str],
) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, str):
        text = _require_channel_marker_source(value)
        return {str(key): text for key in channel_marker_ids}
    if isinstance(value, Mapping):
        return {
            str(key): _require_channel_marker_source(sub_value) for key, sub_value in value.items()
        }
    raise TypeError(
        f"channel_marker_sources must be a mapping, string, or None, got {type(value).__name__}"
    )


def _require_channel_marker_source(value: object) -> str:
    text = require_text(value, "channel_marker_sources")
    if text not in _ALLOWED_CHANNEL_MARKER_SOURCES:
        raise ValueError(
            "channel_marker_sources entries must be one of "
            f"{sorted(_ALLOWED_CHANNEL_MARKER_SOURCES)}, got {text!r}"
        )
    return text


def _set_optional(payload: dict[str, Any], name: str, value: object) -> None:
    if value is not None:
        payload[name] = value


def _should_write_imported_source_key(
    *,
    source_payload: Mapping[str, Any] | None,
    source_key_present: bool | None,
    imported_masks: Mapping[str, np.ndarray],
) -> bool:
    if source_payload is not None:
        return True
    if source_key_present is True:
        return True
    if source_key_present is False:
        return False
    mask = imported_masks.get("from_prediction")
    return mask is not None and bool(np.any(np.asarray(mask) != 0))


def _identity_sources_payload(
    identity_sources: Mapping[str, WorkingIdentitySource],
) -> dict[str, dict[str, str]]:
    payload: dict[str, dict[str, str]] = {}
    for field_name in WORKING_IDENTITY_FIELDS:
        entry = identity_sources.get(field_name)
        if entry is not None:
            payload[field_name] = entry.to_dict()
    unknown = set(identity_sources) - set(WORKING_IDENTITY_FIELDS)
    if unknown:
        raise ValueError(
            f"identity_sources names {sorted(unknown)}; valid fields are "
            f"{list(WORKING_IDENTITY_FIELDS)}"
        )
    return payload


def _identity_sources_from_payload(value: object) -> dict[str, WorkingIdentitySource]:
    if value is None:
        return {}
    mapping = require_mapping(value, "identity_sources")
    sources: dict[str, WorkingIdentitySource] = {}
    for raw_field, entry in mapping.items():
        field_name = str(raw_field)
        if field_name not in WORKING_IDENTITY_FIELDS:
            raise ValueError(
                f"identity_sources names {field_name!r}; valid fields are "
                f"{list(WORKING_IDENTITY_FIELDS)}"
            )
        sources[field_name] = WorkingIdentitySource.from_dict(entry, field_name=field_name)
    return sources


def _set_non_empty(payload: dict[str, Any], name: str, value: object) -> None:
    if value:
        payload[name] = value


def _text_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list")
    return tuple(require_text(item, name) for item in value)


def _list_payload(payload: Mapping[str, object], name: str) -> list[dict[str, object]]:
    raw = payload.get(name) or []
    if not isinstance(raw, list):
        raise TypeError(f"{name} must be a list")
    return [dict(item) for item in raw]


def _plain_mapping(value: object) -> dict[str, Any]:
    return dict(require_mapping(value, "mapping"))


def _optional_plain_mapping(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    return _plain_mapping(value)


def _string_mapping(value: object) -> dict[str, str]:
    mapping = require_mapping(value, "mapping")
    return {str(key): str(sub_value) for key, sub_value in mapping.items()}


def _nonnegative_index_mapping(value: object, name: str) -> dict[str, int]:
    mapping = require_mapping(value, name)
    result: dict[str, int] = {}
    for raw_key, raw_value in mapping.items():
        if isinstance(raw_key, bool) or not isinstance(raw_key, (int, str)):
            raise TypeError(f"{name} keys must be channel indices, got {raw_key!r}")
        key_text = str(raw_key)
        if not key_text.isdigit():
            raise ValueError(f"{name} keys must be non-negative indices, got {raw_key!r}")
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise TypeError(f"{name} values must be integers, got {raw_value!r}")
        if raw_value < 0:
            raise ValueError(f"{name} values must be non-negative, got {raw_value}")
        normalized_key = str(int(key_text))
        if normalized_key in result:
            raise ValueError(f"{name} may not repeat channel index {normalized_key}")
        result[normalized_key] = raw_value
    return result


def _nonnegative_index_tuple(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    result: list[int] = []
    for raw_index in value:
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise TypeError(f"{name} entries must be integers, got {raw_index!r}")
        if raw_index < 0:
            raise ValueError(f"{name} entries must be non-negative, got {raw_index}")
        if raw_index in result:
            raise ValueError(f"{name} may not repeat index {raw_index}")
        result.append(raw_index)
    return tuple(result)


def _image_channel_count(image: object) -> int:
    return _image_channel_count_from_shape(tuple(int(size) for size in np.asarray(image).shape))


def _image_channel_count_from_shape(shape: tuple[int, ...]) -> int:
    if len(shape) != 3:
        raise ValueError(f"image must have shape (C, Y, X), got {shape}")
    return shape[0]


def _overlay_provenance_from_payload(
    payload: Mapping[str, object],
    *,
    image_channel_count: int,
) -> tuple[bool, tuple[int, ...] | None, int | None]:
    overlay_derived = payload.get("overlay_derived", False)
    if not isinstance(overlay_derived, bool):
        raise TypeError("overlay_derived must be a bool")
    raw_planes = payload.get("overlay_source_planes")
    overlay_source_planes = (
        None
        if raw_planes is None
        else _nonnegative_index_tuple(raw_planes, "overlay_source_planes")
    )
    overlay_source_plane_count = payload.get("overlay_source_plane_count")
    _validate_overlay_provenance(
        overlay_derived=overlay_derived,
        overlay_source_planes=overlay_source_planes,
        overlay_source_plane_count=overlay_source_plane_count,
        image_channel_count=image_channel_count,
    )
    return (
        overlay_derived,
        overlay_source_planes,
        overlay_source_plane_count,
    )


def _validate_overlay_provenance(
    *,
    overlay_derived: bool,
    overlay_source_planes: object,
    overlay_source_plane_count: object,
    image_channel_count: int,
) -> None:
    if overlay_source_planes is None:
        normalized_planes = None
    else:
        normalized_planes = _nonnegative_index_tuple(
            overlay_source_planes,
            "overlay_source_planes",
        )
    if overlay_source_plane_count is not None and (
        isinstance(overlay_source_plane_count, bool)
        or not isinstance(overlay_source_plane_count, int)
    ):
        raise TypeError("overlay_source_plane_count must be an integer")
    if overlay_derived:
        if not normalized_planes or overlay_source_plane_count is None:
            raise ValueError(
                "overlay-derived working snapshots must record source planes and plane count"
            )
        if len(normalized_planes) != image_channel_count:
            raise ValueError(
                "overlay-derived working snapshots must record one unique source plane "
                "per image channel"
            )
        if overlay_source_plane_count <= 0 or len(normalized_planes) > overlay_source_plane_count:
            raise ValueError("overlay source plane count does not cover the recorded planes")
        if any(index >= overlay_source_plane_count for index in normalized_planes):
            raise ValueError("overlay source planes must be within the source plane count")
    elif normalized_planes is not None or overlay_source_plane_count is not None:
        raise ValueError("overlay source plane details require overlay_derived=True")


def _model_identity_mapping(value: object) -> dict[str, ProducingModelIdentity]:
    mapping = require_mapping(value, "prediction_source_model_identities")
    identities: dict[str, ProducingModelIdentity] = {}
    for key, raw_identity in mapping.items():
        if isinstance(raw_identity, ProducingModelIdentity):
            identities[str(key)] = raw_identity
        else:
            identities[str(key)] = ProducingModelIdentity.from_dict(raw_identity)
    return identities


def _model_identity_payloads(
    identities: Mapping[str, ProducingModelIdentity],
) -> dict[str, dict[str, object]]:
    return {str(role): identity.to_dict() for role, identity in identities.items()}


# ---------------------------------------------------------------------------
# Pre-Finalize snapshot
# ---------------------------------------------------------------------------

PRE_FINALIZE_DIRNAME = ".pre-finalize"


def snapshot_pre_finalize(
    workspace_root: str | Path,
    snapshot: WorkingAnnotationSnapshot,
    *,
    transaction_id: str,
    phase_durations_s: dict[str, float] | None = None,
) -> Path:
    """Snapshot working-annotation state before a Finalize commit.

    Parameters
    ----------
    workspace_root : str | Path
        Workspace root folder.
    snapshot : WorkingAnnotationSnapshot
        State to keep for undoing the Finalize.
    transaction_id : str
        Finalization transaction id; one safe path component.
    phase_durations_s : dict[str, float] | None
        When given, receives the seconds spent in ``recovery_write``,
        ``recovery_readback_and_flush`` and ``recovery_promotion``.

    Returns
    -------
    Path
        ``<workspace_root>/working-annotations/.pre-finalize/<source
        fingerprint>/<transaction_id>``.

    Raises
    ------
    ValueError
        When ``transaction_id`` is not one safe path component, the snapshot
        fails validation, or a snapshot already there does not read back as
        ``snapshot``.
    DurabilityCapabilityError
        When a path on the way is a reparse point, or the flush or the
        rename cannot be made durable.

    Notes
    -----
    The snapshot is written to a sibling temp directory, read back to
    confirm its identity, then its array data and directories are flushed
    and it is renamed into place with the parent directory flushed. Unlike
    :func:`write_working_annotation_snapshot`, it flushes the written array chunks on every
    platform, so its data survives a power loss and not only a process kill;
    on POSIX the directory-entry fsync additionally orders the rename, which
    Windows cannot do because it has no directory-handle fsync. A repeated
    call for the same transaction returns the existing snapshot only when it
    reads back as the exact requested state.

    :func:`~ciliascope.finalization.recovery_transactions.unfinalize_with_recovery`
    reads this snapshot for a package that has no finalize receipt in its
    recovery store; with a receipt it restores from the generation the
    receipt names. Nothing removes a snapshot on its own: one directory per
    Finalize stays under ``.pre-finalize`` until the person removes
    superseded copies, which lists a snapshot only once the image's recovery
    store records that its finalization was undone.

    A newly written snapshot is recorded in ``<workspace_root>/audit-events.yaml``;
    a failure to record it is ignored so that it cannot stop the Finalize.
    """
    _validate_snapshot(snapshot)
    if not _SAFE_WORKING_KEY.fullmatch(transaction_id):
        raise ValueError("transaction_id must be one safe path component")
    now = datetime.now(UTC)
    root = Path(workspace_root) / WORKING_ANNOTATIONS_DIRNAME / PRE_FINALIZE_DIRNAME
    parent = root / snapshot.source_fingerprint
    ensure_directory_durably(parent)
    ensure_path_not_reparse_point(parent)
    target = parent / transaction_id
    ensure_path_not_reparse_point(target)
    if target.exists():
        _validate_snapshot_directory_readback(target, snapshot)
        return target
    # Use a sibling temp directory so the rename is atomic on the same filesystem.
    temp_dir = parent / f".{transaction_id}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        started = perf_counter()
        _write_snapshot_directory(temp_dir, snapshot)
        if phase_durations_s is not None:
            phase_durations_s["recovery_write"] = perf_counter() - started
        # Confirm the bytes read back with the expected identity, fsync the
        # array data and directories, then promote by atomic rename. Unfinalize
        # of a package without a finalize receipt restores from this snapshot
        # and nothing else, so a torn or wrong write must not become the
        # recovery snapshot; fsyncing the array chunks (not only the
        # parent directory entry) keeps a power loss right after the rename from
        # leaving a promoted snapshot whose chunks are still only page-cached.
        started = perf_counter()
        _validate_snapshot_directory_readback(temp_dir, snapshot)
        flush_tree_required(temp_dir)
        if phase_durations_s is not None:
            phase_durations_s["recovery_readback_and_flush"] = perf_counter() - started
        started = perf_counter()
        promote_tree_durably(temp_dir, target)
        if phase_durations_s is not None:
            phase_durations_s["recovery_promotion"] = perf_counter() - started
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    # Append audit event.
    try:
        from ciliascope.io.workspace.audit_events import record_pre_finalize_snapshot

        record_pre_finalize_snapshot(
            Path(workspace_root),
            sample_id=snapshot.sample_id,
            snapshot_path=target,
            saved_at=now.isoformat(),
        )
    except Exception:
        # Audit log failure must never abort the Finalize path.
        pass

    return target


def find_pre_finalize_snapshot(
    workspace_root: str | Path,
    *,
    source_fingerprint: str,
    transaction_id: str,
) -> Path | None:
    """Return the pre-finalize snapshot of one source and transaction, if it exists.

    Parameters
    ----------
    workspace_root : str | Path
        Workspace root folder.
    source_fingerprint : str
        Full SHA-256 source fingerprint.
    transaction_id : str
        Finalization transaction id; one safe path component.

    Returns
    -------
    Path | None
        ``working-annotations/.pre-finalize/<source_fingerprint>/<transaction_id>``
        when it is a directory, otherwise ``None``.

    Raises
    ------
    TypeError, ValueError
        When ``source_fingerprint`` is not a SHA-256 hex digest or
        ``transaction_id`` is not one safe path component.
    DurabilityCapabilityError
        When the path is a reparse point.
    """

    require_sha256(source_fingerprint, "source_fingerprint")
    if not _SAFE_WORKING_KEY.fullmatch(transaction_id):
        raise ValueError("transaction_id must be one safe path component")
    path = (
        Path(workspace_root)
        / WORKING_ANNOTATIONS_DIRNAME
        / PRE_FINALIZE_DIRNAME
        / source_fingerprint
        / transaction_id
    )
    ensure_path_not_reparse_point(path)
    return path if path.is_dir() else None
