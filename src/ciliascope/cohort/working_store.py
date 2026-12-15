"""Store packages, measurements and per-image settings for a cohort. Before packaging,
field_settings.yaml holds individual decisions. Afterwards field_run.yaml records
channel overrides. Folder settings supply defaults.
"""
from __future__ import annotations

import functools
import os
import shutil
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from ciliascope.io.package.manifest_file import read_package_manifest_mapping_or_none
from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.batch.object_scope import (
    annotation_protected_types,
    annotation_protected_types_from_sources,
    recorded_hand_edited_types,
)

from ciliascope.batch.field_plan import (
    SAMPLE_ID_RECIPE_ID,
    SAMPLE_ID_SOURCE,
    cilium_model_and_signal_positions,
    image_channel_sources_of_files,
    sample_id_for,
    stains_taken_without_own_record,
)
from ciliascope.batch.predict import CILIUM_PREDICTED_ROLE, NUCLEUS_PREDICTED_ROLE
from ciliascope.batch.records import (
    channel_planes_of_record,
    cilium_channel_found_on,
    cilium_channel_moved_since_found,
    package_channel_planes_of_record,
    field_record_at_pixel_size,
    package_manifest_sha256,
    relabelled_field_record,
)
from ciliascope.contracts.basal_body_recipes import (
    centrosome_suggestions_lack_a_centrosome_channel,
)
from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.io.package.manifest_rewrite import rewrite_package_manifest
from ciliascope.io.source.channel_role_patching import fill_unidentified_channels
from ciliascope.io.source.stain_corrections import names_a_stain
from ciliascope.io.folder_run_layout import (
    DISCARD_COMPLETES_AT_NEXT_READ,
    DISCARD_PENDING_NAME,
    HELD_BEFORE_EDIT_DIRNAME,
    FIELD_RECORD_NAME,
    FIELDS_DIRNAME,
    INCOMING_PACKAGE_DIRNAME,
    INCOMING_RECORD_NAME,
    MEASURE_DIRNAME,
    NEW_PACKAGE_WAITS,
    OUTGOING_PACKAGE_DIRNAME,
    PACKAGE_DIRNAME,
    PACKAGE_SET_ASIDE,
    SUPERSEDED_PACKAGE_DIRNAME,
    CHANNELS_NAMED_FOR_THE_IMAGE_KEY,
    CILIUM_CHANNEL_MOVED_KEY,
    CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY,
    FOLDER_STAINS_NOT_IN_PACKAGE_KEY,
    PACKAGE_CHANNEL_FILE_POSITIONS_KEY,
    apply_incoming_record,
    discard_waiting_package,
    NamedForTheImage,
    field_record_is_edited,
    field_record_masks_to_find_again,
    package_channel_file_positions_of_record,
    package_to_be_in_place,
    with_named_for_the_image,
    with_package_pixel_size_record,
    read_field_record,
    record_once_waiting_package_is_in_place,
    remove_tree,
    restore_interrupted_package_swap,
    seal_incoming_record,
    write_incoming_record,
)
from ciliascope.cohort.snapshot_package import snapshot_channels, snapshot_to_write_request
from ciliascope.io.field_settings import (
    FieldSettings,
    field_settings_path,
    read_field_settings,
    write_field_settings,
)
from ciliascope.io.folder_channel_stains import (
    FOLDER_CHANNEL_STAIN_SOURCE,
    ChannelLayout,
    FolderChannelStains,
    channel_layout,
    folder_channel_stains_for,
    folder_channel_stains_path,
    folder_channel_stains_scope,
    read_folder_channel_stains,
    read_folder_channel_stains_marker_entries,
    write_folder_channel_stains,
)
from ciliascope.io.folder_pixel_size import (
    read_folder_chosen_sources,
    read_folder_pixel_size,
    write_folder_chosen_sources,
    write_folder_pixel_size,
)
from ciliascope.io.workspace.ciliaml_workspace import (
    is_ciliaml_measurement_run,
    refuse_writing_into_ciliaml_package,
)
from ciliascope.io.yaml_files import write_yaml
from ciliascope.io.calibration.image_pixel_size import ImagePixelSize, image_pixel_size
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    ChosenPixelSize,
    FilesPixelSizeStatement,
    FolderChosenSources,
    FolderPixelSize,
    FolderPixelSizeTaken,
    KeptPixelSize,
    files_pixel_size_statement,
    package_pixel_size_decision,
    pixel_size_decision_key,
    pixel_size_stated_by_channel,
)
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope.io.package.pixel_size_rewrite import PackagePixelSize, rewrite_package_pixel_size
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.knowledge.types import ChannelConvention
from ciliascope.contracts.provenance import MetadataSource, PixelSizeSource
from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.hashing import sha256_of_file
from ciliascope.io.workspace.durable_fs import DurabilityCapabilityError, move_tree_durably
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.source.folder_survey import FolderSurvey, FovGroup, field_source_folder
from ciliascope.io.package.object_counts import object_count
from ciliascope.io.package.reader import (
    load_sample_package,
    load_sample_payload,
    PackageChannelDeclaration,
    read_package_channel_declaration,
    read_package_marker_entries,
)
from ciliascope.knowledge.declared_markers import (
    local_declared_markers,
    package_marker_entries_to_carry,
)
from ciliascope.knowledge.channels.input_bindings import (
    cilium_channel_name_to_record,
    cilium_model_channel as settle_cilium_model_channel,
)
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibrary,
    MarkerLibraryEntry,
)
from ciliascope.io.package.write_request import (
    write_sample_package_from_request,
)
from ciliascope.io.workspace.working_annotations import (
    FolderPackageMasks,
    nucleus_mask_identity,
    WorkingAnnotationSnapshot,
    WorkingSnapshotMaskRecord,
)


def _mask_origin(snapshot) -> str:
    """``found`` when any mask came from a model, else ``drawn``."""

    if (
        snapshot.prediction_source_model_ids
        or snapshot.predicted_cilium_mask is not None
        or snapshot.predicted_nucleus_mask is not None
    ):
        return "found"
    return "drawn"


def _prediction_roles(snapshot) -> tuple[str, ...]:
    """Predicted mask roles present in one live snapshot."""

    roles = set(snapshot.prediction_source_model_ids)
    if snapshot.predicted_nucleus_mask is not None:
        roles.add(NUCLEUS_PREDICTED_ROLE)
    if snapshot.predicted_cilium_mask is not None:
        roles.add(CILIUM_PREDICTED_ROLE)
    return tuple(sorted(roles))


def _int_or_none(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _next_generation(record: dict) -> int:
    """Return the next monotonic mutation generation for a field record."""

    value = record.get("generation")
    current = int(value) if isinstance(value, int) and not isinstance(value, bool) else 0
    return current + 1


def _package_set_aside(
    error: DurabilityCapabilityError, state_left: str = PACKAGE_SET_ASIDE
) -> DurabilityCapabilityError:
    """Clone a refused-rename ``DurabilityCapabilityError`` with
    ``refused_while_in_use=True`` and ``state_left`` (default ``PACKAGE_SET_ASIDE``,
    or ``NEW_PACKAGE_WAITS`` / ``DISCARD_COMPLETES_AT_NEXT_READ``) so callers know
    intact packages await repair on the next read.
    """

    return DurabilityCapabilityError(
        error.capability,
        error.path,
        native_error_code=error.native_error_code,
        detail=error.detail,
        refused_while_in_use=True,
        in_use_known=error.in_use_known,
        state_left=state_left,
    )


def _keep_copy_before_edit(slot: CohortFieldSlot) -> None:
    """Preserve the first pre-edit package by copying it to a temporary directory and
    moving it durably into .package.before-edit.
    """

    held_dir = slot.field_dir / HELD_BEFORE_EDIT_DIRNAME
    if held_dir.exists():
        return
    copying = slot.field_dir / f"{HELD_BEFORE_EDIT_DIRNAME}.copying"
    remove_tree(copying)
    shutil.copytree(slot.package_dir, copying)
    move_tree_durably(copying, held_dir)


def _is_written_package(package_dir: Path) -> bool:
    """Whether a directory holds a fully written package, not a partial one."""

    return (package_dir / "sample.yaml").is_file()


@dataclass(frozen=True)
class PackageMaskFacts:
    """Manifest mask digests, absence declarations, prediction roles, hand-protected
    types and ``object_cardinality`` cached against ``sample.yaml``'s ``(ino,
    mtime_ns, size)`` stamp.
    """
    written_at: tuple[int, int, int]
    cilium_digest: str | None
    nucleus_digest: str | None
    confirmed_no_cilia: bool
    confirmed_no_nuclei: bool
    prediction_roles: tuple[str, ...]
    hand_annotation_types: tuple[str, ...]
    object_cardinality: str | None


@dataclass(frozen=True)
class CohortFieldSlot:
    """On-disk paths for one field under ``fields/<sample_id>/``: field directory,
    ``package/``, ``measure/`` and ``field_run.yaml``.
    """

    sample_id: str
    field_dir: Path
    package_dir: Path
    measure_dir: Path
    field_run_path: Path


@dataclass(frozen=True)
class CohortFieldStatus:
    """Field summary from the record and manifest, without opening arrays. An intact
    package awaiting repair still counts as present but may lack calibration (µm/px).
    Channel changes can invalidate unedited masks.
    """

    sample_id: str
    prefix: str
    source_folder: str
    phase: str | None
    edited: bool
    has_package: bool
    nucleus_count: int | None = None
    cilium_count: int | None = None
    pixel_size_um: float | None = None
    pixel_size_source: str | None = None
    origin: str | None = None
    prediction_roles: tuple[str, ...] = ()
    legacy_pair_current: bool | None = None
    nucleus_revision: int = 0
    package_settings_current: bool = True
    package_prediction_settings: Mapping | None = None
    prediction_complete: bool = False
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    prediction_settings_by_type: Mapping = field(default_factory=dict)
    requested_prediction_settings: Mapping = field(default_factory=dict)
    hand_edited_types: tuple[str, ...] = ()
    cilium_depends_on_nuclei: bool = False
    coupled: bool = False
    masks_to_find_again: bool = False

    def __post_init__(self) -> None:
        from ciliascope.batch.object_scope import freeze_record

        object.__setattr__(self, 'prediction_settings_by_type', freeze_record(self.prediction_settings_by_type or {}))
        object.__setattr__(self, 'requested_prediction_settings', freeze_record(self.requested_prediction_settings or {}))
        if self.package_prediction_settings is not None:
            object.__setattr__(self, 'package_prediction_settings', freeze_record(self.package_prediction_settings))


_FOLDER_RUN_CILIUM_PASS_KEYS = (
    "cilium_image",
    "cilium_image_plane",
    "cilium_marker_id",
    "marker_id_source",
    "signal_channels",
    "parent_link_count",
    "unresolved_parent_count",
    "inference_seconds",
    "phase_seconds",
    "worker_cold_start",
)
"""Field-record keys a folder run writes of the pass that found an image's cilia.

The channel the cilium model read and its stain, the signal planes as that
run named them, and the counts and timings of the pass. They are dropped
once a model finds the image's whole cilium mask again outside a folder
run, since none of them then describes the masks the package holds.
"""


@dataclass(frozen=True)
class ImagesOfChannelLayout:
    """Sample IDs matching one channel layout: all ``taking`` images, those
    ``with_own_stains`` (per-image overrides that a folder assignment replaces), and
    those ``with_package``.
    """

    taking: tuple[str, ...]
    with_own_stains: tuple[str, ...]
    with_package: tuple[str, ...]


@dataclass(frozen=True)
class FolderChannelStainsGiven:
    """Outcomes of applying folder stains. Distinguish relabelled packages from those
    needing new predictions and those kept to protect edits or basal-body
    suggestions. Omit unchanged matches.
    """

    replaced: tuple[str, ...] = ()
    relabelled: tuple[str, ...] = ()
    predicted_again: tuple[str, ...] = ()
    kept_edited: tuple[str, ...] = ()
    kept_for_basal_bodies: tuple[str, ...] = ()
    failed: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StatedPixelSize:
    """One pixel size in µm/px stated by image files, paired with the first image's
    ``source`` and count of images stating it.
    """

    pixel_size_um: float
    source: str
    images: int


@dataclass(frozen=True)
class FolderPixelSizeReach:
    """Preview which readable images would change calibration (µm/px) and which tables
    would become stale. Images with individual settings appear only in the file
    evidence.
    """

    pixel_size_um: float | None
    images: tuple[Path, ...] = ()
    taken: Mapping[str, FolderPixelSizeTaken] = field(default_factory=dict)
    changing: tuple[Path, ...] = ()
    measured: tuple[Path, ...] = ()
    stated_um_per_px: tuple[float, ...] = ()
    files_state: tuple[StatedPixelSize, ...] = ()
    images_read: int = 0
    chosen_sources_settle: tuple[Path, ...] = ()

    @property
    def every_image_states(self) -> StatedPixelSize | None:
        """The one pixel size every image of the folder states, if they all state one."""

        if len(self.files_state) == 1 and self.files_state[0].images == self.images_read:
            return self.files_state[0]
        return None


@dataclass(frozen=True)
class FolderPixelSizeGiven:
    """Packaged-image outcomes of recording or clearing a folder pixel size:
    ``rewritten`` sample IDs (arrays untouched, measurements stale), ``failed``
    ``(sample_id, reason)`` pairs, and ``kept`` first-channel paths whose files state
    no single value to revert to.
    """

    rewritten: tuple[str, ...] = ()
    failed: tuple[tuple[str, str], ...] = ()
    kept: tuple[Path, ...] = ()


@dataclass(frozen=True)
class _ImagePixelSizeReading:
    """Cached per-image pixel-size facts for folder-wide calibration queries: file
    ``statement`` (``None`` if unreadable), ``own`` override flag, ``recorded``
    package calibration, ``measured`` flag, and unpackaged conflict ``decision``.
    """

    first: Path
    paths: tuple[Path, ...]
    sample_id: str
    statement: FilesPixelSizeStatement | None
    own: bool
    recorded: PackagePixelSize | None
    measured: bool
    decision: ChosenPixelSize | None = None

    def settled(
        self, folder: FolderPixelSize | None, chosen: FolderChosenSources | None
    ) -> ImagePixelSize:
        """The image's pixel size under the folder's value ``folder`` and its ``chosen`` sources."""

        assert self.statement is not None
        return image_pixel_size(
            self.paths,
            None
            if self.decision is None
            else {pixel_size_decision_key(self.first): self.decision},
            folder_pixel_size=folder,
            folder_chosen_sources=chosen,
            statement=self.statement,
        )


@dataclass
class _StatedCount:
    """A pixel size images of the folder state, with the first one's source and how many state it."""

    pixel_size_um: float
    source: str
    images: int = 0


def _file_stamp(path: Path) -> tuple[int, int, int] | None:
    """What tells a file apart from a later one written in its place; ``None`` without one."""

    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _package_pixel_size_of(settled: ImagePixelSize) -> PackagePixelSize | None:
    """Convert a settled ``ImagePixelSize`` (with cross-check sources, drift in µm/px
    and per-channel statements) into ``PackagePixelSize``, or ``None`` if unsettled.
    """

    if settled.pixel_size_um is None or settled.source is None:
        return None
    return PackagePixelSize(
        pixel_size_um=float(settled.pixel_size_um),
        source=str(settled.source),
        cross_checked_sources=settled.cross_checked_sources,
        drift_um_per_px=settled.drift_um_per_px,
        stated_um_per_px=settled.cross_checked_stated_um_per_px,
        stated_by_channel=dict(settled.stated_by_channel),
    )


def _pixel_size_under_folder(
    settled: ImagePixelSize, recorded: PackagePixelSize | None
) -> PackagePixelSize | None:
    """Resolve the target ``PackagePixelSize`` for an image without an individual
    override under a folder value.

    Uses the folder value when taken, otherwise retains a non-folder ``recorded``
    package calibration, or falls back to the file-settled value (or ``recorded`` if
    files settle to none).
    """

    if settled.settled_by == "folder_value":
        return _package_pixel_size_of(settled)
    from_files = _package_pixel_size_of(settled)
    if recorded is not None and recorded.source != FOLDER_PIXEL_SIZE_SOURCE:
        return recorded
    return from_files if from_files is not None else recorded


def _stated_by_package_channel(
    stated_by_file: Mapping[int, Mapping[str, float]],
    file_positions: Sequence[int] | None,
) -> dict[int, dict[str, float]]:
    """Re-key per-file pixel-size statements to package channel indices using
    ``file_positions``, returning ``{}`` unless every file position in
    ``stated_by_file`` is present in the package.
    """

    if not stated_by_file or file_positions is None:
        return {}
    if sorted(file_positions) != sorted(stated_by_file):
        return {}
    return {
        package_position: dict(stated_by_file[file_position])
        for package_position, file_position in enumerate(file_positions)
    }


def _same_pixel_size(first: PackagePixelSize | None, second: PackagePixelSize | None) -> bool:
    """Whether two images' pixel sizes are one value from one source."""

    if first is None or second is None:
        return first is second
    return (
        float(first.pixel_size_um) == float(second.pixel_size_um)
        and first.source == second.source
    )


_UNREADABLE_PIXEL_SIZE_ERRORS = (
    CiliaScopeError,
    ValueError,
    LeicaSidecarMalformed,
    KeyenceSidecarMalformed,
    OSError,
)
"""What resolving an image's files raises when its pixel-size metadata
cannot be read. Folder-wide pixel-size passes skip such an image; opening
it is where the defect is reported."""


RelabelOutcome = Literal["relabelled", "already_so"]
"""What :meth:`CohortWorkingStore.relabel_field` did: wrote the package's
manifest, or found it already declaring what it was asked to."""


@dataclass(frozen=True)
class ImageChannelLabels:
    """Per-image channel stains, deferred not-measured flags, ``cilium_model_channel``,
    carried markers and basal-body opt-out keyed by file position so they transfer
    across packages with different channel subsets or orderings.

    Package channels whose file position lies outside ``covered`` retain their
    existing declaration.
    """

    covered: frozenset[int]
    stains: Mapping[int, str]
    deferred: frozenset[int] = frozenset()
    cilium_model_channel: int | None = None
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    basal_body_suggestion_disabled: bool | None = None


def _named_for_the_image_of(slot: CohortFieldSlot) -> NamedForTheImage:
    """Read per-image channel overrides from ``field_run.yaml``, returning an empty
    ``NamedForTheImage`` if absent or unreadable.
    """

    try:
        return NamedForTheImage.from_record(read_field_record(slot.field_dir))
    except ValueError:
        return NamedForTheImage()


def _channel_read_under_unsettled_stains(
    named: int | None,
    record: Mapping[str, object] | None,
    stains: Sequence[str | None],
    *,
    library: MarkerLibrary,
    field_prefix: str,
) -> int | None:
    """Return the package cilium-model channel to preserve when ``stains`` leave it
    ambiguous, or ``None`` when ``stains`` settle it unambiguously or no candidate
    remains valid.

    Prefers ``named``, falling back to the channel a folder run originally used while
    its stain still matches, accepting a candidate only when the channel-binding rule
    selects it under ``stains``.
    """

    try:
        cilium_model_and_signal_positions(stains, library=library, field_prefix=field_prefix)
    except CiliaScopeError:
        pass
    else:
        return None
    for candidate in (named, cilium_channel_found_on(record, stains)):
        if candidate is None or not 0 <= candidate < len(stains):
            continue
        try:
            read, _signals, _reason = cilium_model_and_signal_positions(
                stains, library=library, field_prefix=field_prefix, named_index=candidate
            )
        except CiliaScopeError:
            continue
        if read == candidate:
            return candidate
    return None


def _named_for_the_image_after(
    earlier: NamedForTheImage,
    declared: PackageChannelDeclaration,
    channels: SampleChannels,
    cilium_model_channel: int | None,
    file_positions: Sequence[int],
    *,
    library: MarkerLibrary,
    folder_cilium_model_channel: int | None,
) -> NamedForTheImage:
    """Compute updated file-position per-image overrides after relabelling a package
    from ``declared`` to ``channels``.

    Adds overrides (or ``not_measured`` entries when unstained) for every changed
    channel while preserving untouched overrides in ``earlier``, and records an
    explicit per-image ``cilium_model_channel`` whenever
    ``folder_cilium_model_channel`` would otherwise override the channel this image
    reads.
    """

    markers = {
        assignment.index: assignment.marker_id
        for assignment in channels
        if names_a_stain(assignment.marker_id)
    }
    own_markers = dict(earlier.markers)
    not_measured = set(earlier.not_measured)
    for assignment in declared.channels:
        before = assignment.marker_id if names_a_stain(assignment.marker_id) else None
        after = markers.get(assignment.index)
        if after == before:
            continue
        position = file_positions[assignment.index]
        own_markers.pop(position, None)
        not_measured.discard(position)
        if after is None:
            not_measured.add(position)
        else:
            own_markers[position] = (after, "user_confirmed")
    if cilium_model_channel is not None:
        reads: int | None = cilium_model_channel
    else:
        try:
            settled = settle_cilium_model_channel(channels, library).assignment
        except ValueError:
            settled = None
        reads = None if settled is None else settled.index
    if folder_cilium_model_channel is not None and folder_cilium_model_channel not in file_positions:
        # The folder names a channel the package does not hold, whose stain
        # cannot be read here; the channel the image reads is kept as its
        # own, so that name cannot stand over it.
        own = reads
    else:
        own = cilium_channel_name_to_record(
            channels,
            library,
            read_channel_index=reads,
            inherited_named_index=(
                None
                if folder_cilium_model_channel is None
                else file_positions.index(folder_cilium_model_channel)
            ),
        )
    named = None if own is None else file_positions[own]
    return NamedForTheImage(
        markers=own_markers, not_measured=frozenset(not_measured), cilium_model_channel=named
    )


def _names_channels(settings: FieldSettings) -> bool:
    return bool(
        settings.channel_marker_ids
        or settings.channels_not_measured
        or settings.cilium_model_channel is not None
    )


@dataclass(frozen=True)
class LaterInWorkingCopy:
    """Flags showing whether a field's working copy holds newer ``masks``, a newer
    absence ``declaration``, or differs with unknown order (``undecided``) relative
    to the folder package.
    """

    masks: bool
    declaration: bool
    undecided: bool = False


def _changes_the_folder(method):
    """Drop the store's held statuses once ``method`` has written (see ``statuses_read_once``)."""

    @functools.wraps(method)
    def writing(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            with self._held_statuses_lock:
                self._held_statuses = None

    return writing


class CohortWorkingStore:
    """Manage field packages, records and folder defaults. Writes hold a process-local
    field lock. Reads repair interrupted swaps and refresh cached records when file
    stamps change.
    """

    def __init__(self, output_dir: str | Path, survey: FolderSurvey) -> None:
        self._output_dir = Path(output_dir)
        self._survey = survey
        # The statuses held by ``statuses_read_once``: the thread holding
        # them, how deeply its blocks nest, and the reading (``None`` until
        # one is made, or once a write through this store drops it).
        self._held_statuses_lock = threading.Lock()
        self._holding_thread: int | None = None
        self._hold_depth = 0
        self._held_statuses: tuple[CohortFieldStatus, ...] | None = None
        # Per field: the manifest facts of its package (PackageMaskFacts),
        # read again only when the manifest has been rewritten.
        self._package_mask_facts: dict[
            str, PackageMaskFacts
        ] = {}
        # Per field and object type: the stored mask's digest and the digest
        # of the array a read made of it, where reading changed the array
        # (a label split into its pieces, a stray piece dropped).
        self._read_changes: dict[str, dict[str, tuple[object, str]]] = {}
        self._prediction_context = {}
        self._prediction_package_context = {}
        self._prediction_depends = False
        self._prediction_coupled = False
        # Per field: which file its package manifest is, when and at what
        # size it was written, and the pixel-size decision it records.
        self._package_pixel_size_decisions: dict[
            str, tuple[tuple[int, int, int], float | KeptPixelSize | ChosenPixelSize | None]
        ] = {}
        # What every image states and records about its pixel size, keyed
        # by the file-reads holder, the conventions and the identities of
        # every package manifest, field settings and field record then
        # (``_image_pixel_size_readings``).
        self._pixel_size_readings: tuple[object, tuple[_ImagePixelSizeReading, ...]] | None = None
        # Per field: when and at what size its record was written, and the
        # record as read then, for the listing of every field's state.
        self._listed_records: dict[str, tuple[tuple[int, int], dict]] = {}
        # Per field: the identities of its field settings and field record,
        # and the per-image overrides they held then (see channel_decisions).
        self._channel_decisions: dict[str, tuple[tuple[object, ...], object]] = {}

    @property
    def output_dir(self) -> Path:
        """Directory holding this cohort’s working state."""
        return self._output_dir

    @property
    def fields_root(self) -> Path:
        """Parent directory of all per-field slots."""
        return self._output_dir / FIELDS_DIRNAME

    def sample_id_for_prefix(self, prefix: str) -> str:
        """Compute the ``sample_id`` for a flat-folder ``prefix`` directly under the
        survey root. Nested folders with repeated prefixes require resolving by
        group.
        """

        return sample_id_for(self._survey.folder, prefix)

    def sample_id_for_group(self, group: FovGroup) -> str:
        """Compute the ``sample_id`` for ``group`` relative to the survey root, matching
        folder runs and agreeing with flat-folder prefixes when unnested.
        """

        return sample_id_for(
            field_source_folder(group), group.prefix, root=self._survey.folder
        )

    def slot_for(self, sample_id: str) -> CohortFieldSlot:
        """Return the ``CohortFieldSlot`` paths for ``sample_id`` without creating
        directories.
        """
        field_dir = self.fields_root / sample_id
        return CohortFieldSlot(
            sample_id=sample_id,
            field_dir=field_dir,
            package_dir=field_dir / PACKAGE_DIRNAME,
            measure_dir=field_dir / MEASURE_DIRNAME,
            field_run_path=field_dir / FIELD_RECORD_NAME,
        )

    def field_record(self, sample_id: str) -> dict | None:
        # An unreadable record reads as absent, as it does for a folder run:
        # a scan across a whole cohort must not abort on one malformed
        # field_run.yaml.
        """Read ``field_run.yaml`` for ``sample_id``, returning ``None`` if absent or
        unreadable.
        """
        return read_field_record(self.slot_for(sample_id).field_dir)

    def field_phase(self, sample_id: str) -> str | None:
        """Return the string ``status`` from ``field_run.yaml``, or ``None`` if absent
        or non-string.
        """
        record = self.field_record(sample_id)
        if record is None:
            return None
        phase = record.get("status")
        return phase if isinstance(phase, str) else None

    def is_edited(self, sample_id: str) -> bool:
        """Return ``True`` if ``field_run.yaml`` marks ``sample_id`` as edited by hand."""
        return field_record_is_edited(self.field_record(sample_id))

    def field_settings(self, sample_id: str) -> FieldSettings | None:
        """Read ``field_settings.yaml`` for ``sample_id``, returning ``None`` if absent
        or unreadable (packaged fields store calibration and stains in their
        package).
        """

        return read_field_settings(self.slot_for(sample_id).field_dir)

    def field_settings_of_image(self, first_file: str | Path) -> FieldSettings | None:
        """Read ``field_settings.yaml`` for the image identified by ``first_file``,
        returning ``None`` if unrecognised, already packaged, or unset.
        """

        key = pixel_size_decision_key(first_file)
        for group in self._survey.fov_groups:
            if not group.paths or pixel_size_decision_key(group.paths[0]) != key:
                continue
            slot = self.slot_for(self.sample_id_for_group(group))
            if _is_written_package(slot.package_dir):
                return None
            return read_field_settings(slot.field_dir)
        return None

    def record_field_settings(self, sample_id: str, settings: FieldSettings) -> bool:
        """Write (or delete when empty) ``field_settings.yaml`` under
        ``field_dir_lock``, merging carried marker definitions, and return whether
        disk changed.

        Returns ``False`` without writing if the field already has a package or if
        ``settings`` is empty with no existing file. Raises
        ``CarriedMarkerDefinitionRefused`` on conflicting marker definitions and
        ``ValueError`` if ``cilium_model_channel`` carries a non-cilium stain.
        """

        slot = self.slot_for(sample_id)
        with field_dir_lock(slot.field_dir):
            if _is_written_package(slot.package_dir):
                return False
            if settings.is_empty() and not field_settings_path(slot.field_dir).exists():
                return False
            slot.field_dir.mkdir(parents=True, exist_ok=True)
            write_field_settings(
                slot.field_dir,
                sample_id,
                replace(
                    settings,
                    marker_entries=(
                        *settings.marker_entries,
                        *self.carried_marker_entries_of(sample_id),
                    ),
                ),
            )
            return True

    def carried_marker_entries_of(self, sample_id: str) -> tuple[MarkerLibraryEntry, ...]:
        """Return custom marker definitions carried by the folder assignment,
        ``field_settings.yaml`` and package (in that precedence order), sorted by
        ``marker_id``, without modifying the local marker library.

        Raises ``CarriedMarkerDefinitionRefused`` if any record's definitions are
        unreadable or disagree in category or bindability with local or sibling
        definitions.
        """

        slot = self.slot_for(sample_id)
        settings = read_field_settings(slot.field_dir)
        groups = (
            (
                read_folder_channel_stains_marker_entries(self.output_dir),
                folder_channel_stains_scope(self.output_dir),
            ),
            (
                () if settings is None else settings.marker_entries,
                f"the record of settings of {sample_id}",
            ),
            (
                read_package_marker_entries(slot.package_dir),
                f"the manifest of sample {sample_id} ({slot.package_dir})",
            ),
        )
        declared = local_declared_markers()
        carried: dict[str, MarkerLibraryEntry] = {}
        for entries, scope in groups:
            declared = declared.with_carried_entries(entries, scope=scope)
            for entry in entries:
                carried.setdefault(entry.marker_id, entry)
        return tuple(carried[marker_id] for marker_id in sorted(carried))

    @staticmethod
    def _package_record_change(
        sample_id: str,
        snapshot: WorkingAnnotationSnapshot,
        *,
        source_folder: str | Path,
        pixel_size_um: float,
        pixel_size_um_source: str,
        mark_edited: bool,
    ) -> tuple[dict[str, object], tuple[str, ...]]:
        """Build ``(set_keys, unset_keys)`` for ``field_run.yaml`` after writing
        ``snapshot``: counts, calibration, ``origin``, ``prediction_roles`` and
        ``status`` (``"edited"`` or ``"predicted"``), dropping measure ``settings``
        so later measurements do not reuse stale tables.
        """

        roles = _prediction_roles(snapshot)
        set_keys: dict[str, object] = {
            "sample_id": sample_id,
            "status": "edited" if mark_edited else "predicted",
            "source_folder": str(source_folder),
            "nucleus_count": object_count(snapshot.nucleus_mask, snapshot.nucleus_objects),
            "cilium_count": object_count(snapshot.cilium_mask, snapshot.cilium_objects),
            "pixel_size_um": float(pixel_size_um),
            "pixel_size_um_source": str(pixel_size_um_source),
            "origin": _mask_origin(snapshot),
        }
        unset_keys = ["settings"]
        if roles:
            set_keys["prediction_roles"] = list(roles)
        else:
            unset_keys.append("prediction_roles")
        if mark_edited:
            set_keys["edited"] = True
        return set_keys, tuple(unset_keys)

    @_changes_the_folder
    def mark_edited(self, sample_id: str, *, source_folder: str | Path) -> None:
        """Mark ``sample_id`` as ``status="edited"`` and ``edited=True`` under
        ``field_dir_lock`` and increment ``generation``, preserving all other
        ``field_run.yaml`` keys so folder prediction skips the field.
        """

        slot = self.slot_for(sample_id)
        slot.field_dir.mkdir(parents=True, exist_ok=True)
        # A folder run reads this flag to skip an edited field, so the flag
        # and a run's record write for the same field must not interleave.
        with field_dir_lock(slot.field_dir):
            record = self.field_record(sample_id) or {
                "sample_id": sample_id,
                "source_folder": str(source_folder),
            }
            record["source_folder"] = str(source_folder)
            record["status"] = "edited"
            record["edited"] = True
            record["generation"] = _next_generation(record)
            write_yaml(slot.field_run_path, record)

    @_changes_the_folder
    def discard_unwritten_edit(
        self, sample_id: str, *, record_before: dict | None, package_before: str | None
    ) -> None:
        """Restore the pre-edit package and field record under the field lock. Remove a
        newly created package if none existed before. Refuse a manifest mismatch
        without a backup. A blocked swap can leave the discard pending until the next
        read.
        """

        slot = self.slot_for(sample_id)
        if not slot.field_dir.is_dir():
            return
        held_dir = slot.field_dir / HELD_BEFORE_EDIT_DIRNAME
        outgoing_dir = slot.field_dir / OUTGOING_PACKAGE_DIRNAME
        with field_dir_lock(slot.field_dir):
            discard_waiting_package(slot.field_dir)
            if _is_written_package(held_dir):
                # Said before anything moves, so a repair after refused moves
                # puts back the package from before the edit, and never the
                # discarded edit's (see DISCARD_PENDING_NAME).
                marker = slot.field_dir / DISCARD_PENDING_NAME
                write_yaml(marker, {"record": record_before})
                replaced = slot.package_dir.exists()
                if replaced:
                    remove_tree(outgoing_dir)
                    try:
                        move_tree_durably(slot.package_dir, outgoing_dir)
                    except DurabilityCapabilityError:
                        # Nothing moved: the edit stays, and so does its record.
                        marker.unlink(missing_ok=True)
                        raise
                try:
                    move_tree_durably(held_dir, slot.package_dir)
                except DurabilityCapabilityError as error:
                    if not replaced:
                        raise _package_set_aside(error, DISCARD_COMPLETES_AT_NEXT_READ) from error
                    # The package of the edit goes back at once, so a refused
                    # discard leaves the folder as it was before it.
                    try:
                        move_tree_durably(outgoing_dir, slot.package_dir)
                    except DurabilityCapabilityError as restore_error:
                        if not restore_error.refused_while_in_use:
                            raise restore_error from error
                        # package/ is absent: the next read puts back the
                        # package from before the edit, and its record.
                        raise _package_set_aside(
                            restore_error, DISCARD_COMPLETES_AT_NEXT_READ
                        ) from error
                    marker.unlink(missing_ok=True)
                    raise
                remove_tree(outgoing_dir)
                marker.unlink(missing_ok=True)
            elif package_before is None:
                if slot.package_dir.exists():
                    remove_tree(outgoing_dir)
                    move_tree_durably(slot.package_dir, outgoing_dir)
                    remove_tree(outgoing_dir)
            elif self._manifest_digest_in_place(slot) != package_before:
                # The package in place is not the one from before the edit,
                # and that one is no longer kept (the edit was let go after
                # it was written). The record from before the edit would
                # describe a package the folder no longer holds, so the edit
                # and its record stay together.
                raise InputRefusal(
                    "The image's masks from before the edit are no longer kept, so the "
                    "run keeps the edited masks."
                )
            remove_tree(held_dir)
            if record_before is None:
                slot.field_run_path.unlink(missing_ok=True)
            else:
                current = self.field_record(sample_id) or {}
                record = dict(record_before)
                record["generation"] = max(
                    _next_generation(current), _next_generation(record_before)
                )
                write_yaml(slot.field_run_path, record)

    def package_manifest_before_edit(self, sample_id: str) -> str | None:
        """Return the SHA-256 of ``sample.yaml`` for the in-place package (or the
        package pending swap repair), or ``None`` if absent or unreadable.
        """

        return self._manifest_digest_in_place(self.slot_for(sample_id))

    @staticmethod
    def _manifest_digest_in_place(slot: CohortFieldSlot) -> str | None:
        source = (
            slot.package_dir
            if _is_written_package(slot.package_dir)
            else package_to_be_in_place(slot.field_dir)
        )
        if source is None:
            return None
        try:
            return sha256_of_file(source / "sample.yaml")
        except OSError:
            return None

    @_changes_the_folder
    def drop_folder_before_edit(self, sample_id: str) -> None:
        """Delete ``.package.before-edit`` under ``field_dir_lock`` once an edit is
        kept, retaining it if it is currently the only complete package awaiting swap
        repair.
        """

        field_dir = self.slot_for(sample_id).field_dir
        held_dir = field_dir / HELD_BEFORE_EDIT_DIRNAME
        if held_dir.exists():
            with field_dir_lock(field_dir):
                if package_to_be_in_place(field_dir) != held_dir:
                    remove_tree(held_dir)

    @_changes_the_folder
    def materialize(
        self,
        sample_id: str,
        snapshot: WorkingAnnotationSnapshot,
        *,
        source_folder: str | Path,
        annotator: str,
        annotator_source: MetadataSource,
        slide_id: str | None,
        slide_id_source: MetadataSource | None,
        source_fingerprint: str,
        plugin_version: str | None,
        mask_schema: str,
        pixel_size_um: float,
        pixel_size_um_source: PixelSizeSource,
        annotator_source_recipe_id: str | None = None,
        slide_id_source_recipe_id: str | None = None,
        pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = (),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None,
        pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
        mark_edited: bool = True,
        hold_replaced_package: bool = False,
        cilium_masks_found_whole: bool = False,
    ) -> None:
        """Replace a field package and record under the field lock. Carry channel
        overrides forward, invalidate measurements and optionally keep the first
        replaced package for undo. Read-time normalization alone does not advance
        nucleus_revision.

        A blocked swap may leave the staged package awaiting installation on the next
        read. Check the state on DurabilityCapabilityError before retrying.
        """

        slot = self.slot_for(sample_id)
        refuse_writing_into_ciliaml_package(slot.package_dir)
        slot.field_dir.mkdir(parents=True, exist_ok=True)

        # Hold the field lock across the whole swap so a folder run cannot
        # move this field's package at the same instant. A folder run holds
        # it only for its own swap, never across inference, so this wait is
        # one swap at most.
        with field_dir_lock(slot.field_dir):
            # Repair a half-finished swap before the temporary directories
            # are cleared: the repair can move a stranded package back into
            # place, and clearing first would delete the only surviving copy.
            try:
                self._heal_interrupted_swap(slot)
            except DurabilityCapabilityError as error:
                if error.refused_while_in_use and not _is_written_package(slot.package_dir):
                    # The package is still set aside from an earlier refused
                    # swap and could not be moved back for this write either.
                    raise _package_set_aside(error) from error
                raise

            # The package writer refuses an occupied directory, so the new
            # package is written to .package.incoming and swapped in: the old
            # package moves out first, then the new one moves in. A crash
            # between the two moves leaves the package whole in a swap
            # directory, and _heal_interrupted_swap puts it in place at the
            # next read.
            incoming_dir = slot.field_dir / INCOMING_PACKAGE_DIRNAME
            outgoing_dir = slot.field_dir / OUTGOING_PACKAGE_DIRNAME
            (slot.field_dir / INCOMING_RECORD_NAME).unlink(missing_ok=True)
            remove_tree(incoming_dir)
            remove_tree(outgoing_dir)

            # Record entries for this package; written beside it before the
            # package itself (see the docstring's Notes).
            set_keys, unset_keys = self._package_record_change(
                sample_id,
                snapshot,
                source_folder=source_folder,
                pixel_size_um=pixel_size_um,
                pixel_size_um_source=pixel_size_um_source,
                mark_edited=mark_edited,
            )
            previous_record = self.field_record(sample_id) or {}
            type_settings = {
                target: dict(value) for target, value in snapshot.prediction_settings_by_type.items()
                if f'{target}_predicted' in _prediction_roles(snapshot)
            }
            hand_edited = recorded_hand_edited_types(previous_record)
            hand_edited.update(annotation_protected_types(snapshot.parent_links, snapshot.basal_body_annotations))
            attributed = set()
            previous_masks = self.package_mask_record(sample_id)
            if mark_edited and _is_written_package(slot.package_dir):
                previous_package = load_sample_package(slot.package_dir)
                if snapshot.parent_links != previous_package.parent_links:
                    hand_edited.update(('nucleus', 'cilium'))
                if snapshot.basal_body_annotations != previous_package.basal_body_annotations:
                    hand_edited.add('cilium')
            from ciliascope.hashing import hash_sample_array
            for target, mask in (("cilium", snapshot.cilium_mask), ("nucleus", snapshot.nucleus_mask)):
                settings_for_type = type_settings.get(target, {})
                baseline = settings_for_type.get("result_mask_sha256")
                digest = None if mask is None else hash_sample_array(mask)
                old_digest = None if previous_masks is None else previous_masks[0 if target == 'cilium' else 1]
                if digest != old_digest:
                    attributed.add(target)
                if settings_for_type.get("handmade") or (
                    baseline and mask is not None and digest != baseline
                ):
                    hand_edited.add(target)
                elif mark_edited and not baseline and mask is not None and np.any(mask):
                    hand_edited.add(target)
            if mark_edited and not attributed and not hand_edited:
                hand_edited.update(
                    target for target, mask in (("cilium", snapshot.cilium_mask), ("nucleus", snapshot.nucleus_mask))
                    if mask is not None
                )
            nucleus_digest = None if snapshot.nucleus_mask is None else hash_sample_array(snapshot.nucleus_mask)
            # Nuclei that differ from the stored ones only as reading them
            # changed them are the same nuclei; a cilium prior made from
            # them stays current.
            nucleus_read_as = self._read_changes.get(sample_id, {}).get("nucleus")
            nucleus_changed = previous_masks is None or (
                previous_masks[1] != nucleus_digest
                and nucleus_read_as != (previous_masks[1], nucleus_digest)
            )
            nucleus_revision = int(previous_record.get('nucleus_revision', 0)) + int(nucleus_changed)
            set_keys['nucleus_revision'] = nucleus_revision
            cilium_settings = type_settings.get('cilium')
            previous_cilium = (previous_record.get('prediction_settings_by_type') or {}).get('cilium')
            if cilium_settings and cilium_settings.get('depends_on_nuclei') and cilium_settings != previous_cilium:
                cilium_settings['nucleus_prior_revision'] = nucleus_revision
            set_keys["prediction_settings_by_type"] = type_settings
            set_keys["hand_edited_types"] = sorted(hand_edited)
            if cilium_masks_found_whole:
                found_set, found_unset = self._record_change_after_cilia_found_again(
                    slot, sample_id, snapshot
                )
                set_keys.update(found_set)
                unset_keys = (*unset_keys, *found_unset)
            # The field settings are removed when the package is put in place;
            # their per-image overrides move into the field record, so a folder
            # run plans the image with them. An image that had a package
            # already keeps its overrides there, with the channels the
            # snapshot declares differently from that package added.
            settings = read_field_settings(slot.field_dir)
            if settings is not None:
                set_keys.update(settings.named_for_the_image().to_record())
            else:
                named = self._named_for_the_image_on_canvas(slot, sample_id, snapshot)
                if named is not None:
                    entries = named.to_record()
                    set_keys.update(entries)
                    unset_keys = (
                        *unset_keys,
                        *(
                            key
                            for key in (
                                CHANNELS_NAMED_FOR_THE_IMAGE_KEY,
                                CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY,
                            )
                            if key not in entries
                        ),
                    )
            write_incoming_record(slot.field_dir, set_keys=set_keys, unset_keys=unset_keys)
            stated_by_channel = self._stated_by_channel_of_snapshot(
                slot, sample_id, snapshot, set_keys=set_keys, unset_keys=unset_keys
            )
            # The package carries the definitions of the lab's own markers its
            # channels name, so a machine without those markers still reads them.
            snapshot = replace(
                snapshot,
                marker_entries=(
                    *snapshot.marker_entries,
                    *self.carried_marker_entries_of(sample_id),
                ),
            )
            request = snapshot_to_write_request(
                snapshot,
                package_dir=incoming_dir,
                sample_id=sample_id,
                sample_id_source=SAMPLE_ID_SOURCE,
                sample_id_source_recipe_id=SAMPLE_ID_RECIPE_ID,
                annotator=annotator,
                annotator_source=annotator_source,
                annotator_source_recipe_id=annotator_source_recipe_id,
                slide_id=slide_id,
                slide_id_source=slide_id_source,
                slide_id_source_recipe_id=slide_id_source_recipe_id,
                source_fingerprint=source_fingerprint,
                plugin_version=plugin_version,
                mask_schema=mask_schema,
                pixel_size_um=pixel_size_um,
                pixel_size_um_source=pixel_size_um_source,
                pixel_size_um_cross_checked_sources=pixel_size_um_cross_checked_sources,
                pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                    pixel_size_um_cross_check_drift_warning_absolute_um_per_px
                ),
                pixel_size_um_cross_checked_stated_um_per_px=(
                    pixel_size_um_cross_checked_stated_um_per_px
                ),
                pixel_size_um_stated_by_channel=stated_by_channel,
            )
            write_sample_package_from_request(request)
            seal_incoming_record(slot.field_dir)

            previous_set_aside = slot.package_dir.exists()
            held_dir = slot.field_dir / HELD_BEFORE_EDIT_DIRNAME
            # On an edit's first write the package replaced is what the folder
            # held before the edit; it moves straight into .package.before-edit
            # and stays until the edit is kept (drop_folder_before_edit) or
            # discarded (discard_unwritten_edit). No rename is left once the
            # new package and its record are in place, so a refusal can never
            # come after the write has landed.
            set_aside_dir = (
                held_dir
                if hold_replaced_package and previous_set_aside and not held_dir.exists()
                else outgoing_dir
            )
            if previous_set_aside:
                move_tree_durably(slot.package_dir, set_aside_dir)
            try:
                move_tree_durably(incoming_dir, slot.package_dir)
            except DurabilityCapabilityError as error:
                if not previous_set_aside:
                    if not error.refused_while_in_use:
                        raise
                    # The image had no package. The new one waits whole in
                    # .package.incoming, and the next read puts it in place
                    # unless the edit is discarded first.
                    raise _package_set_aside(error, NEW_PACKAGE_WAITS) from error
                # The new package could not be moved in. The earlier one goes
                # back at once, so the folder is never left without the
                # field's package waiting for the next read to repair it.
                try:
                    move_tree_durably(set_aside_dir, slot.package_dir)
                except DurabilityCapabilityError as restore_error:
                    if not restore_error.refused_while_in_use:
                        raise restore_error from error
                    # Both packages remain intact. The next read installs the
                    # new package and record from .package.incoming unless
                    # the edit is discarded first, restoring the old package.
                    raise _package_set_aside(restore_error) from error
                raise
            # Also removes the field settings file.
            apply_incoming_record(slot.field_dir)
            remove_tree(outgoing_dir)

    def _named_for_the_image_on_canvas(
        self,
        slot: CohortFieldSlot,
        sample_id: str,
        snapshot: WorkingAnnotationSnapshot,
    ) -> NamedForTheImage | None:
        """Compute updated per-image channel overrides from diffs between ``snapshot``
        and the in-place package under ``field_dir_lock``.

        Returns ``None`` if no package exists, channel declarations cannot be read,
        the channel index sets differ, or package file positions cannot be
        determined.
        """

        if not _is_written_package(slot.package_dir):
            return None
        try:
            declared = read_package_channel_declaration(slot.package_dir)
            channels = snapshot_channels(snapshot)
        except ValueError:
            return None
        if declared is None:
            return None
        canvas = sorted(assignment.index for assignment in channels)
        if canvas != sorted(assignment.index for assignment in declared.channels):
            return None
        group = self._group_of_sample(sample_id)
        positions = self._file_positions_of_package(
            slot, read_field_record(slot.field_dir), declared, group
        )
        if positions is None:
            return None
        return _named_for_the_image_after(
            _named_for_the_image_of(slot),
            declared,
            channels,
            snapshot.spec_overrides.cilium_bootstrap_channel_index,
            positions,
            library=self._library_of_package(
                slot,
                sample_id,
                tuple(snapshot.marker_entries),
                carried_scope=f"the canvas of {sample_id}",
            ),
            folder_cilium_model_channel=self._folder_cilium_model_channel_of(group),
        )

    def _record_change_after_cilia_found_again(
        self,
        slot: CohortFieldSlot,
        sample_id: str,
        snapshot: WorkingAnnotationSnapshot,
    ) -> tuple[dict[str, object], tuple[str, ...]]:
        """Return ``(set_keys, unset_keys)`` to clear stale cilium-pass flags and keys
        after a model re-predicts the whole cilium mask. Drops
        ``CILIUM_CHANNEL_MOVED_KEY``, ``FOLDER_STAINS_NOT_IN_PACKAGE_KEY`` and
        ``_FOLDER_RUN_CILIUM_PASS_KEYS`` while keeping nucleus metadata. It also
        drops ``predict_settings`` (substituting
        ``PACKAGE_CHANNEL_FILE_POSITIONS_KEY`` when channel order is non-identity)
        only if package file positions can be determined and match
        ``snapshot.image``.
        """

        record = read_field_record(slot.field_dir)
        if not record:
            return {}, ()
        unset_keys: list[str] = [
            CILIUM_CHANNEL_MOVED_KEY,
            FOLDER_STAINS_NOT_IN_PACKAGE_KEY,
            *_FOLDER_RUN_CILIUM_PASS_KEYS,
        ]
        if not isinstance(record.get("predict_settings"), Mapping):
            return {}, tuple(unset_keys)
        image = np.asarray(snapshot.image)
        declared = (
            read_package_channel_declaration(slot.package_dir)
            if _is_written_package(slot.package_dir)
            else None
        )
        if declared is None or image.ndim != 3 or len(declared.channels) != image.shape[0]:
            return {}, tuple(unset_keys)
        positions = self._file_positions_of_package(
            slot, record, declared, self._group_of_sample(sample_id)
        )
        if positions is None:
            return {}, tuple(unset_keys)
        unset_keys.append("predict_settings")
        if positions == tuple(range(len(positions))):
            unset_keys.append(PACKAGE_CHANNEL_FILE_POSITIONS_KEY)
            return {}, tuple(unset_keys)
        return {PACKAGE_CHANNEL_FILE_POSITIONS_KEY: list(positions)}, tuple(unset_keys)

    def _stated_by_channel_of_snapshot(
        self,
        slot: CohortFieldSlot,
        sample_id: str,
        snapshot: WorkingAnnotationSnapshot,
        *,
        set_keys: Mapping[str, object],
        unset_keys: Sequence[str],
    ) -> dict[int, dict[str, float]]:
        """Return per-channel file pixel-size statements keyed by ``snapshot`` channel
        index for multi-file folder images with disagreeing channel calibrations.

        Uses ``PACKAGE_CHANNEL_FILE_POSITIONS_KEY`` (accounting for pending
        ``set_keys`` and ``unset_keys``) or identity order when counts match. Returns
        ``{}`` for single-file, unknown, unreadable or agreeing images.
        """

        group = self._group_of_sample(sample_id)
        if group is None or len(group.paths) < 2:
            return {}
        try:
            stated_by_file = pixel_size_stated_by_channel(
                tuple(Path(path) for path in group.paths)
            )
        except _UNREADABLE_PIXEL_SIZE_ERRORS:
            return {}
        if not stated_by_file:
            return {}
        image = np.asarray(snapshot.image)
        count = int(image.shape[0]) if image.ndim == 3 else 1
        if PACKAGE_CHANNEL_FILE_POSITIONS_KEY in set_keys:
            named = set_keys
        elif PACKAGE_CHANNEL_FILE_POSITIONS_KEY in unset_keys:
            named = {}
        else:
            named = read_field_record(slot.field_dir) or {}
        if PACKAGE_CHANNEL_FILE_POSITIONS_KEY in named:
            positions = package_channel_file_positions_of_record(named, count)
        else:
            positions = tuple(range(count)) if count == len(group.paths) else None
        return _stated_by_package_channel(stated_by_file, positions)

    def _heal_interrupted_swap(self, slot: CohortFieldSlot) -> None:
        """Restore the newest intact staged or set-aside package into ``package/`` under
        ``field_dir_lock``.
        """

        restore_interrupted_package_swap(slot.field_dir)

    def _heal_unless_refused(self, slot: CohortFieldSlot) -> bool:
        """Attempt swap repair for a read, returning ``True`` if an intact package
        remains stranded after an in-use rename refusal. Swallows only
        ``DurabilityCapabilityError`` with ``refused_while_in_use=True`` so reads
        never fail on locked Windows handles. All other errors propagate.
        """

        try:
            self._heal_interrupted_swap(slot)
        except DurabilityCapabilityError as error:
            if not error.refused_while_in_use:
                raise
            # A waiting package of a discarded edit is never put in place.
            return package_to_be_in_place(slot.field_dir) is not None
        return False

    def _temps_present(self, slot: CohortFieldSlot) -> bool:
        """Return ``True`` if any swap temp directory exists (counting
        ``.package.before-edit`` only when ``package/`` has no written package).
        """

        if not _is_written_package(slot.package_dir) and _is_written_package(
            slot.field_dir / HELD_BEFORE_EDIT_DIRNAME
        ):
            return True
        return any(
            (slot.field_dir / name).exists()
            for name in (
                INCOMING_PACKAGE_DIRNAME,
                OUTGOING_PACKAGE_DIRNAME,
                SUPERSEDED_PACKAGE_DIRNAME,
            )
        )

    def package_digests(self) -> dict[str, str | None]:
        """Return a ``{sample_id: manifest_sha256 | None}`` mapping across all surveyed
        fields (each manifest embeds its array digests).
        """

        return {
            sample_id: package_manifest_sha256(self.slot_for(sample_id).field_dir)
            for sample_id in (
                self.sample_id_for_group(group) for group in self._survey.fov_groups
            )
        }

    def has_package(self, sample_id: str) -> bool:
        """Return ``True`` if ``sample_id`` has a written package in place or waiting
        intact in a swap directory. Skips locking when no swap temp directories exist
        and two manifest checks agree. Otherwise, acquires ``field_dir_lock`` and
        attempts swap repair.
        """

        slot = self.slot_for(sample_id)
        # A swap in any intermediate state has a swap directory in place, so
        # package / swap directories / package stats agreeing describe one
        # settled state with nothing to repair.
        first = _is_written_package(slot.package_dir)
        if not self._temps_present(slot) and _is_written_package(slot.package_dir) == first:
            return first
        with field_dir_lock(slot.field_dir):
            stranded = self._heal_unless_refused(slot)
            return stranded or _is_written_package(slot.package_dir)

    def later_in_working_copy(
        self, sample_id: str, working: WorkingSnapshotMaskRecord
    ) -> LaterInWorkingCopy:
        """Determine from manifest digests and absence declarations whether ``working``
        is newer than ``sample_id``'s folder package. Returns all-false if the
        manifest is unreadable, matches ``working``, or changed masks after
        ``working`` was saved (mask-preserving rewrites do not count as newer). It
        sets ``undecided=True`` when they differ and
        ``working.folder_package_recorded`` is ``False``.
        """

        recorded = self.package_mask_record(sample_id)
        if recorded is None:
            return LaterInWorkingCopy(masks=False, declaration=False)
        cilium_sha256, nucleus_sha256, declared, declared_no_nuclei = recorded
        nucleus_identity = nucleus_mask_identity(
            nucleus_sha256, confirmed_no_nuclei=declared_no_nuclei
        )
        masks_differ = (
            working.cilium_mask_sha256 != cilium_sha256
            or nucleus_mask_identity(
                working.nucleus_mask_sha256,
                confirmed_no_nuclei=working.confirmed_no_nuclei,
            )
            != nucleus_identity
        )
        declaration_differs = (working.confirmed_no_cilia and not declared) or (
            working.confirmed_no_nuclei and not declared_no_nuclei
        )
        if not masks_differ and not declaration_differs:
            return LaterInWorkingCopy(masks=False, declaration=False)
        if not working.folder_package_recorded:
            return LaterInWorkingCopy(masks=False, declaration=False, undecided=True)
        at_save = working.folder_package_masks
        package_unchanged = at_save is not None and (
            at_save.cilium_mask_sha256,
            nucleus_mask_identity(
                at_save.nucleus_mask_sha256,
                confirmed_no_nuclei=at_save.confirmed_no_nuclei,
            ),
            at_save.confirmed_no_cilia,
            at_save.confirmed_no_nuclei,
        ) == (cilium_sha256, nucleus_identity, declared, declared_no_nuclei)
        if not package_unchanged:
            return LaterInWorkingCopy(masks=False, declaration=False)
        return LaterInWorkingCopy(masks=masks_differ, declaration=declaration_differs)

    def folder_package_for_working_copy(
        self, sample_id: str
    ) -> tuple[bool, FolderPackageMasks | None]:
        """Return ``(recorded, masks)`` describing ``sample_id``'s package (or pending
        swap-repair package) for a working-copy save.

        Returns ``(True, None)`` when no package exists and ``(False, None)`` when a
        package exists but its manifest cannot be read.
        """

        slot = self.slot_for(sample_id)
        source = (
            slot.package_dir
            if _is_written_package(slot.package_dir)
            else package_to_be_in_place(slot.field_dir)
        )
        if source is None:
            return True, None
        manifest = read_package_manifest_mapping_or_none(source)
        if manifest is None:
            return False, None
        companions = manifest.get("companion_masks")
        nucleus = companions.get("nucleus") if isinstance(companions, dict) else None
        cilium_sha256 = manifest.get("mask_sha256")
        nucleus_sha256 = nucleus.get("sha256") if isinstance(nucleus, dict) else None
        return True, FolderPackageMasks(
            cilium_mask_sha256=cilium_sha256 if isinstance(cilium_sha256, str) else None,
            nucleus_mask_sha256=nucleus_sha256 if isinstance(nucleus_sha256, str) else None,
            confirmed_no_cilia=manifest.get("confirmed_no_cilia", False) is True,
            confirmed_no_nuclei=manifest.get("confirmed_no_nuclei", False) is True,
        )

    def package_mask_record(
        self, sample_id: str
    ) -> tuple[object, object, bool, bool] | None:
        """Return ``(cilium_sha256, nucleus_sha256, confirmed_no_cilia,
        confirmed_no_nuclei)`` from ``sample.yaml``, or ``None`` if absent or
        unreadable.

        Caches parsed manifest facts against ``(ino, mtime_ns, size)`` and re-reads
        only after a rewrite.
        """

        manifest_path = self.slot_for(sample_id).package_dir / "sample.yaml"
        try:
            stat = manifest_path.stat()
        except OSError:
            return None
        written_at = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        cached = self._package_mask_facts.get(sample_id)
        if cached is None or cached.written_at != written_at:
            try:
                manifest = read_package_manifest(manifest_path)
            except (OSError, ValueError, yaml.YAMLError):
                return None
            if not isinstance(manifest, dict):
                return None
            companions = manifest.get("companion_masks")
            nucleus = companions.get("nucleus") if isinstance(companions, dict) else None
            cached = PackageMaskFacts(
                written_at,
                manifest.get("mask_sha256"),
                nucleus.get("sha256") if isinstance(nucleus, dict) else None,
                manifest.get("confirmed_no_cilia", False) is True,
                manifest.get("confirmed_no_nuclei", False) is True,
                tuple(role for role in (companions or {}) if role.endswith("_predicted")),
                annotation_protected_types_from_sources(
                    tuple(link.get('assignment_source') for link in manifest.get('parent_links', ())),
                    tuple(base.get('status') for base in manifest.get('basal_body_annotations', ())),
                ),
                manifest.get("object_cardinality"),
            )
            self._package_mask_facts[sample_id] = cached
        return cached.cilium_digest, cached.nucleus_digest, cached.confirmed_no_cilia, cached.confirmed_no_nuclei

    def package_object_cardinality(self, sample_id: str) -> str | None:
        """Return the ``object_cardinality`` declared in ``sample_id``'s cached package
        manifest, or ``None`` without a readable manifest.
        """

        if self.package_mask_record(sample_id) is None:
            return None
        return self._package_mask_facts[sample_id].object_cardinality

    def restore_payload(self, sample_id: str):
        """Repair any interrupted swap under ``field_dir_lock`` and load ``sample_id``'s
        package payload (with ``lift_projection_object_masks=False``), or return
        ``None`` if no package exists.
        """

        slot = self.slot_for(sample_id)
        with field_dir_lock(slot.field_dir):
            self._heal_interrupted_swap(slot)
            if not _is_written_package(slot.package_dir):
                return None
            return load_sample_payload(
                slot.package_dir,
                lift_projection_object_masks=False,
            )

    def restored_prediction_settings(self, sample_id: str, payload) -> dict:
        """Return a copy of ``prediction_settings_by_type`` with ``result_mask_sha256``
        remapped from stored to loaded array digests where package loading normalized
        the masks.

        Records any stored-vs-loaded digest diffs on the store so saving an unedited
        field is neither flagged as hand-edited nor counted as a new
        ``nucleus_revision``.
        """

        from ciliascope.hashing import hash_sample_array

        record = self.field_record(sample_id) or {}
        settings = {
            target: dict(value) if isinstance(value, Mapping) else value
            for target, value in (record.get("prediction_settings_by_type") or {}).items()
        }
        self._read_changes.pop(sample_id, None)
        stored = self.package_mask_record(sample_id)
        if stored is None:
            return settings
        changes = {}
        for target, stored_digest, mask in (
            ("cilium", stored[0], payload.mask),
            ("nucleus", stored[1], payload.companion_masks.get("nucleus")),
        ):
            if mask is None:
                continue
            read_digest = hash_sample_array(mask)
            if read_digest == stored_digest:
                continue
            changes[target] = (stored_digest, read_digest)
            entry = settings.get(target)
            if isinstance(entry, dict) and entry.get("result_mask_sha256") == stored_digest:
                entry["result_mask_sha256"] = read_digest
        if changes:
            self._read_changes[sample_id] = changes
        return settings

    def _field_status_facts(
        self, slot: CohortFieldSlot
    ) -> tuple[bool, dict, tuple[float | None, str | None]]:
        """Read ``(has_package, field_record, (pixel_size_um, pixel_size_source))``
        consistently for one field. Uses a lock-free cached read when settled (no
        swap temps, no ``INCOMING_RECORD_NAME``, two matching package stats).
        Otherwise, locks the field to attempt swap repair, returning the waiting
        record and ``(None, None)`` calibration if a package remains stranded on an
        in-use refusal.
        """

        first = _is_written_package(slot.package_dir)
        if (
            not self._temps_present(slot)
            and not (slot.field_dir / INCOMING_RECORD_NAME).exists()
            and _is_written_package(slot.package_dir) == first
        ):
            # Settled: nothing to repair, and the record belongs to the
            # package in place. The record is parsed again only once it has
            # been rewritten, by this process or any other.
            record = self._listed_record(slot)
            if not first:
                return False, record, (None, None)
            return True, record, self._package_calibration(slot.sample_id, record)
        with field_dir_lock(slot.field_dir):
            stranded = self._heal_unless_refused(slot)
            in_place = _is_written_package(slot.package_dir)
            record = self.field_record(slot.sample_id) or {}
            if stranded and not in_place:
                record = record_once_waiting_package_is_in_place(slot.field_dir, record)
            calibration = (
                self._package_calibration(slot.sample_id, record)
                if in_place
                else (None, None)
            )
            return in_place or stranded, record, calibration

    def _listed_record(self, slot: CohortFieldSlot) -> dict:
        """Read ``field_run.yaml`` cached by ``(mtime_ns, size)`` so external rewrites
        refresh on the next listing, returning ``{}`` when absent.
        """

        try:
            stat = slot.field_run_path.stat()
        except OSError:
            self._listed_records.pop(slot.sample_id, None)
            return {}
        written = (stat.st_mtime_ns, stat.st_size)
        cached = self._listed_records.get(slot.sample_id)
        if cached is None or cached[0] != written:
            cached = (written, self.field_record(slot.sample_id) or {})
            self._listed_records[slot.sample_id] = cached
        return dict(cached[1])

    def statuses(self) -> tuple[CohortFieldStatus, ...]:
        """Return one ``CohortFieldStatus`` per surveyed field in survey order without
        opening package arrays.

        Repairs active swaps per field, reports unconverted CiliaML measure runs as
        ``"predicted"``, and reuses a held snapshot on the calling thread while
        inside ``statuses_read_once``.
        """

        with self._held_statuses_lock:
            holding = self._holding_thread == threading.get_ident()
            if holding and self._held_statuses is not None:
                return self._held_statuses
        rows = self._read_statuses()
        if holding:
            with self._held_statuses_lock:
                if self._holding_thread == threading.get_ident():
                    self._held_statuses = rows
        return rows

    @contextmanager
    def statuses_read_once(self) -> Iterator[None]:
        """Cache ``statuses()`` on the calling thread across nested blocks until exit or
        a write through this store. Other threads always read fresh from disk.
        External process writes are not observed until exit, so do not run an event
        loop inside this context.
        """

        thread = threading.get_ident()
        with self._held_statuses_lock:
            if self._holding_thread not in (None, thread):
                # Another thread holds a reading; this block reads afresh.
                outermost = None
            else:
                outermost = self._hold_depth == 0
                self._holding_thread = thread
                self._hold_depth += 1
        try:
            yield
        finally:
            if outermost is not None:
                with self._held_statuses_lock:
                    self._hold_depth -= 1
                    if self._hold_depth == 0:
                        self._holding_thread = None
                        self._held_statuses = None

    def set_prediction_context(
        self, requested_settings_by_id: Mapping[str, Mapping], *,
        cilium_depends_on_nuclei: bool = False, coupled: bool = False,
        package_settings_by_id: Mapping[str, Mapping] | None = None,
    ) -> None:
        """Set the requested per-type and package-level prediction settings (and
        dependency/coupling flags) used to judge field completeness. Fields omitted
        from ``package_settings_by_id`` count as current. Any held
        ``statuses_read_once`` snapshot is updated in place, including
        ``prediction_complete``.
        """
        self._prediction_context = dict(requested_settings_by_id)
        self._prediction_package_context = dict(package_settings_by_id or {})
        if self._held_statuses is not None:
            self._held_statuses = tuple(replace(
                row, requested_prediction_settings=self._prediction_context.get(row.sample_id, {}),
                cilium_depends_on_nuclei=bool(cilium_depends_on_nuclei), coupled=bool(coupled),
                package_settings_current=self._package_settings_current(row.sample_id, row.package_prediction_settings),
            ) for row in self._held_statuses)
            from ciliascope.batch.object_scope import prediction_targets_for_status
            self._held_statuses = tuple(replace(row,
                prediction_complete=not prediction_targets_for_status(row)
            ) for row in self._held_statuses)
        self._prediction_depends = bool(cilium_depends_on_nuclei)
        self._prediction_coupled = bool(coupled)

    def _package_settings_current(self, sample_id: str, saved: Mapping | None) -> bool:
        from ciliascope.batch.object_scope import package_settings_match

        requested = self._prediction_package_context.get(sample_id)
        return requested is None or package_settings_match({'predict_settings': saved}, requested)

    def prediction_input_channels(self, sample_id: str) -> tuple[dict[str, object], ...]:
        """Return ``{"path", "plane_index", "marker_id"}`` mappings for ``sample_id``'s
        channels in package order, resolving ``path`` to the source file.

        Returns ``()`` if the sample is unknown, its package declaration is
        unreadable, or channel file positions cannot be mapped within the image's
        sources.
        """
        slot = self.slot_for(sample_id)
        group = self._group_of_sample(sample_id)
        declared = read_package_channel_declaration(slot.package_dir)
        if group is None or declared is None:
            return ()
        positions = self._file_positions_of_package(
            slot, read_field_record(slot.field_dir), declared, group,
        )
        if positions is None:
            return ()
        sources = image_channel_sources_of_files(self._survey.convention, group.paths)
        if any(position >= len(sources) for position in positions):
            return ()
        markers = {channel.index: channel.marker_id for channel in declared.channels}
        return tuple(
            {
                "path": str(sources[position].path.resolve()),
                "plane_index": sources[position].plane_index,
                "marker_id": markers.get(index),
            }
            for index, position in enumerate(positions)
        )

    def _read_statuses(self) -> tuple[CohortFieldStatus, ...]:
        from ciliascope.batch.object_scope import prediction_targets_for_status

        rows: list[CohortFieldStatus] = []
        for group in self._survey.fov_groups:
            sample_id = self.sample_id_for_group(group)
            slot = self.slot_for(sample_id)
            has_package, record, calibration = self._field_status_facts(slot)
            raw_roles = record.get("prediction_roles")
            if raw_roles is None and isinstance(record.get("predict_settings"), dict):
                raw_roles = (NUCLEUS_PREDICTED_ROLE, CILIUM_PREDICTED_ROLE)
            roles = (
                tuple(role for role in raw_roles if isinstance(role, str))
                if isinstance(raw_roles, (list, tuple))
                else ()
            )
            raw_phase = record.get("status")
            phase = raw_phase if isinstance(raw_phase, str) else None
            measured = phase == "measured"
            if measured and is_ciliaml_measurement_run(slot.measure_dir):
                # A measurement run in the older format is read by neither
                # comparison nor the measured-run list; the image counts as
                # having masks and not yet measured.
                phase = "predicted"
            pixel_size, pixel_source = calibration
            mask_record = self.package_mask_record(sample_id) if has_package else None
            if mask_record is not None:
                roles = self._package_mask_facts[sample_id].prediction_roles
            nucleus_count = _int_or_none(record.get("nucleus_count")) if has_package else None
            cilium_count = _int_or_none(record.get("cilium_count")) if has_package else None
            saved_type_settings = record.get("prediction_settings_by_type") or {}
            hand_types = recorded_hand_edited_types(record)
            if mask_record is not None:
                hand_types.update(self._package_mask_facts[sample_id].hand_annotation_types)
            rows.append(
                CohortFieldStatus(
                    sample_id=sample_id,
                    prefix=group.prefix,
                    source_folder=str(field_source_folder(group)),
                    phase=phase,
                    edited=record.get("edited") is True,
                    has_package=has_package,
                    nucleus_count=nucleus_count,
                    cilium_count=cilium_count,
                    pixel_size_um=pixel_size,
                    pixel_size_source=pixel_source,
                    origin=(
                        record.get("origin")
                        if has_package and record.get("origin") in ("found", "drawn")
                        else (
                            "found"
                            if has_package
                            and record.get("status") == "predicted"
                            and "origin" not in record
                            else None
                        )
                    ),
                    prediction_roles=roles if has_package else (),
                    prediction_settings_by_type=saved_type_settings,
                    package_prediction_settings=(record.get('predict_settings')
                        if isinstance(record.get('predict_settings'), Mapping) else None),
                    package_settings_current=self._package_settings_current(sample_id, record.get('predict_settings')),
                    nucleus_revision=int(record.get('nucleus_revision', 0)),
                    requested_prediction_settings=self._prediction_context.get(sample_id, {}),
                    hand_edited_types=tuple(sorted(hand_types)),
                    cilium_depends_on_nuclei=self._prediction_depends,
                    coupled=self._prediction_coupled,
                    confirmed_no_cilia=bool(mask_record and mask_record[2]),
                    confirmed_no_nuclei=bool(mask_record and mask_record[3]),
                    masks_to_find_again=has_package and field_record_masks_to_find_again(record),
                )
            )
            rows[-1] = replace(
                rows[-1], prediction_complete=not prediction_targets_for_status(rows[-1])
            )
        return tuple(rows)

    def folder_pixel_size(self) -> float | None:
        """Return the entered folder pixel size in µm/px, or ``None`` if unset."""

        entered = self.folder_pixel_size_entered()
        return None if entered is None else float(entered.pixel_size_um)

    def folder_pixel_size_entered(self) -> FolderPixelSize | None:
        """Return the entered ``FolderPixelSize`` (value in µm/px and original text), or
        ``None`` if unset.
        """

        return read_folder_pixel_size(self.output_dir)

    def folder_chosen_sources(self) -> FolderChosenSources | None:
        """Return the folder-level ``FolderChosenSources`` priority order for
        calibration conflicts, or ``None`` if unset.
        """

        return read_folder_chosen_sources(self.output_dir)

    @_changes_the_folder
    def record_folder_chosen_sources(self, chosen: FolderChosenSources | None) -> None:
        """Save or clear (``None``) the folder's preferred calibration source order for
        conflicting metadata, preserving any entered folder pixel size.

        Applies on open or plan to unpackaged images without an individual or folder
        override, without rewriting existing packages. Raises ``ValueError`` for an
        unrecognised source and ``OSError`` if the file cannot be written.
        """

        write_folder_chosen_sources(self.output_dir, chosen)

    def _conventions(
        self, channel_conventions: Sequence[ChannelConvention] | None
    ) -> Sequence[ChannelConvention]:
        """The conventions an image's files are resolved under: the folder's, unless named."""

        return (
            tuple(channel_conventions)
            if channel_conventions is not None
            else (self._survey.convention,)
        )

    def _has_own_pixel_size(self, slot: CohortFieldSlot) -> bool:
        """Whether a value was entered for the image alone, in its package or its settings."""

        if (slot.package_dir / "sample.yaml").is_file():
            return isinstance(package_pixel_size_decision(slot.package_dir), KeptPixelSize)
        settings = read_field_settings(slot.field_dir)
        return settings is not None and isinstance(
            settings.pixel_size_decision(), KeptPixelSize
        )

    def _image_pixel_size_readings(
        self,
        conventions: Sequence[ChannelConvention],
        file_reads: PixelSizeFileReads | None,
    ) -> tuple[_ImagePixelSizeReading, ...]:
        """Read per-image pixel-size statements and records across the folder, caching
        against ``(id(file_reads), conventions, per-file stamps)`` when
        ``file_reads`` is supplied and reading fresh otherwise.
        """

        slots = [
            (group, self.slot_for(self.sample_id_for_group(group)))
            for group in self._survey.fov_groups
            if group.paths
        ]
        stamp = tuple(
            (
                _file_stamp(slot.package_dir / "sample.yaml"),
                _file_stamp(field_settings_path(slot.field_dir)),
                _file_stamp(slot.field_run_path),
            )
            for _group, slot in slots
        )
        key = (id(file_reads), tuple(convention.name for convention in conventions), stamp)
        cached = self._pixel_size_readings
        if file_reads is not None and cached is not None and cached[0] == key:
            return cached[1]
        readings: list[_ImagePixelSizeReading] = []
        for group, slot in slots:
            paths = tuple(Path(path) for path in group.paths)
            try:
                statement = files_pixel_size_statement(
                    paths, channel_conventions=conventions, file_reads=file_reads
                )
            except _UNREADABLE_PIXEL_SIZE_ERRORS:
                statement = None
            recorded = self._package_pixel_size(slot)
            record = read_field_record(slot.field_dir) if recorded is not None else None
            settings = (
                None if (slot.package_dir / "sample.yaml").is_file()
                else read_field_settings(slot.field_dir)
            )
            decision = None if settings is None else settings.pixel_size_decision()
            readings.append(
                _ImagePixelSizeReading(
                    first=paths[0],
                    paths=paths,
                    sample_id=slot.sample_id,
                    statement=statement,
                    own=self._has_own_pixel_size(slot),
                    recorded=recorded,
                    measured=record is not None and record.get("status") == "measured",
                    decision=decision if isinstance(decision, ChosenPixelSize) else None,
                )
            )
        result = tuple(readings)
        if file_reads is not None:
            self._pixel_size_readings = (key, result)
        return result

    def folder_pixel_size_reach(
        self,
        folder: FolderPixelSize | None,
        *,
        channel_conventions: Sequence[ChannelConvention] | None = None,
        file_reads: PixelSizeFileReads | None = None,
        own_value_images: Collection[Path] = (),
    ) -> FolderPixelSizeReach:
        """Compute a dry-run ``FolderPixelSizeReach`` showing which images would adopt
        or change calibration under ``folder`` (or any value when ``None``) without
        writing to disk.

        Excludes images with their own recorded calibration or listed in
        ``own_value_images`` (except in ``files_state``), omits unreadable images
        from all fields, and caches file readings when ``file_reads`` is provided.
        """

        conventions = self._conventions(channel_conventions)
        entered = self.folder_pixel_size_entered()
        chosen = self.folder_chosen_sources()
        own_keys = {pixel_size_decision_key(path) for path in own_value_images}
        images: list[Path] = []
        taken: dict[str, FolderPixelSizeTaken] = {}
        changing: list[Path] = []
        measured: list[Path] = []
        stated: dict[str, float] = {}
        files_state: dict[str, _StatedCount] = {}
        chosen_sources_settle: list[Path] = []
        images_read = 0
        for reading in self._image_pixel_size_readings(conventions, file_reads):
            statement = reading.statement
            if statement is None:
                continue
            images_read += 1
            result = statement.result
            resolved = None if result is None else result.resolved
            if resolved is not None:
                count = files_state.setdefault(
                    pixel_size_value_text(float(resolved.pixel_size_um)),
                    _StatedCount(float(resolved.pixel_size_um), str(resolved.source)),
                )
                count.images += 1
            if reading.own or pixel_size_decision_key(reading.first) in own_keys:
                continue
            settled_now = reading.settled(entered, chosen)
            if reading.recorded is None and settled_now.settled_by == "chosen_for_folder":
                chosen_sources_settle.append(reading.first)
            if folder is None:
                if resolved is not None:
                    continue
            else:
                settled_under = reading.settled(folder, chosen)
                folder_taken = settled_under.folder_taken
                if folder_taken is not None:
                    taken[pixel_size_decision_key(reading.first)] = folder_taken
                current = (
                    reading.recorded
                    if reading.recorded is not None
                    else _pixel_size_under_folder(settled_now, None)
                )
                if not _same_pixel_size(
                    current, _pixel_size_under_folder(settled_under, reading.recorded)
                ):
                    changing.append(reading.first)
                    if reading.measured:
                        measured.append(reading.first)
                if folder_taken is None:
                    continue
            images.append(reading.first)
            if resolved is not None:
                value = float(resolved.pixel_size_um)
                stated.setdefault(pixel_size_value_text(value), value)
            for value in statement.contradicting.values():
                stated.setdefault(pixel_size_value_text(value), float(value))
        return FolderPixelSizeReach(
            pixel_size_um=None if folder is None else float(folder.pixel_size_um),
            images=tuple(images),
            taken=taken,
            changing=tuple(changing),
            measured=tuple(measured),
            stated_um_per_px=tuple(sorted(stated.values())),
            files_state=tuple(
                StatedPixelSize(
                    pixel_size_um=count.pixel_size_um, source=count.source, images=count.images
                )
                for count in files_state.values()
            ),
            images_read=images_read,
            chosen_sources_settle=tuple(chosen_sources_settle),
        )

    @staticmethod
    def _package_pixel_size(slot: CohortFieldSlot) -> PackagePixelSize | None:
        """The pixel size, source and statement an image's package records; ``None`` without one."""

        manifest = read_package_manifest_mapping_or_none(slot.package_dir)
        if manifest is None:
            return None
        size = manifest.get("pixel_size_um")
        source = manifest.get("pixel_size_um_source")
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            return None
        if not isinstance(source, str):
            return None
        stated = manifest.get("pixel_size_um_cross_checked_stated_um_per_px")
        drift = manifest.get("pixel_size_um_cross_check_drift_warning_absolute_um_per_px")
        by_channel = manifest.get("pixel_size_um_stated_by_channel")
        return PackagePixelSize(
            pixel_size_um=float(size),
            source=source,
            cross_checked_sources=tuple(
                str(name) for name in manifest.get("pixel_size_um_cross_checked_sources") or ()
            ),
            drift_um_per_px=float(drift) if isinstance(drift, (int, float)) else None,
            stated_um_per_px=(
                {str(name): float(value) for name, value in stated.items()}
                if isinstance(stated, Mapping)
                else {}
            ),
            stated_by_channel=(
                {
                    int(channel): {
                        str(name): float(value) for name, value in channel_stated.items()
                    }
                    for channel, channel_stated in by_channel.items()
                    if isinstance(channel_stated, Mapping)
                }
                if isinstance(by_channel, Mapping)
                else {}
            ),
        )

    @_changes_the_folder
    def record_folder_pixel_size(
        self,
        folder: FolderPixelSize | None,
        *,
        channel_conventions: Sequence[ChannelConvention] | None = None,
        file_reads: PixelSizeFileReads | None = None,
        hold_before_write: Collection[str] = (),
        own_value_images: Collection[Path] = (),
    ) -> FolderPixelSizeGiven:
        """Save or clear the folder calibration (µm/px), then update eligible package
        metadata under each field lock. Leave arrays untouched and mark measurements
        stale. Skip individual overrides and unreadable metadata. On clearing, keep
        packages without a unique file value. Report per-package failures and
        continue.
        """

        write_folder_pixel_size(
            self.output_dir,
            None if folder is None else float(folder.pixel_size_um),
            text=None if folder is None else folder.text,
        )
        conventions = self._conventions(channel_conventions)
        chosen = self.folder_chosen_sources()
        own_keys = {pixel_size_decision_key(path) for path in own_value_images}
        rewritten: list[str] = []
        failed: list[tuple[str, str]] = []
        kept: list[Path] = []
        for group in self._survey.fov_groups:
            if not group.paths:
                continue
            sample_id = self.sample_id_for_group(group)
            slot = self.slot_for(sample_id)
            if not _is_written_package(slot.package_dir):
                continue
            paths = tuple(Path(path) for path in group.paths)
            if pixel_size_decision_key(paths[0]) in own_keys:
                continue
            try:
                statement = files_pixel_size_statement(
                    paths, channel_conventions=conventions, file_reads=file_reads
                )
            except _UNREADABLE_PIXEL_SIZE_ERRORS:
                continue
            try:
                with field_dir_lock(slot.field_dir):
                    self._heal_interrupted_swap(slot)
                    if not _is_written_package(slot.package_dir):
                        continue
                    if isinstance(package_pixel_size_decision(slot.package_dir), KeptPixelSize):
                        continue
                    recorded = self._package_pixel_size(slot)
                    target = _pixel_size_under_folder(
                        image_pixel_size(
                            paths,
                            folder_pixel_size=folder,
                            folder_chosen_sources=chosen,
                            statement=self._statement_by_package_channel(
                                slot, group, statement
                            ),
                        ),
                        recorded,
                    )
                    if target is None:
                        continue
                    if folder is None and target.source == FOLDER_PIXEL_SIZE_SOURCE:
                        # Nothing the files state to give back: the masks
                        # were made at the folder's value and keep it.
                        kept.append(paths[0])
                    elif self._give_package_pixel_size(
                        slot, target, hold_before_write=sample_id in hold_before_write
                    ):
                        rewritten.append(sample_id)
            except (OSError, ValueError, CiliaScopeError) as err:
                failed.append((sample_id, str(err)))
        return FolderPixelSizeGiven(
            rewritten=tuple(rewritten), failed=tuple(failed), kept=tuple(kept)
        )

    def _statement_by_package_channel(
        self,
        slot: CohortFieldSlot,
        group: FovGroup,
        statement: FilesPixelSizeStatement,
    ) -> FilesPixelSizeStatement:
        """Return ``statement`` with ``stated_by_channel`` re-keyed from file positions
        to ``slot``'s package channel indices.
        """

        if not statement.stated_by_channel:
            return statement
        declared = read_package_channel_declaration(slot.package_dir)
        positions = (
            None
            if declared is None
            else self._file_positions_of_package(
                slot, read_field_record(slot.field_dir), declared, group
            )
        )
        return replace(
            statement,
            stated_by_channel=_stated_by_package_channel(statement.stated_by_channel, positions),
        )

    def _give_package_pixel_size(
        self,
        slot: CohortFieldSlot,
        target: PackagePixelSize,
        *,
        hold_before_write: bool,
    ) -> bool:
        """Rewrite a package's calibration and ``field_run.yaml`` to ``target`` under
        ``field_dir_lock``, returning ``False`` if unchanged.

        Copies ``package/`` to ``.package.before-edit`` first when
        ``hold_before_write=True`` and advances ``generation`` on ``field_run.yaml``.
        """

        package = load_sample_package(slot.package_dir)
        if target.recorded_by(package):
            return False
        if hold_before_write:
            _keep_copy_before_edit(slot)
        rewrite_package_pixel_size(package, slot.package_dir, target)
        record = read_field_record(slot.field_dir)
        if record is not None:
            # The record says of the pixel size what the package now says,
            # what its files state included.
            updated = with_package_pixel_size_record(
                field_record_at_pixel_size(record, target.pixel_size_um, target.source),
                slot.package_dir,
            )
            updated["generation"] = _next_generation(record)
            write_yaml(slot.field_run_path, updated)
        return True

    def channel_layout_of_image(
        self, first_file: str | Path, *, file_reads: PixelSizeFileReads | None = None
    ) -> ChannelLayout | None:
        """Return the ``ChannelLayout`` for the surveyed image starting with
        ``first_file``, or ``None`` if unrecognised or labels are unavailable.
        """

        group = self._group_of_image(first_file)
        if group is None:
            return None
        return channel_layout(group.paths, self._survey.convention, file_reads=file_reads)

    def folder_channel_stains_of_image(
        self, first_file: str | Path, *, file_reads: PixelSizeFileReads | None = None
    ) -> FolderChannelStains | None:
        """Return the folder ``FolderChannelStains`` for an unpackaged image starting
        with ``first_file``, or ``None`` if unrecognised, already packaged, or
        unassigned.
        """

        group = self._group_of_image(first_file)
        if group is None:
            return None
        if _is_written_package(self.slot_for(self.sample_id_for_group(group)).package_dir):
            return None
        return self.folder_channel_stains_of_layout(first_file, file_reads=file_reads)

    def folder_channel_stains_of_layout(
        self, first_file: str | Path, *, file_reads: PixelSizeFileReads | None = None
    ) -> FolderChannelStains | None:
        """Return the folder ``FolderChannelStains`` for the channel layout of
        ``first_file`` regardless of whether the image is packaged, or ``None`` if
        unrecognised or unassigned.
        """

        group = self._group_of_image(first_file)
        if group is None:
            return None
        return folder_channel_stains_for(
            read_folder_channel_stains(self.output_dir),
            channel_layout(group.paths, self._survey.convention, file_reads=file_reads),
        )

    def stains_taken_by_images_like(
        self,
        channel_paths: Sequence[str | Path],
        *,
        plane_bindings: Mapping[int, str] | None = None,
        file_reads: PixelSizeFileReads | None = None,
    ) -> tuple[dict[int, str], tuple[int, ...]] | None:
        """Return ``(stains_by_position, not_measured_positions)`` inherited from the
        folder assignment and files for ``channel_paths`` without per-image
        overrides.

        Returns ``None`` if ``channel_paths`` is outside the surveyed folder or lacks
        a resolvable channel layout.
        """

        paths = tuple(Path(path) for path in channel_paths)
        if not paths or self._group_of_image(sorted(paths)[0]) is None:
            return None
        convention = self._survey.convention
        if channel_layout(paths, convention, file_reads=file_reads) is None:
            return None
        return stains_taken_without_own_record(
            paths,
            convention,
            read_folder_channel_stains(self.output_dir),
            plane_bindings=plane_bindings,
            file_reads=file_reads,
        )

    def _groups_of_layout(
        self, layout: ChannelLayout, *, file_reads: PixelSizeFileReads | None = None
    ) -> Iterator[tuple[str, FovGroup]]:
        for group in self._survey.fov_groups:
            if channel_layout(group.paths, self._survey.convention, file_reads=file_reads) == layout:
                yield self.sample_id_for_group(group), group

    def images_of_channel_layout(
        self, layout: ChannelLayout, *, file_reads: PixelSizeFileReads | None = None
    ) -> ImagesOfChannelLayout:
        """Partition surveyed images matching ``layout`` into ``taking``,
        ``with_own_stains`` and ``with_package`` by reading only
        ``field_settings.yaml`` or ``field_run.yaml`` (never packages).
        """

        taking: list[str] = []
        own: list[str] = []
        packaged: list[str] = []
        for sample_id, _group in self._groups_of_layout(layout, file_reads=file_reads):
            slot = self.slot_for(sample_id)
            taking.append(sample_id)
            if _is_written_package(slot.package_dir):
                packaged.append(sample_id)
                if not _named_for_the_image_of(slot).is_empty():
                    own.append(sample_id)
                continue
            settings = read_field_settings(slot.field_dir)
            if settings is not None and _names_channels(settings):
                own.append(sample_id)
        return ImagesOfChannelLayout(
            taking=tuple(taking), with_own_stains=tuple(own), with_package=tuple(packaged)
        )

    def package_holds_every_channel(self, sample_id: str, channel_count: int) -> bool:
        """Return ``True`` if ``sample_id`` has a written package containing all
        ``channel_count`` source channels at their original file positions.
        """

        slot = self.slot_for(sample_id)
        return _is_written_package(slot.package_dir) and self._holds_every_channel(
            slot, channel_count
        )

    def _holds_every_channel(self, slot: CohortFieldSlot, channel_count: int) -> bool:
        """Return ``True`` if ``slot``'s package declares ``0..channel_count-1`` in
        original file order. Checks ``PACKAGE_CHANNEL_FILE_POSITIONS_KEY`` when
        present. Otherwise, treats packages without ``predict_settings`` as
        full-channel and requires folder-run ``predict_settings`` to name all
        ``channel_count`` channels.
        """

        declared = read_package_channel_declaration(slot.package_dir)
        if declared is None:
            return False
        indices = sorted(assignment.index for assignment in declared.channels)
        if indices != list(range(channel_count)):
            return False
        record = read_field_record(slot.field_dir) or {}
        if PACKAGE_CHANNEL_FILE_POSITIONS_KEY in record:
            positions = package_channel_file_positions_of_record(record, channel_count)
            return positions == tuple(range(channel_count))
        if not isinstance(record.get("predict_settings"), Mapping):
            return True
        return channel_planes_of_record(record, channel_count) is not None

    def _file_positions_of_package(
        self,
        slot: CohortFieldSlot,
        record: Mapping[str, object] | None,
        declared: PackageChannelDeclaration,
        group: FovGroup | None,
    ) -> tuple[int, ...] | None:
        """Map package channels to file positions. Prefer explicit positions, then
        complete file order, then unique filename and plane matches. Return None for
        ambiguous or incomplete mappings.
        """

        indices = sorted(assignment.index for assignment in declared.channels)
        count = len(indices)
        if indices != list(range(count)):
            return None
        if record and PACKAGE_CHANNEL_FILE_POSITIONS_KEY in record:
            return package_channel_file_positions_of_record(record, count)
        if group is None:
            return None
        try:
            sources = image_channel_sources_of_files(self._survey.convention, group.paths)
        except (OSError, ValueError):
            return None
        if not isinstance((record or {}).get("predict_settings"), Mapping):
            return tuple(range(count)) if count == len(sources) else None
        if channel_planes_of_record(record, count) is not None:
            # The record names every channel of the image a folder run read.
            return tuple(range(count))
        planes = package_channel_planes_of_record(record, count)
        if planes is None:
            return None
        channels = [
            (os.path.normcase(Path(source.path).name), source.plane_index) for source in sources
        ]
        positions: list[int] = []
        for image, plane in planes:
            key = (os.path.normcase(Path(image).name), plane)
            if key not in channels:
                return None
            positions.append(channels.index(key))
        if len(set(positions)) != len(positions):
            return None
        return tuple(positions)

    @_changes_the_folder
    def record_folder_channel_stains(
        self,
        stains: FolderChannelStains,
        *,
        plane_bindings: Mapping[int, str] | None = None,
        hold_before_write: Collection[str] = (),
        file_reads: PixelSizeFileReads | None = None,
    ) -> FolderChannelStainsGiven:
        """Apply stains to matching layouts, replacing unpackaged overrides but keeping
        calibration. Relabel packages without changing arrays and invalidate
        measurements. Flag unmappable predictions for rerun. Preserve hand-edited
        partial packages and required centrosome stains. Report failures per image.
        """

        layout = stains.layout
        reached = self.images_of_channel_layout(layout, file_reads=file_reads)
        write_folder_channel_stains(self.output_dir, stains)
        replaced: list[str] = []
        for sample_id in reached.with_own_stains:
            slot = self.slot_for(sample_id)
            with field_dir_lock(slot.field_dir):
                if _is_written_package(slot.package_dir):
                    continue
                settings = read_field_settings(slot.field_dir)
                if settings is None or not _names_channels(settings):
                    continue
                write_field_settings(
                    slot.field_dir,
                    sample_id,
                    replace(
                        settings,
                        channel_marker_ids={},
                        channel_marker_sources={},
                        channels_not_measured=(),
                        cilium_model_channel=None,
                    ),
                )
                replaced.append(sample_id)

        records = read_folder_channel_stains(self.output_dir)
        folder_entries = read_folder_channel_stains_marker_entries(self.output_dir)
        convention = self._survey.convention
        outcomes: dict[str, list[str]] = {
            "relabelled": [],
            "predicted_again": [],
            "kept_edited": [],
            "kept_for_basal_bodies": [],
        }
        failed: list[tuple[str, str]] = []
        groups = dict(self._groups_of_layout(layout, file_reads=file_reads))
        for sample_id in reached.with_package:
            group = groups[sample_id]
            slot = self.slot_for(sample_id)
            try:
                with field_dir_lock(slot.field_dir):
                    self._heal_interrupted_swap(slot)
                    if not _is_written_package(slot.package_dir):
                        continue
                    declared = read_package_channel_declaration(slot.package_dir)
                    if declared is None:
                        failed.append((sample_id, "its saved masks could not be read"))
                        continue
                    record = read_field_record(slot.field_dir)
                    edited = field_record_is_edited(record)
                    if self._holds_every_channel(slot, len(layout.channel_texts)):
                        positions: tuple[int, ...] | None = tuple(
                            range(len(layout.channel_texts))
                        )
                    elif edited:
                        # Masks edited by hand in a package that lacks
                        # channels of the image are kept as they were.
                        positions = None
                    else:
                        positions = self._file_positions_of_package(slot, record, declared, group)
                    if positions is None:
                        if not edited and record is not None:
                            # The next run finds the masks again with the
                            # folder's stains, not the per-image overrides;
                            # until then the record marks them to be found again.
                            self._write_named_for_the_image(
                                slot,
                                record,
                                NamedForTheImage(),
                                folder_stains_not_in_package=True,
                            )
                        outcomes["kept_edited" if edited else "predicted_again"].append(sample_id)
                        continue
                    markers, not_measured = stains_taken_without_own_record(
                        group.paths, convention, records, plane_bindings=plane_bindings,
                        file_reads=file_reads,
                    )
                    named = stains.cilium_model_channel_position(group.paths, convention, file_reads=file_reads)
                    outcome = self._give_package_channel_stains(
                        slot,
                        sample_id,
                        {
                            index: markers[position]
                            for index, position in enumerate(positions)
                            if position in markers
                        },
                        positions.index(named) if named in positions else None,
                        cilium_model_channel_outside_package=(
                            named is not None and named not in positions
                        ),
                        carried=folder_entries,
                        carried_scope=folder_channel_stains_scope(self.output_dir),
                        stain_source=FOLDER_CHANNEL_STAIN_SOURCE,
                        field_prefix=group.prefix,
                        deferred=frozenset(
                            index for index, position in enumerate(positions)
                            if position in not_measured
                        ),
                        named_for_the_image=NamedForTheImage(),
                        hold_before_write=sample_id in hold_before_write,
                        keep_channel_read_when_unsettled=named is None,
                    )
            except (OSError, ValueError, CiliaScopeError) as err:
                failed.append((sample_id, str(err)))
                continue
            if outcome in ("relabelled", "kept_for_basal_bodies"):
                outcomes[outcome].append(sample_id)
        return FolderChannelStainsGiven(
            replaced=tuple(replaced),
            relabelled=tuple(outcomes["relabelled"]),
            predicted_again=tuple(outcomes["predicted_again"]),
            kept_edited=tuple(outcomes["kept_edited"]),
            kept_for_basal_bodies=tuple(outcomes["kept_for_basal_bodies"]),
            failed=tuple(failed),
        )

    @_changes_the_folder
    def relabel_field(
        self,
        sample_id: str,
        channels: SampleChannels,
        *,
        cilium_model_channel: int | None,
        marker_entries: Sequence[MarkerLibraryEntry] = (),
        hold_replaced_package: bool = False,
        basal_body_suggestion_disabled: bool | None = None,
    ) -> RelabelOutcome | None:
        """Relabel one package under the field lock and record overrides by file
        position. Preserve arrays and edit status. Return None without writing for
        missing, edited or unmappable packages, invalid channel choices or loss of a
        required centrosome stain.
        """

        slot = self.slot_for(sample_id)
        indices = sorted(assignment.index for assignment in channels)
        if indices != list(range(len(indices))):
            return None
        group = self._group_of_sample(sample_id)
        markers = {
            assignment.index: assignment.marker_id
            for assignment in channels
            if names_a_stain(assignment.marker_id)
        }
        with field_dir_lock(slot.field_dir):
            self._heal_interrupted_swap(slot)
            if not _is_written_package(slot.package_dir):
                return None
            record = read_field_record(slot.field_dir)
            if field_record_is_edited(record):
                return None
            declared = read_package_channel_declaration(slot.package_dir)
            if declared is None:
                return None
            if indices != sorted(assignment.index for assignment in declared.channels):
                return None
            if cilium_model_channel is not None and not 0 <= cilium_model_channel < len(indices):
                return None
            positions = self._file_positions_of_package(slot, record, declared, group)
            if positions is None:
                return None
            named = _named_for_the_image_after(
                _named_for_the_image_of(slot),
                declared,
                channels,
                cilium_model_channel,
                positions,
                library=self._library_of_package(
                    slot,
                    sample_id,
                    tuple(marker_entries),
                    carried_scope=f"the stains named for {sample_id}",
                ),
                folder_cilium_model_channel=self._folder_cilium_model_channel_of(group),
            )
            outcome = self._give_package_channel_stains(
                slot,
                sample_id,
                markers,
                cilium_model_channel,
                carried=tuple(marker_entries),
                carried_scope=f"the stains named for {sample_id}",
                stain_source="user_confirmed",
                field_prefix=sample_id if group is None else group.prefix,
                deferred=frozenset(
                    assignment.index for assignment in channels if assignment.deferred_contested
                ),
                hold_before_write=hold_replaced_package,
                named_for_the_image=named,
                basal_body_suggestion_disabled=basal_body_suggestion_disabled,
            )
        return None if outcome == "kept_for_basal_bodies" else outcome

    def channel_labels_of_package(
        self,
        sample_id: str,
        channels: SampleChannels,
        *,
        cilium_model_channel: int | None,
        marker_entries: Sequence[MarkerLibraryEntry] = (),
        basal_body_suggestion_disabled: bool | None = None,
    ) -> ImageChannelLabels | None:
        """Re-key package-indexed ``channels`` and ``cilium_model_channel`` to file
        positions as ``ImageChannelLabels`` without writing.

        Returns ``None`` if no package exists, channel indices mismatch the package,
        ``cilium_model_channel`` is out of range, or file positions cannot be
        determined.
        """

        slot = self.slot_for(sample_id)
        indices = sorted(assignment.index for assignment in channels)
        with field_dir_lock(slot.field_dir):
            self._heal_interrupted_swap(slot)
            if not _is_written_package(slot.package_dir):
                return None
            declared = read_package_channel_declaration(slot.package_dir)
            if declared is None or indices != sorted(
                assignment.index for assignment in declared.channels
            ):
                return None
            if cilium_model_channel is not None and not 0 <= cilium_model_channel < len(indices):
                return None
            positions = self._file_positions_of_package(
                slot, read_field_record(slot.field_dir), declared, self._group_of_sample(sample_id)
            )
        if positions is None:
            return None
        return ImageChannelLabels(
            covered=frozenset(positions),
            stains={
                positions[assignment.index]: assignment.marker_id
                for assignment in channels
                if names_a_stain(assignment.marker_id)
            },
            deferred=frozenset(
                positions[assignment.index]
                for assignment in channels
                if assignment.deferred_contested and not names_a_stain(assignment.marker_id)
            ),
            cilium_model_channel=(
                None if cilium_model_channel is None else positions[cilium_model_channel]
            ),
            marker_entries=tuple(marker_entries),
            basal_body_suggestion_disabled=basal_body_suggestion_disabled,
        )

    @_changes_the_folder
    def relabel_field_by_file_position(
        self,
        sample_id: str,
        labels: ImageChannelLabels,
        *,
        hold_replaced_package: bool = False,
    ) -> RelabelOutcome | None:
        """Apply stains by file position under the field lock. Keep uncovered channels
        and clear unspecified stains within the covered set. Return None without
        writing when mapping or relabelling fails.
        """

        slot = self.slot_for(sample_id)
        with field_dir_lock(slot.field_dir):
            self._heal_interrupted_swap(slot)
            if not _is_written_package(slot.package_dir):
                return None
            declared = read_package_channel_declaration(slot.package_dir)
            if declared is None:
                return None
            positions = self._file_positions_of_package(
                slot, read_field_record(slot.field_dir), declared, self._group_of_sample(sample_id)
            )
            if positions is None:
                return None
            assignments = []
            for assignment in sorted(declared.channels, key=lambda item: item.index):
                position = positions[assignment.index]
                if position in labels.covered:
                    marker_id = labels.stains.get(position, UNKNOWN_STAIN_MARKER_ID)
                    deferred = position in labels.deferred and not names_a_stain(marker_id)
                else:
                    marker_id = assignment.marker_id
                    deferred = assignment.deferred_contested
                assignments.append(
                    replace(
                        assignment,
                        marker_id=marker_id,
                        marker_id_source=None,
                        deferred_contested=deferred,
                    )
                )
            named = labels.cilium_model_channel
            return self.relabel_field(
                sample_id,
                SampleChannels(assignments=tuple(assignments)),
                cilium_model_channel=positions.index(named) if named in positions else None,
                marker_entries=labels.marker_entries,
                hold_replaced_package=hold_replaced_package,
                basal_body_suggestion_disabled=labels.basal_body_suggestion_disabled,
            )

    def image_files(self, sample_id: str) -> tuple[Path, ...]:
        """Return the surveyed channel file paths for ``sample_id`` in channel order, or
        ``()`` if unknown.
        """

        group = self._group_of_sample(sample_id)
        return () if group is None else tuple(Path(path) for path in group.paths)

    def _group_of_sample(self, sample_id: str) -> FovGroup | None:
        for group in self._survey.fov_groups:
            if self.sample_id_for_group(group) == sample_id:
                return group
        return None

    def _folder_cilium_model_channel_of(self, group: FovGroup | None) -> int | None:
        """Return the file position of the folder assignment's cilium-model channel for
        ``group``, or ``None`` if unset or unassigned.
        """

        if group is None:
            return None
        convention = self._survey.convention
        assignment = folder_channel_stains_for(
            read_folder_channel_stains(self.output_dir), channel_layout(group.paths, convention)
        )
        if assignment is None:
            return None
        return assignment.cilium_model_channel_position(group.paths, convention)

    @staticmethod
    def _library_of_package(
        slot: CohortFieldSlot,
        sample_id: str,
        carried: Sequence[MarkerLibraryEntry],
        *,
        carried_scope: str,
    ) -> MarkerLibrary:
        """Build the ``MarkerLibrary`` combining local declared markers, ``carried``
        entries and the package's own carried marker definitions.
        """

        return (
            local_declared_markers()
            .with_carried_entries(carried, scope=carried_scope)
            .with_package_entries(
                read_package_marker_entries(slot.package_dir), package=f"sample {sample_id}"
            )
            .library
        )

    def _give_package_channel_stains(
        self,
        slot: CohortFieldSlot,
        sample_id: str,
        markers: Mapping[int, str],
        cilium_model_channel: int | None,
        *,
        carried: Sequence[MarkerLibraryEntry],
        carried_scope: str,
        stain_source: str,
        field_prefix: str,
        deferred: frozenset[int] = frozenset(),
        hold_before_write: bool = False,
        named_for_the_image: NamedForTheImage | None = None,
        basal_body_suggestion_disabled: bool | None = None,
        cilium_model_channel_outside_package: bool = False,
        keep_channel_read_when_unsettled: bool = False,
    ) -> Literal["relabelled", "already_so", "kept_for_basal_bodies"]:
        """Update stain declarations and field provenance under the field lock. Keep any
        required centrosome channel. If requested, retain the prior cilium input when
        stains are ambiguous. Matching manifests can still require a record update.
        """

        package = load_sample_package(slot.package_dir)
        declared = (
            local_declared_markers()
            .with_carried_entries(carried, scope=carried_scope)
            .with_package_entries(package.marker_entries, package=f"sample {sample_id}")
        )
        library = declared.library
        earlier = {assignment.index: assignment for assignment in package.channels}
        stained = []
        for index in sorted(earlier):
            marker_id = markers.get(index)
            if not names_a_stain(marker_id):
                continue
            before = earlier[index]
            entry = library.get(marker_id)
            if before.marker_id == marker_id:
                display_name = before.display_name
            elif entry is not None:
                display_name = entry.display_name
            else:
                display_name = marker_id.upper()
            stained.append(
                ChannelAssignment(
                    index=index,
                    marker_id=marker_id,
                    marker_id_source=None,
                    display_name=display_name,
                    source_plane_index=before.source_plane_index,
                )
            )
        channels = fill_unidentified_channels(
            SampleChannels(assignments=tuple(stained)),
            len(earlier),
            deferred_contested_indices=tuple(
                sorted(index for index in deferred if index not in markers)
            ),
            source_plane_indices={
                index: int(assignment.source_plane_index)
                for index, assignment in earlier.items()
                if assignment.source_plane_index is not None
            },
        )
        marker_ids = tuple(assignment.marker_id for assignment in channels)
        if centrosome_suggestions_lack_a_centrosome_channel(
            package.basal_body_annotations, marker_ids
        ):
            return "kept_for_basal_bodies"
        entries = package_marker_entries_to_carry(marker_ids, declared)
        if keep_channel_read_when_unsettled and cilium_model_channel is None:
            cilium_model_channel = _channel_read_under_unsettled_stains(
                package.spec_overrides.cilium_bootstrap_channel_index,
                read_field_record(slot.field_dir),
                tuple(marker_id if names_a_stain(marker_id) else None for marker_id in marker_ids),
                library=library,
                field_prefix=field_prefix,
            )
        overrides = replace(
            package.spec_overrides, cilium_bootstrap_channel_index=cilium_model_channel
        )
        if basal_body_suggestion_disabled is not None:
            overrides = replace(
                overrides, basal_body_suggestion_disabled=bool(basal_body_suggestion_disabled)
            )

        def labels(declaration: SampleChannels) -> tuple[tuple[int, str, bool], ...]:
            return tuple(
                (assignment.index, assignment.marker_id, assignment.deferred_contested)
                for assignment in declaration
            )

        stains = tuple(marker_id if names_a_stain(marker_id) else None for marker_id in marker_ids)
        try:
            read, signals, _reason = cilium_model_and_signal_positions(
                stains,
                library=library,
                field_prefix=field_prefix,
                named_index=cilium_model_channel,
            )
        except CiliaScopeError:
            # The stains leave the cilium model's channel unsettled; the
            # next folder run says so, and the record's signals stand.
            read, signals = None, None

        def with_cilium_channel_moved(record: Mapping[str, object]) -> dict[str, object]:
            moved = cilium_model_channel_outside_package or cilium_channel_moved_since_found(
                record, stains, cilium_model_channel, read
            )
            updated = dict(record)
            # The package declares these stains now.
            updated.pop(FOLDER_STAINS_NOT_IN_PACKAGE_KEY, None)
            if moved:
                updated[CILIUM_CHANNEL_MOVED_KEY] = True
            else:
                updated.pop(CILIUM_CHANNEL_MOVED_KEY, None)
            return updated

        if (
            labels(package.channels) == labels(channels)
            and package.spec_overrides == overrides
            and package.marker_entries == entries
        ):
            record = read_field_record(slot.field_dir)
            if record is not None:
                updated = with_cilium_channel_moved(record)
                if named_for_the_image is not None:
                    updated = with_named_for_the_image(updated, named_for_the_image)
                if updated != record:
                    updated["generation"] = _next_generation(record)
                    write_yaml(slot.field_run_path, updated)
            return "already_so"
        if hold_before_write:
            _keep_copy_before_edit(slot)
        rewrite_package_manifest(
            replace(package, channels=channels, spec_overrides=overrides, marker_entries=entries),
            slot.package_dir,
        )
        record = read_field_record(slot.field_dir)
        if record is not None:
            relabelled = with_cilium_channel_moved(
                relabelled_field_record(record, stains, signals, stain_source=stain_source)
            )
            if named_for_the_image is not None:
                relabelled = with_named_for_the_image(relabelled, named_for_the_image)
            relabelled["generation"] = _next_generation(record)
            write_yaml(slot.field_run_path, relabelled)
        return "relabelled"

    @staticmethod
    def _write_named_for_the_image(
        slot: CohortFieldSlot,
        record: Mapping[str, object],
        named: NamedForTheImage,
        *,
        folder_stains_not_in_package: bool = False,
    ) -> None:
        """Write per-image overrides (and optionally
        ``FOLDER_STAINS_NOT_IN_PACKAGE_KEY``) to ``field_run.yaml``, incrementing
        ``generation`` only when the record changes.
        """

        updated = with_named_for_the_image(record, named)
        if folder_stains_not_in_package:
            updated[FOLDER_STAINS_NOT_IN_PACKAGE_KEY] = True
        if updated == dict(record):
            return
        updated["generation"] = _next_generation(record)
        write_yaml(slot.field_run_path, updated)

    def sample_id_of_image(self, first_file: str | Path) -> str | None:
        """Return the ``sample_id`` for the surveyed image whose first channel file
        matches ``first_file``, or ``None`` if unrecognised.
        """

        group = self._group_of_image(first_file)
        return None if group is None else self.sample_id_for_group(group)

    def _group_of_image(self, first_file: str | Path) -> FovGroup | None:
        key = pixel_size_decision_key(first_file)
        for group in self._survey.fov_groups:
            if group.paths and pixel_size_decision_key(group.paths[0]) == key:
                return group
        return None

    def channel_decisions(self) -> tuple[object, ...]:
        """Return a comparable snapshot of all folder and per-image channel decisions
        that affect folder planning, cached per field against file stamps.

        First element is the ``(ino, mtime_ns, size)`` stamp of the folder
        channel-stains file (or ``None``), followed by ``(sample_id, NamedForTheImage
        | None | "unreadable")`` using ``field_settings.yaml`` while present and
        ``field_run.yaml`` thereafter.
        """

        def written(path: Path) -> tuple[int, int, int] | None:
            try:
                stat = path.stat()
            except OSError:
                return None
            return (stat.st_ino, stat.st_mtime_ns, stat.st_size)

        decisions: list[object] = [
            written(folder_channel_stains_path(self.output_dir))
        ]
        for group in self._survey.fov_groups:
            sample_id = self.sample_id_for_group(group)
            slot = self.slot_for(sample_id)
            settings_path = field_settings_path(slot.field_dir)
            record_path = slot.field_dir / FIELD_RECORD_NAME
            key = (written(settings_path), written(record_path))
            cached = self._channel_decisions.get(sample_id)
            if cached is None or cached[0] != key:
                if key[0] is not None:
                    settings = read_field_settings(slot.field_dir)
                    named: object = None if settings is None else settings.named_for_the_image()
                else:
                    try:
                        named = NamedForTheImage.from_record(read_field_record(slot.field_dir))
                    except ValueError:
                        named = "unreadable"
                cached = (key, named)
                self._channel_decisions[sample_id] = cached
            decisions.append((sample_id, cached[1]))
        return tuple(decisions)

    def pixel_size_decisions(
        self,
    ) -> dict[str, KeptPixelSize | ChosenPixelSize | FolderPixelSize]:
        """Key saved decisions by first channel path. Use package provenance when
        available. For unpackaged images prefer a manual value, then a folder value,
        then a conflict choice. Keep agreeing file calibrations.
        """

        folder = self.folder_pixel_size_entered()
        decisions: dict[str, float | KeptPixelSize | ChosenPixelSize | FolderPixelSize] = {}
        for group in self._survey.fov_groups:
            if not group.paths:
                continue
            sample_id = self.sample_id_for_group(group)
            slot = self.slot_for(sample_id)
            manifest_path = slot.package_dir / "sample.yaml"
            try:
                stat = manifest_path.stat()
            except OSError:
                # No package: the decision, if any, is in the record kept
                # for an image without one.
                self._package_pixel_size_decisions.pop(sample_id, None)
                settings = read_field_settings(slot.field_dir)
                decision = None if settings is None else settings.pixel_size_decision()
                if not isinstance(decision, KeptPixelSize) and folder is not None:
                    decision = folder
                if decision is not None:
                    decisions[pixel_size_decision_key(group.paths[0])] = decision
                continue
            # Reparse only the manifests of fields that changed.
            written = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            cached = self._package_pixel_size_decisions.get(sample_id)
            if cached is None or cached[0] != written:
                cached = (written, package_pixel_size_decision(manifest_path.parent))
                self._package_pixel_size_decisions[sample_id] = cached
            if cached[1] is not None:
                decisions[pixel_size_decision_key(group.paths[0])] = cached[1]
        return decisions

    def _package_calibration(
        self, sample_id: str, record: dict
    ) -> tuple[float | None, str | None]:
        """Return ``(pixel_size_um, source)`` from ``record`` (``pixel_size_um_source``
        or ``pixel_size_source``) or ``sample.yaml``, else ``(None, None)``.
        """

        size = record.get("pixel_size_um")
        # ``pixel_size_source`` is the same fact under the key older batch
        # prediction records used; it is read when ``pixel_size_um_source``
        # is absent.
        source = record.get("pixel_size_um_source") or record.get("pixel_size_source")
        if isinstance(size, (int, float)) and isinstance(source, str):
            return float(size), source
        manifest_path = self.slot_for(sample_id).package_dir / "sample.yaml"
        try:
            manifest = read_package_manifest(manifest_path)
        except Exception:
            return None, None
        if not isinstance(manifest, dict):
            return None, None
        size = manifest.get("pixel_size_um")
        source = manifest.get("pixel_size_um_source")
        if isinstance(size, (int, float)) and isinstance(source, str):
            return float(size), source
        return None, None
