"""Write an annotated sample into the workspace as a sample package.

The annotator's corrected image, masks, objects and metadata become a sample
package under ``<export_root>/<bucket>/<sample_id>/``, where the bucket is the
slide id or, for a slide-less sample, a source-fingerprint prefix. The package
is never written in place: it is materialized in a pending directory outside
the export root, optionally finalized there by the caller, read back and
checked, and only then promoted into place with durable renames, so the
active path never holds a partially written package.

Re-exporting a sample that already has a package moves the old one into
``package-archive/`` beside a ``replacement.yaml`` record of both payload
fingerprints and annotators, so earlier ground truth is kept and traceable.
When a step of that exchange fails, the record names how far it got and the
old package is restored where possible. An exchange interrupted by a crash
is recovered on the next export of the same sample by moving the hidden
package back, when exactly one readable package is left beside the active
path; anything else is refused until repaired by hand.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from ciliascope.knowledge.channels.input_bindings import NUCLEUS_RUNNER_BINDING
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.provenance import PixelSizeSource
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    CiliumObject,
    CiliumPolyline,
    DerivedMetadataEntry,
    ImportedPredictionSource,
    NucleusInstanceProvenance,
    NucleusObject,
    ObjectCardinality,
    ParentLink,
    ProducingModelIdentity,
    SamplePackage,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.contracts.sample_package_errors import CILIAML_PACKAGE_REFUSAL
from ciliascope.io.workspace.ciliaml_workspace import (
    package_carries_ciliaml_identity,
    refuse_writing_into_ciliaml_package,
)
from ciliascope.io.workspace.durable_fs import (
    DurabilityCapabilityError,
    ensure_directory_durably,
    flush_tree_required,
    move_tree_durably,
    naming_folder,
    promote_tree_durably,
)
from ciliascope.io.package.finalization_records import (
    FinalizedPackageValidationError,
    VerifiedSamplePackage,
    _validate_finalized_sample_package_records_with_verified_package,
)
from ciliascope.io.package.discovery import find_package_dirs
from ciliascope.io.package.naming import (
    package_bucket_dir_name,
    safe_package_dir_name,
    safe_sample_dir_name,
    utc_timestamp_token,
)
from ciliascope.io.package.reader import (
    current_payload_fingerprint,
    load_sample_payload,
    manifest_sha256,
)
from ciliascope.io.package.writer import write_sample_package
from ciliascope.knowledge.markers import MarkerLibraryEntry

_SAME_TRANSACTION_VERIFICATION = object()


@dataclass(frozen=True)
class FinalizePendingResult:
    """Structured result returned by finalizers for same-transaction reuse.

    Attributes
    ----------
    block : Mapping[str, object]
        The finalization block written into the pending package.
    verified_package : VerifiedSamplePackage
        The verification the block was written against; the exporter
        reuses it instead of reading the package again, after checking it
        still matches the package on disk.
    """

    block: Mapping[str, object]
    verified_package: VerifiedSamplePackage
    _verification_token: object | None = field(
        default=None,
        repr=False,
        compare=False,
    )


def _same_transaction_finalize_pending_result(
    *,
    block: Mapping[str, object],
    verified_package: VerifiedSamplePackage,
) -> FinalizePendingResult:
    return FinalizePendingResult(
        block=block,
        verified_package=verified_package,
        _verification_token=_SAME_TRANSACTION_VERIFICATION,
    )


def _safe_slide_dir_name(slide_id: str) -> str:
    """Coerce a present slide id into a filesystem-safe directory name."""

    return safe_package_dir_name((slide_id or "").strip(), kind="slide id")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for suffix in range(2, 1000):
        candidate = path.with_name(f"{path.name}-{suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"could not allocate a unique package path under {path.parent}")


def _require_outside_export_root(
    path: Path,
    *,
    export_root: Path,
    label: str,
) -> None:
    path_resolved = path.resolve(strict=False)
    export_resolved = export_root.resolve(strict=False)
    if path_resolved == export_resolved or path_resolved.is_relative_to(
        export_resolved
    ):
        raise ValueError(
            f"{label} path must be outside the active export root: {path}"
        )


def _raise_move_error(
    exc: Exception,
    *,
    action: str,
    active_dir: Path,
    pending_dir: Path,
    archive_dir: Path | None,
) -> None:
    archive_text = "none" if archive_dir is None else str(archive_dir)
    # A refused rename is said to the person in a sentence naming the folder
    # it happened in. The packages folder can be set outside the workspace,
    # so the sentence names it rather than the workspace folder, both in the
    # cause and in this error's own text.
    cause: Exception = (
        naming_folder(exc, "packages folder")
        if isinstance(exc, DurabilityCapabilityError)
        else exc
    )
    message = (
        f"{action} failed: {cause}; active={active_dir}; "
        f"pending={pending_dir}; archive={archive_text}"
    )
    if isinstance(exc, PermissionError):
        raise PermissionError(message) from cause
    raise RuntimeError(message) from cause


def _write_replacement_failure_record(
    archive_entry: Path,
    record: dict[str, object],
    *,
    status: str,
    exc: Exception,
) -> None:
    failure_record = dict(record)
    failure_record["replacement_status"] = status
    failure_record["failure"] = str(exc)
    write_yaml(archive_entry / "replacement.yaml", failure_record)


def _remove_pending_package(pending_dir: Path) -> None:
    if pending_dir.exists():
        shutil.rmtree(pending_dir)


def _exchange_candidates_for_active(active_dir: Path) -> tuple[Path, ...]:
    parent = active_dir.parent
    if not parent.is_dir():
        return ()
    prefix = f".{active_dir.name}.exchange-"
    return tuple(
        sorted(
            candidate
            for candidate in parent.iterdir()
            if candidate.name.startswith(prefix) and candidate.is_dir()
        )
    )


def _recover_interrupted_package_exchange(
    active_dir: Path,
    *,
    sample_id: str,
) -> None:
    candidates = _exchange_candidates_for_active(active_dir)
    if not candidates:
        return
    candidate_names = ", ".join(candidate.name for candidate in candidates)
    if active_dir.exists():
        raise RuntimeError(
            "interrupted package exchange needs manual repair: active package "
            f"and exchange sibling both exist; active={active_dir}; "
            f"exchange={candidate_names}"
        )
    readable: list[Path] = []
    failures: list[str] = []
    for candidate in candidates:
        try:
            payload = load_sample_payload(candidate)
            if payload.package.sample_id != sample_id:
                raise ValueError(
                    f"sample_id {payload.package.sample_id!r} does not match "
                    f"{sample_id!r}"
                )
        except Exception as exc:
            failures.append(f"{candidate.name}: {exc}")
        else:
            readable.append(candidate)
    if len(candidates) == 1 and len(readable) == 1:
        try:
            os.replace(readable[0], active_dir)
        except OSError as exc:
            raise RuntimeError(
                "interrupted package exchange could not restore the hidden "
                f"active package; active={active_dir}; exchange={readable[0]}"
            ) from exc
        return
    detail = "; ".join(failures) if failures else candidate_names
    raise RuntimeError(
        "interrupted package exchange needs manual repair before export can "
        f"continue; active={active_dir}; exchange={candidate_names}; "
        f"details={detail}"
    )


def _package_at_root(package: SamplePackage, root_dir: Path) -> SamplePackage:
    return replace(package, root_dir=root_dir)


def _package_from_finalize_result(
    result: object,
    *,
    pending_dir: Path,
    sample_id: str,
) -> SamplePackage | None:
    if not isinstance(result, FinalizePendingResult):
        return None
    verified_package = result.verified_package
    try:
        current_block = _validate_finalized_sample_package_records_with_verified_package(
            pending_dir,
            verified_package=verified_package,
        )
    except FinalizedPackageValidationError as exc:
        raise ValueError(
            "finalize_pending returned stale package verification for "
            f"package: {pending_dir}"
        ) from exc
    if dict(result.block) != dict(current_block):
        raise ValueError(
            "finalize_pending returned stale finalization records for "
            f"package: {pending_dir}"
        )
    if result._verification_token is not _SAME_TRANSACTION_VERIFICATION:
        try:
            current_payload = current_payload_fingerprint(pending_dir)
        except (OSError, ValueError) as exc:
            raise ValueError(
                "finalize_pending returned stale package payload for "
                f"package: {pending_dir}"
            ) from exc
        if current_payload != verified_package.payload_fingerprint:
            raise ValueError(
                "finalize_pending returned stale package payload for "
                f"package: {pending_dir}"
            )
    package = verified_package.payload.package
    if package.root_dir != pending_dir:
        raise ValueError(
            "finalize_pending returned verification for a different package: "
            f"expected root_dir={pending_dir}, got {package.root_dir}"
        )
    if package.sample_id != sample_id:
        raise ValueError(
            "finalize_pending returned verification for a different sample: "
            f"expected sample_id={sample_id!r}, got {package.sample_id!r}"
        )
    return package


class SamplePackageExporter:
    """Writes annotated samples as packages under one workspace export root.

    Parameters
    ----------
    export_root : str | Path
        Where active packages are filed, as ``<bucket>/<sample_id>/``.
    archive_root : str | Path | None
        Where replaced packages are archived; ``None`` means
        ``package-archive`` beside the export root.
    pending_root : str | Path | None
        Where packages are materialized before promotion; ``None`` means
        ``package-pending`` beside the export root. Must lie outside the
        export root.
    clock : Callable[[], datetime] | None
        Source of the current time; ``None`` uses UTC now.
    """

    def __init__(
        self,
        *,
        export_root: str | Path,
        archive_root: str | Path | None = None,
        pending_root: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.export_root = Path(export_root)
        self.archive_root = (
            Path(archive_root)
            if archive_root is not None
            else self.export_root.parent / "package-archive"
        )
        self.pending_root = (
            Path(pending_root)
            if pending_root is not None
            else self.export_root.parent / "package-pending"
        )
        self._clock = clock or (lambda: datetime.now(UTC))

    def target_package_dir(self, slide_id: str, sample_id: str) -> Path:
        """Locate the ``<bucket>/<sample_id>/`` package path for a sample.

        A real slide names the bucket directly, grouping every package for
        one slide together on disk and keeping two project exports whose
        per-image stems collide apart. When the slide is absent the bucket
        is a source-fingerprint prefix the writer chose at finalize; this
        read side does not know that fingerprint, so it scans one bucket
        level under the export root for the sample's manifest and returns
        the first match in sorted order, falling back to
        ``<export_root>/<sample_id>`` when none exists yet.

        Parameters
        ----------
        slide_id : str
            The slide id; blank when the sample has none.
        sample_id : str
            The sample id.

        Returns
        -------
        Path
            The package directory.

        Raises
        ------
        InputRefusal
            If the sample or slide id is not a safe folder name.
        """

        safe_sample = safe_sample_dir_name(sample_id)
        cleaned_slide = (slide_id or "").strip()
        if cleaned_slide:
            return self.export_root / _safe_slide_dir_name(cleaned_slide) / safe_sample
        for candidate in find_package_dirs(
            self.export_root, sample_id=safe_sample, sort=True
        ):
            return candidate
        return self.export_root / safe_sample

    def expected_target_package_dir(
        self,
        slide_id: str | None,
        sample_id: str,
        *,
        source_fingerprint: str,
    ) -> Path:
        """Build the canonical target path without inspecting the filesystem.

        Parameters
        ----------
        slide_id : str | None
            The slide id; ``None`` or blank files the package under a
            source-fingerprint bucket.
        sample_id : str
            The sample id.
        source_fingerprint : str
            The package's source fingerprint.

        Returns
        -------
        Path
            ``<export_root>/<bucket>/<sample_id>``.

        Raises
        ------
        InputRefusal
            If the sample or slide id is not a safe folder name.
        ValueError
            If a fingerprint bucket is needed and the fingerprint is not a
            hex digest of at least 16 characters.
        """

        return (
            self.export_root
            / package_bucket_dir_name(slide_id, source_fingerprint)
            / safe_sample_dir_name(sample_id)
        )

    def target_replacement_archive_entry(
        self,
        slide_id: str,
        sample_id: str,
        *,
        source_fingerprint: str | None = None,
        timestamp: datetime | None = None,
    ) -> tuple[datetime, Path]:
        """Choose the archive entry a replaced package of this sample moves into.

        Parameters
        ----------
        slide_id : str
            The slide id; blank when the sample has none.
        sample_id : str
            The sample id.
        source_fingerprint : str | None
            The package's source fingerprint; required when there is no
            slide id.
        timestamp : datetime | None
            When the replacement happens; ``None`` reads the clock.

        Returns
        -------
        tuple[datetime, Path]
            The timestamp, and
            ``<archive_root>/<bucket>/<sample_id>/<UTC timestamp>-replaced``,
            suffixed ``-2``, ``-3`` ... when that path exists.

        Raises
        ------
        ValueError
            If there is neither a slide id nor a fingerprint, or the entry
            would lie inside the export root.
        InputRefusal
            If the sample or slide id is not a safe folder name.
        FileExistsError
            If no unique entry path is free.
        """
        timestamp = timestamp or self._clock()
        safe_sample_dir = safe_sample_dir_name(sample_id)
        archive_entry = _unique_path(
            self.archive_root
            / self._archive_bucket(slide_id, source_fingerprint)
            / safe_sample_dir
            / f"{utc_timestamp_token(timestamp)}-replaced"
        )
        _require_outside_export_root(
            archive_entry,
            export_root=self.export_root,
            label="archive package",
        )
        return timestamp, archive_entry

    def _archive_bucket(self, slide_id: str, source_fingerprint: str | None) -> str:
        cleaned_slide = (slide_id or "").strip()
        if cleaned_slide:
            return _safe_slide_dir_name(cleaned_slide)
        if source_fingerprint is not None:
            return package_bucket_dir_name(None, source_fingerprint)
        raise ValueError(
            "source_fingerprint is required to archive a package that has no "
            "slide id"
        )

    def export_sample(
        self,
        *,
        sample_id: str,
        image: np.ndarray,
        mask: np.ndarray,
        pixel_size_um: float,
        pixel_size_um_source: PixelSizeSource,
        pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = (),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px: (
            float | None
        ) = None,
        pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
        pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
        annotator: str | None,
        slide_id: str | None,
        source_fingerprint: str,
        plugin_version: str | None,
        mask_schema: str,
        companion_masks: Mapping[str, tuple[np.ndarray, str]] | None = None,
        parent_links: Iterable[ParentLink] | None = None,
        cilium_polylines: Iterable[CiliumPolyline] | None = None,
        cilium_objects: Iterable[CiliumObject] | None = None,
        cilium_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
        nucleus_objects: Iterable[NucleusObject] | None = None,
        nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
        basal_body_annotations: Iterable[BasalBodyAnnotation] | None = None,
        channels: SampleChannels | None = None,
        spec_overrides: object | None = None,
        overlay_derived: bool = False,
        overlay_source_planes: tuple[int, ...] | None = None,
        overlay_source_plane_count: int | None = None,
        confirmed_no_cilia: bool = False,
        confirmed_no_nuclei: bool = False,
        object_cardinality: ObjectCardinality = "one_per_nucleus",
        prediction_source_model_ids: Mapping[str, str | None] | None = None,
        prediction_source_model_identities: (
            Mapping[str, ProducingModelIdentity] | None
        ) = None,
        imported_prediction_sources: (
            Mapping[str, ImportedPredictionSource | Mapping[str, object]] | None
        ) = None,
        nucleus_instance_provenance: Iterable[NucleusInstanceProvenance] | None = None,
        cilium_length_bounds: CiliumLengthBoundsReport | None = None,
        cilium_length_bounds_objects_edited_by_hand: bool | None = None,
        carried_marker_entries: Iterable[MarkerLibraryEntry] = (),
        source_lab: str | None = None,
        metadata_slots: Mapping[str, MetadataSlot] | None = None,
        derived_metadata: Mapping[str, DerivedMetadataEntry] | None = None,
        replace_existing: bool = False,
        replacement_archive_entry: str | Path | None = None,
        replacement_timestamp: datetime | None = None,
        finalize_pending: Callable[[Path], object] | None = None,
        phase_durations_s: dict[str, float] | None = None,
    ) -> SamplePackage:
        """Write one annotated sample as the active package of its sample.

        The package is written into a pending directory, optionally
        finalized there, read back and checked, and only then promoted to
        ``<export_root>/<bucket>/<sample_id>/`` (see the module docstring).

        Parameters
        ----------
        sample_id, slide_id, annotator : str, str | None, str | None
            Identity values. A ``sample_id`` or ``slide_id`` slot with a
            value in ``metadata_slots`` overrides the argument, and the
            result chooses the package path. Their sources arrive only
            through ``metadata_slots``; a value without one is refused by
            the writer.
        metadata_slots : Mapping[str, MetadataSlot] | None
            Values with sources, passed to the writer over the slots built
            from the identity arguments and the pixel size.
        channels : SampleChannels | None
            One binding per image channel; required and non-empty.
        mask_schema : str
            Schema of the primary mask; must be a cilium schema
            (``cilium-...``).
        companion_masks : Mapping[str, tuple[np.ndarray, str]] | None
            Role to ``(array, schema_id)``. A ``cilium-instance`` export
            whose channels include the nucleus runner's marker needs a
            non-empty ``nucleus-instance`` ``nucleus`` mask, unless it
            carries nucleus objects or ``confirmed_no_nuclei`` is set.
        image, mask, pixel_size_um, pixel_size_um_source, source_fingerprint, plugin_version
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        parent_links, cilium_polylines, cilium_objects, cilium_object_masks, nucleus_objects, nucleus_object_masks, basal_body_annotations
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        pixel_size_um_cross_checked_sources, pixel_size_um_cross_check_drift_warning_absolute_um_per_px, pixel_size_um_cross_checked_stated_um_per_px, pixel_size_um_stated_by_channel
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        spec_overrides, overlay_derived, overlay_source_planes, overlay_source_plane_count, confirmed_no_cilia, confirmed_no_nuclei, object_cardinality
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        prediction_source_model_ids, prediction_source_model_identities, imported_prediction_sources, nucleus_instance_provenance
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        cilium_length_bounds, cilium_length_bounds_objects_edited_by_hand, carried_marker_entries, source_lab, derived_metadata
            As for :func:`~ciliascope.io.package.writer.write_sample_package`.
        replace_existing : bool
            Replace an existing active package, archiving it; without it an
            existing package is refused.
        replacement_archive_entry : str | Path | None
            Where the replaced package is archived; ``None`` chooses
            :meth:`target_replacement_archive_entry`. Must not exist yet.
        replacement_timestamp : datetime | None
            Time of the export, naming the pending and archive entries;
            ``None`` reads the clock.
        finalize_pending : Callable[[Path], object] | None
            Called with the pending package directory before promotion. A
            :class:`FinalizePendingResult` it returns is reused after
            checking it still matches the package on disk; anything else
            makes the exporter read the package back itself.
        phase_durations_s : dict[str, float] | None
            When given, receives the seconds spent on
            ``package_materialization``, ``current_package_validation`` and
            ``package_promotion``.

        Returns
        -------
        SamplePackage
            The package as written, rooted at its active directory.

        Raises
        ------
        ValueError
            If ``channels`` is empty, the mask schema is not a cilium
            schema, a required nucleus mask is missing, of another schema or
            empty, a pending or archive path would lie inside the export
            root, an existing active package names another sample, or
            ``finalize_pending`` returned a verification that no longer
            matches the pending package; and whatever the writer refuses.
        TypeError
            If a ``sample_id`` or ``slide_id`` slot is not a
            :class:`MetadataSlot`.
        InputRefusal
            If the sample or slide id is not a safe folder name.
        FileExistsError
            If the active path is not a directory, a package exists and
            ``replace_existing`` is false, or the archive entry exists.
        ciliascope.io.workspace.ciliaml_workspace.CiliaMLWriteRefused
            If the active package was written by CiliaML where writing into
            it is not allowed.
        RuntimeError
            If an interrupted earlier exchange needs repair by hand, or a
            move fails (the message names the active, pending and archive
            paths).
        PermissionError
            If a move is refused by the file system.
        """
        if channels is None or len(channels) == 0:
            raise ValueError("channels are required for new annotation exports")
        if not mask_schema.startswith("cilium-"):
            raise ValueError(
                "annotation export requires a cilium primary mask schema; "
                f"got {mask_schema!r}"
            )
        nucleus_objects_tuple = tuple(nucleus_objects or ())
        channel_marker_ids = tuple(
            assignment.marker_id for assignment in channels.assignments
        )
        # A field its annotator stated holds no nuclei is exempt: the writer
        # gives it an empty nucleus mask and refuses one holding a nucleus.
        if (
            mask_schema == "cilium-instance"
            and NUCLEUS_RUNNER_BINDING.required_marker_id in channel_marker_ids
            and not nucleus_objects_tuple
            and not confirmed_no_nuclei
        ):
            nucleus_mask = None if companion_masks is None else companion_masks.get("nucleus")
            if nucleus_mask is None:
                raise ValueError(
                    "cilium-instance annotation exports with a nucleus channel "
                    "require a non-empty nucleus companion mask"
                )
            nucleus_data, schema_id = nucleus_mask
            if schema_id != "nucleus-instance":
                raise ValueError(
                    "cilium-instance annotation exports with a nucleus channel "
                    "require a nucleus-instance companion mask"
                )
            if not bool(np.any(np.asarray(nucleus_data))):
                raise ValueError(
                    "cilium-instance annotation exports with a nucleus channel "
                    "require a non-empty nucleus companion mask"
                )
        supplied_metadata_slots = dict(metadata_slots or {})
        sample_id_slot = supplied_metadata_slots.get("sample_id")
        if sample_id_slot is not None:
            if not isinstance(sample_id_slot, MetadataSlot):
                raise TypeError(
                    "metadata_slots['sample_id'] must be a MetadataSlot, "
                    f"got {type(sample_id_slot).__name__}"
                )
            if sample_id_slot.has_value:
                sample_id = str(sample_id_slot.value)
        slide_id_slot = supplied_metadata_slots.get("slide_id")
        if slide_id_slot is not None:
            if not isinstance(slide_id_slot, MetadataSlot):
                raise TypeError(
                    "metadata_slots['slide_id'] must be a MetadataSlot, "
                    f"got {type(slide_id_slot).__name__}"
                )
            if slide_id_slot.has_value:
                slide_id = None if slide_id_slot.value is None else str(slide_id_slot.value)
        safe_bucket_dir = package_bucket_dir_name(slide_id, source_fingerprint)
        safe_sample_dir = safe_sample_dir_name(sample_id)
        active_dir = self.export_root / safe_bucket_dir / safe_sample_dir
        if active_dir.exists() and not active_dir.is_dir():
            raise FileExistsError(
                f"sample package output path already exists and is not a "
                f"directory: {active_dir}"
            )

        timestamp = replacement_timestamp or self._clock()
        timestamp_token = utc_timestamp_token(timestamp)
        # Pending packages are short-lived intermediates that get moved
        # into place atomically. Keeping them flat avoids leaving empty
        # <slide_id>/ parents around when a pending package fails
        # validation and is unlinked.
        pending_dir = _unique_path(
            self.pending_root / f"{safe_sample_dir}-{timestamp_token}"
        )
        _require_outside_export_root(
            pending_dir, export_root=self.export_root, label="pending package"
        )
        # The identity values arrive bare; their sources arrive only through
        # ``metadata_slots``, from the loader that read them. Nothing here
        # names a source, so a value whose slot is missing is refused by the
        # writer instead of being recorded as typed by hand.
        built_metadata_slots = {
            "sample_id": MetadataSlot(sample_id, None),
            "pixel_size_um": MetadataSlot(pixel_size_um, pixel_size_um_source),
            "annotator": MetadataSlot(annotator, None),
            "slide_id": MetadataSlot(slide_id, None),
        }
        built_metadata_slots.update(supplied_metadata_slots)
        export_kwargs = dict(
            sample_id=sample_id,
            image=image,
            mask=mask,
            pixel_size_um=pixel_size_um,
            pixel_size_um_source=pixel_size_um_source,
            pixel_size_um_cross_checked_sources=tuple(
                pixel_size_um_cross_checked_sources
            ),
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            ),
            pixel_size_um_cross_checked_stated_um_per_px=dict(pixel_size_um_cross_checked_stated_um_per_px or {}),
            pixel_size_um_stated_by_channel=dict(pixel_size_um_stated_by_channel or {}),
            annotator=annotator,
            slide_id=slide_id,
            source_fingerprint=source_fingerprint,
            plugin_version=plugin_version,
            mask_schema=mask_schema,
            metadata_slots=built_metadata_slots,
            companion_masks=companion_masks,
            parent_links=parent_links,
            cilium_polylines=tuple(cilium_polylines or ()),
            cilium_objects=tuple(cilium_objects or ()),
            cilium_object_masks=cilium_object_masks,
            nucleus_objects=nucleus_objects_tuple,
            nucleus_object_masks=nucleus_object_masks,
            basal_body_annotations=basal_body_annotations,
            channels=channels,
            spec_overrides=spec_overrides,
            overlay_derived=overlay_derived,
            overlay_source_planes=overlay_source_planes,
            overlay_source_plane_count=overlay_source_plane_count,
            confirmed_no_cilia=confirmed_no_cilia,
            confirmed_no_nuclei=confirmed_no_nuclei,
            object_cardinality=object_cardinality,
            prediction_source_model_ids=prediction_source_model_ids,
            prediction_source_model_identities=prediction_source_model_identities,
            imported_prediction_sources=imported_prediction_sources,
            nucleus_instance_provenance=nucleus_instance_provenance,
            cilium_length_bounds=cilium_length_bounds,
            cilium_length_bounds_objects_edited_by_hand=(
                cilium_length_bounds_objects_edited_by_hand
            ),
            carried_marker_entries=tuple(carried_marker_entries),
            source_lab=source_lab,
            derived_metadata=dict(derived_metadata or {}),
        )

        _recover_interrupted_package_exchange(active_dir, sample_id=sample_id)
        active_nonempty = active_dir.exists() and any(active_dir.iterdir())
        if active_nonempty:
            # A package CiliaML wrote is not read. It is replaced only where
            # writing into it is allowed (a converted working folder), and is
            # then archived as it lies, without the facts read from a package
            # of this version.
            if package_carries_ciliaml_identity(active_dir):
                refuse_writing_into_ciliaml_package(active_dir)
                active_package = None
            else:
                active_package = self._load_valid_package(active_dir, sample_id=sample_id)
            if not replace_existing:
                raise FileExistsError(
                    f"sample package output directory already exists: {active_dir}"
                )
            if replacement_archive_entry is None:
                _timestamp, archive_entry = self.target_replacement_archive_entry(
                    slide_id or "",
                    sample_id,
                    source_fingerprint=source_fingerprint,
                    timestamp=timestamp,
                )
            else:
                archive_entry = Path(replacement_archive_entry)
                if archive_entry.exists():
                    raise FileExistsError(
                        f"archive entry already exists: {archive_entry}"
                    )
            _require_outside_export_root(
                archive_entry,
                export_root=self.export_root,
                label="archive package",
            )
            return self._replace_existing_package(
                active_dir=active_dir,
                active_package=active_package,
                pending_dir=pending_dir,
                archive_entry=archive_entry,
                archived_package_dir=archive_entry / "package",
                timestamp=timestamp,
                export_kwargs=export_kwargs,
                finalize_pending=finalize_pending,
                phase_durations_s=phase_durations_s,
            )

        return self._export_first_package(
            active_dir=active_dir,
            pending_dir=pending_dir,
            export_kwargs=export_kwargs,
            finalize_pending=finalize_pending,
            phase_durations_s=phase_durations_s,
        )

    def _export_first_package(
        self,
        *,
        active_dir: Path,
        pending_dir: Path,
        export_kwargs: dict[str, object],
        finalize_pending: Callable[[Path], object] | None,
        phase_durations_s: dict[str, float] | None,
    ) -> SamplePackage:
        pending_package = self._materialize_pending_package(
            pending_dir=pending_dir,
            export_kwargs=export_kwargs,
            finalize_pending=finalize_pending,
            phase_durations_s=phase_durations_s,
        )
        if active_dir.exists():
            active_dir.rmdir()
        ensure_directory_durably(active_dir.parent)
        try:
            started = perf_counter()
            flush_tree_required(pending_dir)
            promote_tree_durably(pending_dir, active_dir)
            if phase_durations_s is not None:
                phase_durations_s["package_promotion"] = perf_counter() - started
        except Exception as exc:
            _remove_pending_package(pending_dir)
            _raise_move_error(
                exc,
                action="moving pending package to active package",
                active_dir=active_dir,
                pending_dir=pending_dir,
                archive_dir=None,
            )
        return _package_at_root(pending_package, active_dir)

    def _replace_existing_package(
        self,
        *,
        active_dir: Path,
        active_package: SamplePackage | None,
        pending_dir: Path,
        archive_entry: Path,
        archived_package_dir: Path,
        timestamp: datetime,
        export_kwargs: dict[str, object],
        finalize_pending: Callable[[Path], object] | None,
        phase_durations_s: dict[str, float] | None,
    ) -> SamplePackage:
        sample_id = str(export_kwargs["sample_id"])
        # ``active_package`` is ``None`` for a package CiliaML wrote, which is
        # not read: its payload fingerprint and annotator are recorded as
        # absent, with the reason they were not read.
        old_payload_fingerprint = (
            active_package.payload_fingerprint if active_package is not None else None
        )
        old_manifest_sha256 = manifest_sha256(active_dir)

        pending_package = self._materialize_pending_package(
            pending_dir=pending_dir,
            export_kwargs=export_kwargs,
            finalize_pending=finalize_pending,
            phase_durations_s=phase_durations_s,
        )
        new_payload_fingerprint = pending_package.payload_fingerprint
        new_manifest_sha256 = manifest_sha256(pending_dir)

        promotion_started = perf_counter()
        try:
            ensure_directory_durably(archive_entry)
        except Exception:
            _remove_pending_package(pending_dir)
            raise
        record = {
            "sample_id": sample_id,
            "replaced_at": timestamp.astimezone(UTC).isoformat(),
            "active_package_dir": str(active_dir),
            "pending_package_dir": str(pending_dir),
            "archived_package_dir": str(archived_package_dir),
            "archive_entry_dir": str(archive_entry),
            "old_payload_fingerprint": old_payload_fingerprint,
            "new_payload_fingerprint": new_payload_fingerprint,
            "old_manifest_sha256": old_manifest_sha256,
            "new_manifest_sha256": new_manifest_sha256,
            "archived_annotator": (
                active_package.annotator if active_package is not None else None
            ),
            "replacement_annotator": pending_package.annotator,
        }
        if active_package is None:
            record["archived_package_not_read"] = CILIAML_PACKAGE_REFUSAL
        try:
            write_yaml(archive_entry / "replacement.yaml", record)
        except Exception:
            _remove_pending_package(pending_dir)
            raise

        flush_tree_required(pending_dir)
        try:
            move_tree_durably(active_dir, archived_package_dir)
        except Exception as exc:
            archived_move_committed = archived_package_dir.is_dir() and not active_dir.exists()
            _write_replacement_failure_record(
                archive_entry,
                record,
                status=(
                    "archived_old_package_durability_uncertain"
                    if archived_move_committed
                    else "failed_before_old_package_archive"
                ),
                exc=exc,
            )
            if not archived_move_committed:
                _remove_pending_package(pending_dir)
            _raise_move_error(
                exc,
                action="durably archiving the replaced package",
                active_dir=active_dir,
                pending_dir=pending_dir,
                archive_dir=archived_package_dir,
            )
        try:
            promote_tree_durably(pending_dir, active_dir)
        except Exception as exc:
            new_active_committed = active_dir.is_dir() and not pending_dir.exists()
            if new_active_committed:
                _write_replacement_failure_record(
                    archive_entry,
                    record,
                    status="new_active_package_durability_uncertain",
                    exc=exc,
                )
                _raise_move_error(
                    exc,
                    action="durably promoting the replacement package",
                    active_dir=active_dir,
                    pending_dir=pending_dir,
                    archive_dir=archived_package_dir,
                )
            try:
                move_tree_durably(archived_package_dir, active_dir)
            except Exception as restore_exc:
                _write_replacement_failure_record(
                    archive_entry,
                    record,
                    status="failed_replacement_promotion_restore_failed",
                    exc=restore_exc,
                )
                raise RuntimeError(
                    "replacement promotion failed after the original package was "
                    "archived, and restoring it also failed; recovery is required. "
                    f"active={active_dir}; pending={pending_dir}; "
                    f"archive={archived_package_dir}; original_error={exc}; "
                    f"restore_error={restore_exc}"
                ) from restore_exc
            _write_replacement_failure_record(
                archive_entry,
                record,
                status="failed_replacement_promotion_restored",
                exc=exc,
            )
            _remove_pending_package(pending_dir)
            _raise_move_error(
                exc,
                action="durably promoting the replacement package",
                active_dir=active_dir,
                pending_dir=pending_dir,
                archive_dir=archived_package_dir,
            )
        if phase_durations_s is not None:
            phase_durations_s["package_promotion"] = (
                perf_counter() - promotion_started
            )
        return _package_at_root(pending_package, active_dir)

    def _materialize_pending_package(
        self,
        *,
        pending_dir: Path,
        export_kwargs: dict[str, object],
        finalize_pending: Callable[[Path], object] | None,
        phase_durations_s: dict[str, float] | None,
    ) -> SamplePackage:
        """Write the package into ``pending_dir``, finalize it, and read it back.

        The pending directory is removed if any step fails, so a refused
        export leaves nothing behind.
        """

        sample_id = str(export_kwargs["sample_id"])
        try:
            started = perf_counter()
            write_sample_package(package_dir=pending_dir, **export_kwargs)
            if phase_durations_s is not None:
                phase_durations_s["package_materialization"] = perf_counter() - started
            pending_package: SamplePackage | None = None
            started = perf_counter()
            if finalize_pending is not None:
                pending_package = _package_from_finalize_result(
                    finalize_pending(pending_dir),
                    pending_dir=pending_dir,
                    sample_id=sample_id,
                )
            if pending_package is None:
                pending_package = self._load_valid_package(
                    pending_dir, sample_id=sample_id
                )
            if phase_durations_s is not None:
                phase_durations_s["current_package_validation"] = perf_counter() - started
        except Exception:
            _remove_pending_package(pending_dir)
            raise
        return pending_package

    def _load_valid_package(self, package_dir: Path, *, sample_id: str) -> SamplePackage:
        payload = load_sample_payload(package_dir)
        package = payload.package
        if package.sample_id != sample_id:
            raise ValueError(
                f"active package manifest sample_id {package.sample_id!r} "
                f"does not match requested sample id {sample_id!r}"
            )
        return package
