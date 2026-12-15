"""Typed export-input collection for the finalize gate.

Reads the section's :class:`AnnotationState` and the loader-side export
port into the :class:`ExportInputs` snapshot the export-blocker policy
classifies, together with the prepend/append blocker-entry extras the
section weaves through the report. Holds no Qt references; the section
injects the few section-owned issue probes (source-path, existing
package, transient edit, package-folder) as plain callables.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.numerics.units import is_valid_pixel_size_um
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure
from ciliascope_napari.shared.copy.main_mask_condition import main_mask_not_per_cilium
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoaderExportPort,
)
from ciliascope_napari.surfaces.annotate.save.export_policy import (
    BasalBodyIntegrityIssue,
    CiliumGeometryIssue,
    ExistingPackageValidity,
    ExportInputs,
    ImportedMaskStatus,
    NucleusObjectIssue,
    ParentLinkIntegrityIssue,
)
from ciliascope_napari.shared.ports.save_blockers import BlockerCategory, BlockerEntry
from ciliascope_napari.surfaces.annotate.save.integrity import (
    ExportIntegrityScanner,
)

# Legible, action-naming reasons the existing-package check surfaces to
# the user. Each names the corrective action so the SOURCE blocker line
# is self-explanatory; the raw fingerprint-reader or validator exception
# is recorded to the session log instead of being shown.
_EXISTING_PACKAGE_COLLISION = (
    "another image is already finalized under this sample ID; rename this "
    "image's sample ID (Load images tab)"
)
_EXISTING_PACKAGE_CURRENT_FINGERPRINT_UNREADABLE = (
    "this image's source files could not be read; reopen the image (Load images tab)"
)
_EXISTING_PACKAGE_INVALID = (
    "a damaged finalized image is already under this sample ID; delete or move "
    "its folder, then try again"
)
_EXISTING_PACKAGE_WRITTEN_BY_CILIAML = (
    "an image saved by CiliaML, the earlier name of CiliaSCOPE, is already under "
    "this sample ID, and CiliaSCOPE does not change what CiliaML wrote; move its "
    "folder out of this workspace, then try again"
)


def classify_existing_finalized_package(
    *,
    target_exists: bool,
    read_existing_fingerprint: Callable[[], str | None],
    current_source_matches_fingerprint: Callable[[str], bool],
    validate_package: Callable[[], None],
    logger: logging.Logger,
    validation_cache_is_current: Callable[[], bool] = lambda: False,
    ciliaml_package_replaceable: Callable[[], bool | None] = lambda: None,
) -> ExistingPackageValidity | None:
    """Classify a finalized package already sitting at the target slide/sample id.

    The finalize gate refuses to silently overwrite a finalized package
    when it belongs to a different image, when the active image's own
    fingerprint cannot be computed, or when the directory does not hold a
    valid finalized package. Each case maps to a legible, action-naming
    reason on a non-valid :class:`ExistingPackageValidity`; a match (or an
    absent package) returns ``None`` (no blocker).

    The callables isolate the disk I/O so the case logic is testable with
    no Qt or filesystem dependency. ``read_existing_fingerprint`` reads
    the on-disk manifest's source fingerprint without invoking the full
    validator (returning ``None`` when the lenient read found none).
    ``current_source_matches_fingerprint`` takes that stored fingerprint and
    reports whether the active image is the same source, the fingerprint of
    its source files computed now being equal to it; it may raise when the
    active image's source cannot be read at all. ``validate_package`` runs the full validator and
    raises on a malformed directory. ``validation_cache_is_current`` may skip
    that repeat validation only after the stored fingerprint matches the active
    source; its caller must invalidate the cache when any package file changes.
    ``ciliaml_package_replaceable`` is ``None`` when the package is not one
    CiliaML wrote; for one it did, which is not read, ``True`` when it may be
    replaced where it lies (a converted working folder: finalizing archives it
    and writes this version's package in its place) and ``False`` when not.
    Raw exception text from either callable is recorded to ``logger`` at
    warning level and never placed in the user-facing reason.
    """

    if not target_exists:
        return None
    replaceable = ciliaml_package_replaceable()
    if replaceable is not None:
        if replaceable:
            return None
        return ExistingPackageValidity(
            is_valid=False, reason=_EXISTING_PACKAGE_WRITTEN_BY_CILIAML
        )
    existing_fingerprint = read_existing_fingerprint()
    if existing_fingerprint is not None:
        try:
            matches_current_source = current_source_matches_fingerprint(existing_fingerprint)
        except Exception as exc:
            logger.warning(
                "existing-package check: current image fingerprint unreadable: %s",
                exc,
                exc_info=True,
            )
            return ExistingPackageValidity(
                is_valid=False,
                reason=_EXISTING_PACKAGE_CURRENT_FINGERPRINT_UNREADABLE,
            )
        if not matches_current_source:
            return ExistingPackageValidity(
                is_valid=False, reason=_EXISTING_PACKAGE_COLLISION
            )
        if validation_cache_is_current():
            return None
    try:
        validate_package()
    except Exception as exc:
        logger.warning(
            "existing-package check: directory is not a valid finalized package: %s",
            exc,
            exc_info=True,
        )
        return ExistingPackageValidity(
            is_valid=False, reason=_EXISTING_PACKAGE_INVALID
        )
    return None


@dataclass(frozen=True)
class ExportInputsPorts:
    """Named seams the collector reads beyond state and the loader port.

    The four issue probes stay section-owned because they reach the
    finalize controller (``target_package_dir``) and the working-copy
    coordinator; the collector reads them through these callables so it
    keeps no Qt or controller reference of its own.
    """

    state: AnnotationState
    sample_loader: SampleLoaderExportPort
    target_package_dir: Callable[[str, str], Path]
    source_paths_issue: Callable[[], str | None]
    existing_package_source_issue: Callable[[], ExistingPackageValidity | None]
    transient_finalization_issue: Callable[[], str | None]


class ExportInputsCollector:
    """Gather the section's state into a typed ExportInputs snapshot."""

    def __init__(self, ports: ExportInputsPorts) -> None:
        self._ports = ports
        self.scanner = ExportIntegrityScanner(ports.state)

    @property
    def state(self) -> AnnotationState:
        return self._ports.state

    @property
    def _sample_loader_export(self) -> SampleLoaderExportPort:
        return self._ports.sample_loader

    # Identity / calibration accessors ---------------------------------
    # The widgets themselves live on SampleLoaderSection. The accessors
    # below resolve current values for the export gate through the
    # injected export port without holding widget references.

    def current_sample_id(self) -> str:
        return self._sample_loader_export.current_sample_id()

    def current_sample_id_is_present(self) -> bool:
        return self._sample_loader_export.current_sample_id_is_present()

    def sample_id_package_folder_issue(self) -> str | None:
        if not self.current_sample_id_is_present():
            return None
        slide_id = self.current_slide_id_for_package_path()
        if not slide_id.strip():
            # The slide is optional: a blank slide does not name a
            # directory component, so there is no slide-directory name to
            # validate here. The package lands in a source-fingerprint
            # bucket that is validated at write time instead.
            return None
        try:
            self._ports.target_package_dir(slide_id, self.current_sample_id())
        except ValueError as exc:
            # The sample and slide ids are checked as folder names; that
            # refusal names the field and what is wrong with it.
            return refusal_or_failure("Naming the package folder", exc)
        return None

    def current_slide_id(self) -> str:
        return self._sample_loader_export.current_slide_id()

    def current_slide_id_for_package_path(self) -> str:
        return self.current_slide_id() or ""

    def current_experiment_id(self) -> str | None:
        return self._sample_loader_export.current_experiment_id()

    def current_annotator(self) -> str:
        return self._sample_loader_export.current_annotator()

    def current_pixel_size_um(self) -> float:
        return self._sample_loader_export.current_pixel_size_um()

    def current_pixel_size_um_exact(self) -> float | None:
        return self._sample_loader_export.current_pixel_size_um_exact()

    def current_pixel_size_um_source(self):
        return self._sample_loader_export.current_pixel_size_um_source()

    def resolved_pixel_size_um(self) -> float | None:
        """The pixel size the package will store, when it has a source and is valid.

        This is the full-precision value the export writes, not the spin box's
        rounded display, so the geometry judged here is the geometry measured
        from the package. ``None`` when the image has no pixel size yet.
        """

        if self.current_pixel_size_um_source() is None:
            return None
        value = self.current_pixel_size_um_exact()
        if value is None:
            return None
        value = float(value)
        return value if is_valid_pixel_size_um(value) else None

    def pixel_size_plausibility_unresolved(self) -> bool:
        return self._sample_loader_export.pixel_size_plausibility_unresolved()

    def pixel_size_plausibility_message(self) -> str | None:
        return self._sample_loader_export.pixel_size_plausibility_message()

    def current_microscope(self) -> str | None:
        return self._sample_loader_export.current_microscope()

    def current_protocol(self) -> str | None:
        return self._sample_loader_export.current_protocol()

    def current_cell_line(self) -> str | None:
        return self._sample_loader_export.current_cell_line()

    def current_acquisition_date(self) -> str | None:
        return self._sample_loader_export.current_acquisition_date()

    def current_cohort_metadata_slots(self) -> dict[str, MetadataSlot]:
        """Read structured cohort-metadata slots from the loader."""
        return self._sample_loader_export.cohort_metadata_export_slots()

    def current_top_level_metadata_slots(self) -> dict[str, MetadataSlot]:
        """Read structured top-level metadata slots from the loader."""
        return self._sample_loader_export.top_level_metadata_export_slots()

    def legacy_unattested_provenance_fields(self) -> tuple[str, ...]:
        return self._sample_loader_export.legacy_unattested_provenance_fields()

    # Integrity composition --------------------------------------------

    def cilium_ids_for_export(self, mask: np.ndarray | None = None) -> set[int]:
        return self.scanner.cilium_ids_for_export(mask)

    def collect_imported_mask_statuses(self) -> tuple[ImportedMaskStatus, ...]:
        """Return per-role imported-from-prediction status tuples.

        Walks the nucleus / cilium imported-from-prediction masks and
        the state's imported-source tokens.
        Explicitly imported pixels carry their own source token. Cilium
        pixels placed by a full-field run count as imports only when
        they are marked to persist across subsequent predictions.
        """

        records: list[ImportedMaskStatus] = []
        nucleus_imported = self.state.prediction.nucleus_imported_from_prediction_mask
        if nucleus_imported is not None and bool(np.any(np.asarray(nucleus_imported) != 0)):
            records.append(
                ImportedMaskStatus(
                    role="nucleus",
                    has_imported_pixels=True,
                    has_imported_prediction_source=(
                        self.state.prediction.imported_prediction_source_for(
                            "nucleus"
                        )
                        is not None
                    ),
                )
            )
        cilium_imported = self.state.prediction.cilium_imported_from_prediction_mask
        if (
            self.state.prediction.cilium_imported_from_prediction_preserves_on_rerun
            and cilium_imported is not None
            and bool(np.any(np.asarray(cilium_imported) != 0))
        ):
            records.append(
                ImportedMaskStatus(
                    role="cilium",
                    has_imported_pixels=True,
                    has_imported_prediction_source=(
                        self.state.prediction.imported_prediction_source_for(
                            "cilium"
                        )
                        is not None
                    ),
                )
            )
        return tuple(records)

    def collect_export_inputs(
        self,
    ) -> tuple[
        ExportInputs,
        tuple[BlockerEntry, ...],
        tuple[BlockerEntry, ...],
    ]:
        """Gather the section's state into a typed ExportInputs snapshot.

        Returns ``(inputs, prepend_extras, append_extras)``:
        ``prepend_extras`` ride between the policy's IDENTITY/SOURCE
        emit and the channel-roles emit (schema/primary-mask gate
        messages); ``append_extras`` ride after every policy emit
        (count summaries, transient-fit substitution, integrity
        findings). The caller weaves them through the report's blockers
        tuple in the order the section presents them.
        """

        package_folder_issue = self.sample_id_package_folder_issue()
        source_paths_issue = self._ports.source_paths_issue()
        # When the source paths themselves fail, the existing-package
        # check is not consulted (the fingerprint it compares is derived
        # from those same paths); the typed validity slot stays empty.
        existing_package_validity = (
            None if source_paths_issue is not None else self._ports.existing_package_source_issue()
        )
        transient_issue = self._ports.transient_finalization_issue()

        roles = self.state.channel_marker_ids
        # A channel deferred at load as a contested measurement channel is
        # excluded from the genuinely-unplaceable "assign N unassigned" gate
        # (the tool inferred an identity for it, just an untrustworthy one).
        # It instead rides the contested-acknowledgment gate below: it blocks
        # until the user either identifies it or marks it not measured.
        contested_unset = set(
            self._sample_loader_export.contested_unset_channel_indices()
        )
        acknowledged = set(
            self._sample_loader_export.acknowledged_unidentified_channel_indices()
        )
        channel_markers_assigned: tuple[bool, ...] = tuple(
            (r is not None) or (index in contested_unset) or (index in acknowledged)
            for index, r in enumerate(roles)
        )
        # A declaration of Not measured needs no inferred stain. Any inferred
        # measurement stain still awaiting a decision blocks Save separately.
        contested_channels_unacknowledged = len(contested_unset - acknowledged)
        # The "assign channel markers" gate fires when the marker tuple
        # is entirely absent; the per-channel "unassigned" gate fires
        # when the tuple has unfilled slots. Synthesize a single False
        # slot so the policy's per-channel gate emits the "assign N
        # unassigned" blocker, but only when the upstream schema/mask
        # presence is satisfied: while the schema or mask is missing, the
        # schema blocker is the sole primary and the channel-marker check
        # is not consulted.
        channel_markers_absent = self.state.channels is None and not roles
        gate_schema_missing = self.state.schema is None or self.state.layers.mask_layer is None
        if channel_markers_absent and not gate_schema_missing:
            channel_markers_assigned = (False,)
        channel_marker_conflict = (
            self.state.channels is None
            and self._sample_loader_export.has_role_conflict()
        )

        primary_schema_id = self.state.schema.schema_id if self.state.schema is not None else None
        primary_is_cilium = primary_schema_id == CILIUM_INSTANCE.schema_id
        schema_extras: list[BlockerEntry] = []
        if self.state.schema is None:
            schema_extras.append(
                BlockerEntry(
                    message="no cilium mask yet",
                    category=BlockerCategory.CILIUM_GEOMETRY,
                    target_tab=WorkflowTab.ANNOTATE,
                )
            )
        elif not primary_is_cilium:
            schema_extras.append(
                BlockerEntry(
                    message=f"the main mask {main_mask_not_per_cilium(primary_schema_id)}",
                    category=BlockerCategory.CILIUM_GEOMETRY,
                    target_tab=WorkflowTab.ANNOTATE,
                )
            )

        mask_extras: list[BlockerEntry] = []
        if self.state.layers.mask_layer is None:
            # Dedup with the schema_extras "no cilium mask yet"
            # message when both the schema and the layer are missing
            # because emitting both would inflate the status line with a
            # spurious "(+1 more)" counter naming the same gate twice.
            already_emitted = any(
                entry.message == "no cilium mask yet" for entry in schema_extras
            )
            if not already_emitted:
                mask_extras.append(
                    BlockerEntry(
                        message="no cilium mask yet",
                        category=BlockerCategory.CILIUM_GEOMETRY,
                        target_tab=WorkflowTab.ANNOTATE,
                    )
                )
            mask = None
            cilium_ids: set[int] = set()
        else:
            mask = np.asarray(self.state.layers.mask_layer.data)
            cilium_ids = self.scanner.cilium_ids_for_export(mask)
            # An empty cilium mask blocks finalize unless the annotator has
            # explicitly confirmed the field of view has no cilia: a
            # true-negative example is valid ground truth. The primary cilium
            # mask must still exist (the branch above keeps "no cilium primary
            # mask" a hard block); only the "exists but empty" case is
            # acknowledgeable, mirroring the contested-channel acknowledgment.
            if not cilium_ids and not getattr(self.state, "confirmed_no_cilia", False):
                mask_extras.append(
                    BlockerEntry(
                        message="cilium mask is empty: draw cilia or tick 'No cilia in this image'",
                        category=BlockerCategory.CILIUM_GEOMETRY,
                        target_tab=WorkflowTab.ANNOTATE,
                    )
                )

        nucleus_object_issues: tuple[NucleusObjectIssue, ...] = ()
        parent_link_integrity_issues: tuple[ParentLinkIntegrityIssue, ...] = ()
        basal_body_integrity_issues: tuple[BasalBodyIntegrityIssue, ...] = ()
        cilium_geometry_issues: tuple[CiliumGeometryIssue, ...] = ()
        extras_from_integrity: tuple[BlockerEntry, ...] = ()
        # Integrity and per-cilium gates only run once channel roles are
        # assigned, so the user sees the channel-role blocker before any
        # per-cilium geometry finding.
        if mask is not None and cilium_ids and roles and not channel_markers_absent:
            (
                nucleus_object_issues,
                parent_link_integrity_issues,
                basal_body_integrity_issues,
                extras_from_integrity,
            ) = self.scanner.integrity_findings(
                mask=mask,
                cilium_ids=cilium_ids,
                roles=roles,
            )
            geometry_pixel_size_um = self.resolved_pixel_size_um()
            # Which interior holes a centre line is traced across depends on
            # the pixel size, so geometry is judged once it is known; until
            # then the missing pixel size is the image's blocker.
            if primary_is_cilium and geometry_pixel_size_um is not None:
                cilium_geometry_issues = self.scanner.cilium_geometry_findings(
                    mask=mask,
                    cilium_ids=cilium_ids,
                    pixel_size_um=geometry_pixel_size_um,
                )
            # Basal-body annotation is optional: no basal record, or records
            # for some cilia only, never holds the image back.

        inputs = ExportInputs(
            sample_id=self.current_sample_id() or "",
            slide_id=self.current_slide_id_for_package_path(),
            annotator=self.current_annotator() or "",
            pixel_size_um=(
                self.current_pixel_size_um()
                if self.current_pixel_size_um_source() is not None
                else None
            ),
            pixel_size_conflict_unresolved=(
                self._sample_loader_export.pixel_size_conflict_unresolved()
            ),
            pixel_size_plausibility_unresolved=(
                self.pixel_size_plausibility_unresolved()
            ),
            pixel_size_plausibility_message=self.pixel_size_plausibility_message(),
            identity_provenance_issue=package_folder_issue,
            source_paths=tuple(self.state.identity.source_paths or ()),
            source_paths_issue=source_paths_issue,
            # The policy only tests whether a fingerprint is available; it
            # never records this value. A freshly loaded image has none yet
            # because finalization computes it from the source paths, so
            # while those paths are usable "pending" stands in for it.
            source_fingerprint=(
                self.state.identity.source_fingerprint
                or ("pending" if source_paths_issue is None else None)
            ),
            # The collision/invalid/unreadable existing-package finding is
            # not a fingerprint-missing condition; it rides the typed
            # existing-package slot and the source-fingerprint slot stays
            # reserved for a genuinely-missing fingerprint.
            source_fingerprint_issue=None,
            existing_finalized_package_validity=existing_package_validity,
            content_drift_detected=False,
            transient_input_active=transient_issue is not None,
            channel_markers_assigned=channel_markers_assigned,
            channel_marker_conflict=channel_marker_conflict,
            contested_channels_unacknowledged=contested_channels_unacknowledged,
            nucleus_object_issues=nucleus_object_issues,
            parent_links=(),
            parent_link_integrity_issues=parent_link_integrity_issues,
            basal_body_decisions=(),
            basal_body_integrity_issues=basal_body_integrity_issues,
            imported_masks=self.collect_imported_mask_statuses(),
            cilium_geometry_issues=cilium_geometry_issues,
            measurement_profile_path=None,
            measurement_profile_recognized=True,
            measurement_profile_required=False,
            legacy_unattested_provenance_fields=(self.legacy_unattested_provenance_fields()),
            batch_microscope=self.current_microscope() or "",
            batch_protocol=self.current_protocol() or "",
            batch_cell_line=self.current_cell_line() or "",
            batch_acquisition_date=self.current_acquisition_date() or "",
        )
        # transient_finalization_issue applies an inline substitution
        # ("saving a working copy" → "finalizing this FOV") that the
        # policy's static message does not reproduce; surface the
        # section-derived line verbatim instead of the generic one.
        transient_extras: list[BlockerEntry] = []
        if transient_issue is not None:
            transient_extras.append(
                BlockerEntry(
                    message=transient_issue,
                    category=BlockerCategory.IDENTITY,
                    target_tab=WorkflowTab.ANNOTATE,
                )
            )
        # The classifier's plain transient-edit message is not the one
        # the section shows; remove it from inputs and emit the
        # substituted form via extras above.
        if transient_issue is not None:
            inputs = ExportInputs(
                **{
                    name: getattr(inputs, name)
                    for name in inputs.__dataclass_fields__
                    if name != "transient_input_active"
                },
                transient_input_active=False,
            )
        # Prepend extras ride between the policy's IDENTITY/SOURCE emit and
        # CHANNEL_ROLES. Transient edit goes first, ahead of the schema and
        # mask gates, so an annotator with an active edit open reads that as
        # the primary status-line entry even when a downstream gate also
        # fires. Schema and mask presence follow.
        prepend_extras = tuple(transient_extras) + tuple(schema_extras) + tuple(mask_extras)
        # Append extras ride after every policy emit: the integrity
        # findings whose category route is already on their entries.
        append_extras = tuple(extras_from_integrity)
        return (
            inputs,
            prepend_extras,
            append_extras,
        )
