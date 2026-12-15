"""Finalize-gate cascade and package-write orchestration.

Routes the export gate cascade (the typed-error block, the soft
"are all gates satisfied" check, the per-issue raise ladder, and the
finalize / replace seam) through one plain-object controller that
composes :class:`SamplePackageExporter` (the package writer). The
section keeps the Qt entry point (``finalize_sample_package``) and the
confirm-dialog default; everything the controller needs from the
section arrives through the frozen :class:`FinalizeControllerPorts`
callables, so the cascade runs without a Qt reference of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.finalization.sample_finalization import (
    FinalizeDestination,
    FinalizePolicy,
    FinalizeRequest,
    FinalizeResult,
    detach_package_input_for_finalize,
)
from ciliascope.io.package.naming import package_bucket_dir_name
from ciliascope.io.workspace.persistence_identity import ActionToken, PersistenceKey
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationSnapshot,
    detach_snapshot_for_memory,
)
from ciliascope.io.package.assembly import (
    SectionState,
    assemble_export_input,
)
from ciliascope.io.package.export import SamplePackageExporter
from ciliascope_napari.surfaces.annotate.save.export_policy import (
    ExistingPackageValidity,
)
from ciliascope_napari.surfaces.annotate.save.export_presentation import (
    finalize_declined_status,
)
from ciliascope.preferences.annotator_copy import annotator_identity_problem

_SAMPLE_ID_REQUIRED_MESSAGE = "Sample ID is required."


class FinalizeDeclined(RuntimeError):
    """Finalize stopped before anything was written, as an expected outcome.

    Not a failure: the Save section shows ``status`` as it is, and the
    working copy, which was not written, is not reported as failing.
    """

    status: str = ""


class PackageAlreadyCurrent(FinalizeDeclined):
    """The finalized package on disk already matches the image as it is."""

    status = "Already finalized."

    def __init__(self) -> None:
        super().__init__("package current")


class FinalizeRefused(FinalizeDeclined, ValueError):
    """Finalize stopped on a check the image does not pass yet.

    ``str()`` is the blocker as the Save section lists it; ``status`` is the
    sentence the Save section shows: what stands in the way and where it is
    resolved, never a pointer to the session log. A ``ValueError`` too, so
    a programmatic caller that refuses invalid input refuses this.
    """

    def __init__(self, blocker: str) -> None:
        super().__init__(blocker)
        self.status = finalize_declined_status(blocker)


class ReplacementCancelled(FinalizeDeclined):
    """The person declined to replace the finalized package on disk.

    Nothing is said: the person has just answered No, and the section goes
    back to how it stood before Update was pressed.
    """

    status = ""

    def __init__(self) -> None:
        super().__init__("replacement cancelled")


@dataclass(frozen=True)
class FinalizeControllerPorts:
    """Named seams the finalize cascade reads from the section.

    The probes the soft gate consults (sample-id presence, identity,
    package-folder, source-paths, existing-package, blocked-export) and
    the finalize/replace seam (fingerprint, target-existence,
    package-current, replacement preview + confirm, section-state build)
    arrive as plain callables. ``confirm_replace`` is the confirmation
    dialog the section owns; the controller never raises a dialog itself.
    """

    # The package exporter is asked for at each use. The section replaces
    # its exporter when the workspace or the Packages folder is changed in
    # Settings, and a copy held from the start would go on writing packages
    # into the folder the dock started on.
    controller: Callable[[], SamplePackageExporter]
    workspace_root_provider: Callable[[], object]
    force_reclassify: Callable[[], None]
    # Typed-error gate inputs.
    current_annotator: Callable[[], str]
    has_unresolved_unassigned_channels: Callable[[], bool]
    pixel_size_conflict_unresolved: Callable[[], bool]
    # Soft gate + per-issue ladder.
    all_gates_pass: Callable[[], bool]
    current_sample_id_is_present: Callable[[], bool]
    identity_issue: Callable[[], str | None]
    sample_id_package_folder_issue: Callable[[], str | None]
    source_paths_issue: Callable[[], str | None]
    existing_package_source_issue: Callable[[], ExistingPackageValidity | None]
    blocked_export_issue: Callable[[], str | None]
    # Finalize / replace seam.
    source_fingerprint_for_finalization: Callable[[], str]
    target_package_exists: Callable[[], bool]
    package_is_current: Callable[[], bool]
    replacement_preview: Callable[[], object]
    confirm_replace: Callable[[object], bool]
    current_pixel_size_um_exact: Callable[[], float | None]
    build_section_state: Callable[..., SectionState]
    current_sample_id: Callable[[], str]
    current_slide_id: Callable[[], str]
    pre_finalize_snapshot_provider: Callable[[], WorkingAnnotationSnapshot] | None
    # The state of the image a snapshot taken now is of, which names the
    # snapshot to the working copy's store (see RecoveryStore.write_autosave).
    current_persistence_key: Callable[[], PersistenceKey]
    execute_request: Callable[[FinalizeRequest], FinalizeResult]
    on_succeeded: Callable[[FinalizeResult], None]


class AnnotationExportFinalizeController:
    """Sequence the finalize gate and write the finalized package."""

    def __init__(self, ports: FinalizeControllerPorts) -> None:
        self._ports = ports

    @property
    def controller(self) -> SamplePackageExporter:
        return self._ports.controller()

    def typed_export_block(self) -> CiliaScopeError | None:
        """Return a typed-error block when one of the named conditions fires.

        The Save for training's completeness label paints a soft "what's
        missing" rendering through :meth:`export`'s soft gate; this
        method surfaces the conditions that warrant a typed
        ``CiliaScopeError`` so a programmatic caller of :meth:`export`
        receives a stable contract code rather than a generic message.
        """

        annotator = self._ports.current_annotator()
        annotator_problem = annotator_identity_problem(annotator)
        if annotator_problem is not None:
            return CiliaScopeError(
                code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
                message=annotator_problem,
                context={"annotator": annotator},
            )
        if self._ports.has_unresolved_unassigned_channels():
            return CiliaScopeError(
                code=CiliaScopeErrorCode.UNASSIGNED_CHANNEL_BLOCKED_EXPORT,
                message="Assign a stain to every channel on the Load images tab.",
                context={},
            )
        # ``pixel_size_conflict_unresolved`` is set when the
        # dispatcher raised ``PIXEL_SIZE_CONFLICT`` on the current
        # load and the user dismissed the resolution dialog without
        # picking a value. The dispatcher's ``_ProbeVerdict`` literal
        # has no "conflict" member; the conflict case raises rather
        # than returning a verdict, so the gate cannot read the
        # unresolved state off ``pixel_size_probe_result.verdict``.
        # The flag is the producer for this typed block.
        conflict_unresolved = self._ports.pixel_size_conflict_unresolved()
        if conflict_unresolved:
            return CiliaScopeError(
                code=CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT,
                message="Pick the pixel size on the Load images tab.",
                context={},
            )
        return None

    def prepare_request(
        self,
        *,
        key: PersistenceKey,
        action_token: ActionToken,
        snapshot: WorkingAnnotationSnapshot,
        waiting_duration_s: float = 0.0,
        section_state: SectionState | None = None,
        reclassify: bool = True,
        derive_annotations_from_snapshot: bool = True,
    ) -> FinalizeRequest:
        """Capture the complete immutable finalization request on the UI thread.

        The replacement path raises :class:`PackageAlreadyCurrent` when
        the target package already matches the active export, and
        :class:`ReplacementCancelled` when the annotator dismisses the
        replace-confirmation dialog. Both are :class:`FinalizeDeclined`:
        the Save section shows their status and reports no failure.
        """

        ports = self._ports
        self._validate_gates(reclassify=reclassify)
        source_fingerprint = ports.source_fingerprint_for_finalization()
        replace_existing = ports.target_package_exists()
        replacement_preview = None
        if replace_existing:
            if ports.package_is_current():
                raise PackageAlreadyCurrent()
            replacement_preview = ports.replacement_preview()
            if not ports.confirm_replace(replacement_preview):
                raise ReplacementCancelled()
        # The schema gate above guarantees state.schema is set: an
        # export without an explicit schema choice would corrupt the
        # provenance record for every downstream training job.
        pixel_size_exact = ports.current_pixel_size_um_exact()
        assert pixel_size_exact is not None  # gated above
        if section_state is None:
            section_state = ports.build_section_state(
                pixel_size_exact=pixel_size_exact,
                source_fingerprint=source_fingerprint,
            )
        package_input = detach_package_input_for_finalize(
            assemble_export_input(section_state),
            snapshot,
            derive_annotations_from_snapshot=derive_annotations_from_snapshot,
        )
        target_package_dir = self.controller.target_package_dir(
            package_input.slide_id,
            package_input.sample_id,
        )
        if not package_input.slide_id:
            target_package_dir = (
                self.controller.export_root
                / package_bucket_dir_name(None, package_input.source_fingerprint)
                / target_package_dir.name
            )
        return FinalizeRequest(
            key=key,
            action_token=action_token,
            snapshot=snapshot,
            package_input=package_input,
            destination=FinalizeDestination(
                workspace_root=Path(ports.workspace_root_provider()),
                target_package_dir=target_package_dir,
                replacement_archive_dir=(
                    replacement_preview.archive_entry_dir
                    if replacement_preview is not None
                    else None
                ),
                replacement_timestamp=(
                    replacement_preview.replacement_timestamp
                    if replacement_preview is not None
                    else None
                ),
                replace_existing=replace_existing,
            ),
            policy=FinalizePolicy(
                finalized_by=ports.current_annotator(),
                finalized_at_utc=datetime.now(UTC).isoformat(),
            ),
            waiting_duration_s=waiting_duration_s,
        )

    def _validate_gates(self, *, reclassify: bool) -> None:
        ports = self._ports
        # Force a synchronous re-classification before consulting the
        # gate. The textChanged debouncer on the loader form runs
        # ``refresh_enabled`` ~150 ms after the last keystroke; an
        # annotator who edits a placeholder identity and clicks
        # Finalize inside that window would otherwise read the
        # pre-edit cached report and either over-refuse or
        # over-accept. Stop the timer and re-classify so the gate
        # consults the report for the state the user just typed.
        if reclassify:
            ports.force_reclassify()
        typed_block = self.typed_export_block()
        if typed_block is not None:
            raise typed_block
        if not ports.all_gates_pass():
            if not ports.current_sample_id_is_present():
                raise FinalizeRefused(_SAMPLE_ID_REQUIRED_MESSAGE)
            identity_issue = ports.identity_issue()
            if identity_issue is not None:
                raise FinalizeRefused(identity_issue)
            existing_package_validity = ports.existing_package_source_issue()
            for issue in (
                ports.sample_id_package_folder_issue(),
                ports.source_paths_issue(),
                (
                    existing_package_validity.reason
                    if existing_package_validity is not None
                    and not existing_package_validity.is_valid
                    else None
                ),
                ports.blocked_export_issue(),
            ):
                if issue is not None:
                    raise FinalizeRefused(issue)
            raise FinalizeRefused("the checks listed under Save for training are not all met")

    def export(self) -> SamplePackage:
        """Synchronously finalize for programmatic callers and tests."""

        ports = self._ports
        self._validate_gates(reclassify=True)
        if ports.pre_finalize_snapshot_provider is None:
            raise RuntimeError("Pre-finalize snapshot provider is required for Finalize.")
        snapshot = detach_snapshot_for_memory(ports.pre_finalize_snapshot_provider())
        request = self.prepare_request(
            key=ports.current_persistence_key(),
            action_token=ActionToken(0, 0, "finalize"),
            snapshot=snapshot,
            derive_annotations_from_snapshot=False,
            reclassify=False,
        )
        result = ports.execute_request(request)
        ports.on_succeeded(result)
        return result.package
