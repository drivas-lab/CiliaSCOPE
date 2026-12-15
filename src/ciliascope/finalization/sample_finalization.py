"""Immutable request and result contracts for headless sample finalization."""

from __future__ import annotations

import copy
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ciliascope.contracts.sample_package import DerivedMetadataEntry, SamplePackage
from ciliascope.io.workspace.persistence_identity import ActionToken, PersistenceKey
from ciliascope.io.package.assembly import (
    SamplePackageInput,
    align_imported_mask_to_target_shape,
)
from ciliascope.io.package.export import (
    SamplePackageExporter,
    FinalizePendingResult,
    _same_transaction_finalize_pending_result,
)
from ciliascope.io.package.reader import (
    manifest_sha256,
    package_fingerprint_from_components,
)
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationSnapshot,
    archive_current_working_annotation_snapshot,
    snapshot_pre_finalize,
    working_key_for_source,
)

if TYPE_CHECKING:
    from ciliascope.io.package.finalization_records import VerifiedSamplePackage

_LOG = logging.getLogger(__name__)


def _failure_reason(error: BaseException) -> str:
    """``" (<file>: <what the system said>)"`` for a file-system error, else ``""``.

    The steps after promotion (the ledger line, the archive of the working
    copy) report a failure as a warning beside a package that was saved. A
    person is told which file the system refused and its reason; any other
    error's text names internal types and goes to the log only.
    """

    if isinstance(error, OSError):
        name = Path(error.filename).name if error.filename else "a workspace file"
        return f" ({name}: {error.strerror or 'the system refused it'})"
    return ""


class _FinalizeRecoveryTransaction(Protocol):
    def prepare_snapshot(
        self,
        request: FinalizeRequest,
        phase_durations_s: dict[str, float],
    ) -> None: ...

    def prepare_pending_package(
        self,
        pending_package_dir: Path,
        *,
        final_package_dir: Path,
        finalization_block: Mapping[str, object],
        verified_package: VerifiedSamplePackage,
        package_fingerprint: str,
    ) -> None: ...

    def commit_promoted_package(
        self,
        final_package_dir: Path,
        *,
        package_fingerprint: str,
    ) -> None: ...


@dataclass(frozen=True)
class FinalizeDestination:
    workspace_root: Path
    target_package_dir: Path
    replacement_archive_dir: Path | None
    replacement_timestamp: datetime | None
    replace_existing: bool


@dataclass(frozen=True)
class FinalizePolicy:
    finalized_by: str
    finalized_at_utc: str


@dataclass(frozen=True)
class FinalizeRequest:
    key: PersistenceKey
    action_token: ActionToken
    snapshot: WorkingAnnotationSnapshot
    package_input: SamplePackageInput
    destination: FinalizeDestination
    policy: FinalizePolicy
    waiting_duration_s: float = 0.0


@dataclass(frozen=True)
class FinalizeResult:
    key: PersistenceKey
    action_token: ActionToken
    package_path: Path
    package: SamplePackage
    package_fingerprint: str
    ledger_recorded: bool
    working_snapshot_archived: bool
    warnings: tuple[str, ...]
    phase_durations_s: Mapping[str, float]


class FinalizePhaseError(RuntimeError):
    """Report the named finalization phase that failed."""

    def __init__(self, phase: str, cause: Exception) -> None:
        self.phase = phase
        super().__init__(f"{phase} failed: {cause}")


def _first_incomplete_phase(
    timings: Mapping[str, float], phases: tuple[str, ...]
) -> str:
    for phase in phases:
        if phase not in timings:
            return phase
    return phases[-1]


def assert_finalize_worker_owned(value: object) -> None:
    """Reject Qt objects before an immutable request crosses a worker boundary."""

    seen: set[int] = set()

    def visit(item: object, path: str) -> None:
        identity = id(item)
        if identity in seen:
            return
        seen.add(identity)
        if any(base.__name__ == "QObject" for base in type(item).__mro__):
            raise TypeError(f"finalize worker request contains QObject at {path}")
        if isinstance(item, np.ndarray):
            if item.flags.writeable:
                raise ValueError(
                    f"finalize worker request contains writable array at {path}"
                )
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(key, f"{path}.key")
                visit(child, f"{path}[{key!r}]")
            return
        if isinstance(item, (tuple, list, set, frozenset)):
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]")
            return
        if is_dataclass(item):
            for descriptor in fields(item):
                visit(getattr(item, descriptor.name), f"{path}.{descriptor.name}")

    visit(value, "request")


def detach_package_input_for_finalize(
    package_input: SamplePackageInput,
    snapshot: WorkingAnnotationSnapshot,
    *,
    derive_annotations_from_snapshot: bool = True,
) -> SamplePackageInput:
    """Detach export metadata while reusing the durable image and mask buffers."""

    def freeze(value: object, seen: set[int]) -> None:
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
            return
        if isinstance(value, Mapping):
            for key, child in value.items():
                freeze(key, seen)
                freeze(child, seen)
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for child in value:
                freeze(child, seen)
            return
        if is_dataclass(value):
            for descriptor in fields(value):
                freeze(getattr(value, descriptor.name), seen)

    detached = (
        package_input
        if derive_annotations_from_snapshot
        else copy.deepcopy(package_input)
    )
    image = snapshot.image
    mask = snapshot.cilium_mask
    if image is not None and tuple(image.shape) == tuple(package_input.image.shape):
        detached = replace(detached, image=image)
    if mask is not None and tuple(mask.shape) == tuple(package_input.mask.shape):
        detached = replace(detached, mask=mask)

    if not derive_annotations_from_snapshot:
        freeze(detached, set())
        return detached

    companion_masks = dict(detached.companion_masks or {})
    exact_companions: dict[str, np.ndarray | None] = {
        "nucleus": snapshot.nucleus_mask,
        "nucleus_predicted": snapshot.predicted_nucleus_mask,
        "cilium_predicted": snapshot.predicted_cilium_mask,
    }
    imported_nucleus = snapshot.imported_nucleus_masks.get("from_prediction")
    if imported_nucleus is not None and snapshot.nucleus_mask is not None:
        exact_companions["nucleus_imported_from_prediction"] = (
            align_imported_mask_to_target_shape(
                imported_mask=imported_nucleus,
                current_mask=snapshot.nucleus_mask,
            )
        )
    imported_cilium = snapshot.imported_cilium_masks.get("from_prediction")
    if imported_cilium is not None and snapshot.cilium_mask is not None:
        exact_companions["cilium_imported_from_prediction"] = (
            align_imported_mask_to_target_shape(
                imported_mask=imported_cilium,
                current_mask=snapshot.cilium_mask,
            )
        )
    for role_id, exact_mask in exact_companions.items():
        if exact_mask is None or role_id not in companion_masks:
            continue
        _old_mask, schema_id = companion_masks[role_id]
        companion_masks[role_id] = (exact_mask, schema_id)

    allowed_link_ids = {link.cilium_id for link in detached.parent_links}
    allowed_basal_ids = {
        annotation.cilium_id for annotation in detached.basal_body_annotations
    }
    exact_cilium_masks = {
        int(object_id): bbox_mask
        for object_id, bbox_mask in snapshot.cilium_object_masks.items()
    }
    exact_nucleus_masks = {
        int(object_id): bbox_mask
        for object_id, bbox_mask in snapshot.nucleus_object_masks.items()
    }
    detached = replace(
        detached,
        sample_id=snapshot.sample_id,
        slide_id=snapshot.slide_id or "",
        source_fingerprint=snapshot.source_fingerprint,
        companion_masks=companion_masks or None,
        parent_links=tuple(
            link for link in snapshot.parent_links if link.cilium_id in allowed_link_ids
        ),
        basal_body_annotations=tuple(
            annotation
            for annotation in snapshot.basal_body_annotations
            if annotation.cilium_id in allowed_basal_ids
        ),
        cilium_objects=tuple(snapshot.cilium_objects),  # type: ignore[arg-type]
        cilium_object_masks=exact_cilium_masks or None,
        nucleus_objects=tuple(snapshot.nucleus_objects),  # type: ignore[arg-type]
        nucleus_object_masks=exact_nucleus_masks or None,
        prediction_source_model_ids=dict(snapshot.prediction_source_model_ids) or None,
        prediction_source_model_identities=(
            dict(snapshot.prediction_source_model_identities) or None
        ),
        nucleus_instance_provenance=(
            tuple(snapshot.nucleus_instance_provenance) or None
        ),
        confirmed_no_cilia=snapshot.confirmed_no_cilia,
        confirmed_no_nuclei=snapshot.confirmed_no_nuclei,
        cilium_length_bounds=snapshot.cilium_length_bounds,
        cilium_length_bounds_objects_edited_by_hand=(
            snapshot.cilium_length_bounds_objects_edited_by_hand
        ),
        carried_marker_entries=tuple(snapshot.marker_entries),
        source_lab=snapshot.source_lab,
    )

    freeze(detached, set())
    return detached


def _derived_split_metadata_block(
    package_input: SamplePackageInput,
) -> dict[str, DerivedMetadataEntry]:
    """Derive the package's ``derived_metadata`` block from ``package_input.sample_id``
    and its recorded metadata slots without altering recorded fields.

    Returns an empty mapping when no sample-id recipe matches.
    """

    from ciliascope.finalization.split_metadata_block import build_derived_metadata_block

    merged_slots = {
        **package_input.top_level_metadata_slots,
        **package_input.cohort_metadata_slots,
    }
    recorded: dict[str, object] = {
        "slide_id": package_input.slide_id,
        "experiment_id": package_input.experiment_id,
    }
    for name, slot in merged_slots.items():
        recorded.setdefault(name, slot.value)
    block, _ = build_derived_metadata_block(package_input.sample_id, recorded)
    return block


def execute_finalize_request(
    request: FinalizeRequest,
    *,
    recovery_transaction: _FinalizeRecoveryTransaction | None = None,
) -> FinalizeResult:
    """Execute one immutable finalization transaction without Qt state.

    A working folder that is CiliaML's as a whole is refused before the
    snapshot and the package are written: finalizing adds to its ledger and
    its audit log.
    """

    from ciliascope.finalization.finalized_packages import (
        write_finalization_block_with_verified_package,
    )
    from ciliascope.io.workspace.ciliaml_workspace import (
        refuse_writing_into_ciliaml_workspace,
    )
    from ciliascope.io.workspace.ledger import append_ledger_event

    assert_finalize_worker_owned(request)
    refuse_writing_into_ciliaml_workspace(request.destination.workspace_root)
    timings: dict[str, float] = {}
    warnings: list[str] = []

    timings["waiting_for_named_generation"] = request.waiting_duration_s
    recovery_phases = (
        "recovery_write",
        "recovery_readback_and_flush",
        "recovery_promotion",
    )
    try:
        if recovery_transaction is None:
            snapshot_pre_finalize(
                request.destination.workspace_root,
                request.snapshot,
                transaction_id=uuid.uuid4().hex,
                phase_durations_s=timings,
            )
        else:
            recovery_transaction.prepare_snapshot(request, timings)
    except Exception as exc:
        phase = _first_incomplete_phase(timings, recovery_phases)
        raise FinalizePhaseError(phase, exc) from exc

    package_input = request.package_input
    target = request.destination.target_package_dir
    # Both path schemes have one identity bucket between export_root and the
    # sample directory: slide id for identified slides, source-fingerprint
    # prefix for slide-less samples.
    export_root = target.parent.parent
    controller = SamplePackageExporter(export_root=export_root)
    verified_for_result = None
    final_manifest_digest = None

    def finalize_pending(package_dir: Path) -> FinalizePendingResult:
        nonlocal final_manifest_digest, verified_for_result
        block, verified = write_finalization_block_with_verified_package(
            package_dir,
            finalized_by=request.policy.finalized_by,
            source_fingerprint=package_input.source_fingerprint,
            working_key=working_key_for_source(package_input.source_fingerprint),
            finalized_at=request.policy.finalized_at_utc,
        )
        verified_for_result = verified
        final_manifest_digest = manifest_sha256(package_dir)
        pending_package_fingerprint = package_fingerprint_from_components(
            manifest_digest=final_manifest_digest,
            payload_fingerprint=verified.payload_fingerprint,
        )
        if recovery_transaction is not None:
            recovery_transaction.prepare_pending_package(
                package_dir,
                final_package_dir=request.destination.target_package_dir,
                finalization_block=block,
                verified_package=verified,
                package_fingerprint=pending_package_fingerprint,
            )
        return _same_transaction_finalize_pending_result(
            block=block,
            verified_package=verified,
        )

    package_phases = (
        "package_materialization",
        "current_package_validation",
        "package_promotion",
    )
    try:
        package = controller.export_sample(
            **package_input.as_export_kwargs(),
            derived_metadata=_derived_split_metadata_block(package_input),
            replace_existing=request.destination.replace_existing,
            replacement_archive_entry=request.destination.replacement_archive_dir,
            replacement_timestamp=request.destination.replacement_timestamp,
            finalize_pending=finalize_pending,
            phase_durations_s=timings,
        )
    except Exception as exc:
        phase = _first_incomplete_phase(timings, package_phases)
        raise FinalizePhaseError(phase, exc) from exc
    if package.root_dir != target:
        cause = RuntimeError(
            f"finalize destination mismatch: expected {target}, wrote {package.root_dir}"
        )
        raise FinalizePhaseError("package_promotion", cause) from cause
    if verified_for_result is None or final_manifest_digest is None:
        cause = RuntimeError("finalization completed without verified package digests")
        raise FinalizePhaseError("current_package_validation", cause) from cause
    package_fingerprint = package_fingerprint_from_components(
        manifest_digest=final_manifest_digest,
        payload_fingerprint=verified_for_result.payload_fingerprint,
    )
    if recovery_transaction is not None:
        recovery_transaction.commit_promoted_package(
            package.root_dir,
            package_fingerprint=package_fingerprint,
        )

    started = perf_counter()
    ledger_recorded = True
    try:
        append_ledger_event(
            request.destination.workspace_root,
            sample_id=package.sample_id,
            slide_id=package.slide_id or None,
            source_fingerprint=package.source_fingerprint,
            event="finalize",
            finalized_at=request.policy.finalized_at_utc,
        )
    except Exception as exc:  # the verified package remains valid
        ledger_recorded = False
        _LOG.warning("finalize: workspace ledger not updated", exc_info=exc)
        warnings.append(
            "the workspace ledger does not record it" + _failure_reason(exc)
        )
    timings["ledger_promotion"] = perf_counter() - started

    started = perf_counter()
    working_snapshot_archived = True
    if recovery_transaction is None:
        try:
            archived = archive_current_working_annotation_snapshot(
                request.destination.workspace_root,
                working_key=working_key_for_source(package.source_fingerprint),
                finalized_at=datetime.fromisoformat(request.policy.finalized_at_utc),
            )
            if archived is None:
                working_snapshot_archived = False
                warnings.append(
                    "its saved draft was not archived: the image has no saved draft"
                )
        except Exception as exc:  # package and pre-finalize recovery are durable
            working_snapshot_archived = False
            _LOG.warning("finalize: checkpoint not archived", exc_info=exc)
            warnings.append("its saved draft was not archived" + _failure_reason(exc))
    timings["working_snapshot_archive"] = perf_counter() - started

    return FinalizeResult(
        key=request.key,
        action_token=request.action_token,
        package_path=package.root_dir,
        package=package,
        package_fingerprint=package_fingerprint,
        ledger_recorded=ledger_recorded,
        working_snapshot_archived=working_snapshot_archived,
        warnings=tuple(warnings),
        phase_durations_s=MappingProxyType(dict(timings)),
    )


__all__ = [
    "FinalizeDestination",
    "FinalizePhaseError",
    "FinalizePolicy",
    "FinalizeRequest",
    "FinalizeResult",
    "assert_finalize_worker_owned",
    "detach_package_input_for_finalize",
    "execute_finalize_request",
]
