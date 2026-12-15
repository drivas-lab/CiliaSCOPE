"""Batch operations over registered sample packages."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import yaml

from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.errors import CiliaScopeError, InputRefusal, os_error_in_words
from ciliascope.contracts.provenance import is_placeholder_provenance_text
from ciliascope.contracts.sample_package import (
    SampleAnnotationStatus,
    SamplePackage,
)
from ciliascope.contracts.sample_package_refusal import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
)
from ciliascope.io.package.inventory import manifest_carries_finalization_record
from ciliascope.io.package.manifest_rewrite import rewrite_package_manifest
from ciliascope.io.package.reader import load_sample_package
from ciliascope.io.workspace.ciliaml_workspace import (
    CiliaMLWriteRefused,
    refuse_writing_into_ciliaml_package,
)
from ciliascope.io.workspace.durable_fs import DurabilityCapabilityError

_LOG = logging.getLogger(__name__)

ConfirmCallback = Callable[[str], bool]
BatchCallback = Callable[[tuple[Path, ...]], "BatchOpResult | tuple[str, ...] | None"]

_BATCH_HISTORY_SECTION_ID = "cohort_batch"
# Direct failures without an explanatory message to the detailed log.
_DETAILS_IN_THE_LOG = (
    "details are in the session log, which Reveal session log in Settings opens"
)


class _WorkspaceHistory(Protocol):
    def register(self, section_id: str, **kwargs) -> None: ...

    def record(self, section_id: str, *, token: object | None = None) -> None: ...


@dataclass(frozen=True)
class BatchOpResult:
    """Outcome of one batch operation.

    Attributes
    ----------
    changed_sample_ids : tuple[str, ...]
        Samples whose manifests were written or whose callback reported completion.
    message : str
        Human-readable outcome or refusal.
    failed : bool
        True for mutation read or write failures, undo failures or callback
        exceptions. Refusals and a read-back failure after a completed callback leave
        this false.
    """

    changed_sample_ids: tuple[str, ...] = ()
    message: str = ""
    failed: bool = False


class BatchOpsDispatcher:
    """Confirm batch operations and keep undo snapshots for manifest edits.

    Parameters
    ----------
    confirm : ConfirmCallback
        Ask whether to proceed with the described operation.
    inference_runner : BatchCallback | None
        Optional inference callback on the selected paths.
    export_runner : BatchCallback | None
        Optional finalized-package export callback.
    workspace_history : _WorkspaceHistory | None
        Optional history that registers undo and records successful writes.

    Notes
    -----
    A finalized package or one written by CiliaML blocks the whole manifest edit. Read
    all selected packages before writing any. Save the earlier state of every
    successful write even if a later write fails. Callbacks control their own
    eligibility and output.
    """

    def __init__(
        self,
        *,
        confirm: ConfirmCallback,
        inference_runner: BatchCallback | None = None,
        export_runner: BatchCallback | None = None,
        workspace_history: _WorkspaceHistory | None = None,
    ) -> None:
        self._confirm = confirm
        self._inference_runner = inference_runner
        self._export_runner = export_runner
        self._undo_stack: list[tuple[tuple[Path, dict[str, object]], ...]] = []
        self._workspace_history = workspace_history
        if workspace_history is not None:
            workspace_history.register(
                _BATCH_HISTORY_SECTION_ID,
                undo_fn=self.undo,
                can_undo_fn=self.can_undo,
            )

    def can_undo(self) -> bool:
        """Return ``True`` when the undo stack holds snapshots from a prior edit or an
        interrupted undo.
        """
        return bool(self._undo_stack)

    @property
    def inference_available(self) -> bool:
        """Whether an inference callback is installed."""
        return self._inference_runner is not None

    @property
    def export_available(self) -> bool:
        """Whether an export callback is installed."""
        return self._export_runner is not None

    def undo(self) -> BatchOpResult:
        """Restore manifests from the most recent batch edit snapshot.

        Leaves all manifests unchanged on snapshot parse errors, and re-queues the
        failed and remaining snapshots for retry on a write error.
        """

        if not self._undo_stack:
            return BatchOpResult(message="No batch operation to undo.")
        snapshots = self._undo_stack.pop()
        earlier: list[tuple[Path, SamplePackage]] = []
        for package_dir, payload in snapshots:
            try:
                earlier.append(
                    (package_dir, SamplePackage.from_dict(payload, root_dir=package_dir))
                )
            except SAMPLE_PACKAGE_LOAD_ERRORS as err:
                _LOG.warning("undo could not read back %s", package_dir, exc_info=err)
                self._undo_stack.append(snapshots)
                return BatchOpResult(
                    message=f"Undo changed nothing. {_unreadable(err, package_dir)}",
                    failed=True,
                )
        sample_ids: list[str] = []
        for index, (package_dir, package) in enumerate(earlier):
            try:
                rewrite_package_manifest(package, package_dir)
            except Exception as err:
                _LOG.warning("undo could not write %s", package_dir, exc_info=err)
                self._undo_stack.append(tuple(snapshots[index:]))
                not_put_back = len(earlier) - len(sample_ids) - 1
                return BatchOpResult(
                    changed_sample_ids=tuple(sample_ids),
                    message=(
                        f"Undo put back {len(sample_ids)} of {len(earlier)} sample packages "
                        f"and could not write sample {package.sample_id} "
                        f"({_why_not_written(err)}), so it and the {not_put_back} after it "
                        "are as the batch operation left them; undo again to put them back."
                    ),
                    failed=True,
                )
            sample_ids.append(package.sample_id)
        return BatchOpResult(
            changed_sample_ids=tuple(sample_ids),
            message=f"Reverted {len(sample_ids)} sample packages.",
        )

    def assign_annotator(
        self,
        package_dirs: Iterable[str | Path],
        *,
        annotator: str,
    ) -> BatchOpResult:
        """Confirm and replace ``annotator`` in selected package manifests, refusing
        blank or placeholder names.
        """
        annotator = annotator.strip()
        if not annotator:
            return BatchOpResult(message="Annotator is required.")
        if is_placeholder_provenance_text(annotator):
            return BatchOpResult(
                message=(
                    f'Annotator name "{annotator}" looks like a placeholder; '
                    "enter a real name."
                )
            )
        return self._mutate_packages(
            package_dirs,
            label=f'Assign annotator "{annotator}"',
            mutator=lambda package: replace(package, annotator=annotator),
        )

    def set_condition(
        self,
        package_dirs: Iterable[str | Path],
        *,
        condition: str,
    ) -> BatchOpResult:
        """Confirm and set ``condition`` with ``condition_source="user_supplied"`` in
        selected manifests, refusing blank values.
        """
        condition = condition.strip()
        if not condition:
            return BatchOpResult(message="Condition is required.")
        return self._mutate_packages(
            package_dirs,
            label=f'Set condition "{condition}"',
            mutator=lambda package: replace(
                package,
                condition=condition,
                condition_source="user_supplied",
            ),
        )

    def set_replicate(
        self,
        package_dirs: Iterable[str | Path],
        *,
        replicate_id: str,
    ) -> BatchOpResult:
        """Confirm and set ``replicate`` with ``replicate_source="user_supplied"`` in
        selected manifests, refusing blank values.
        """
        replicate_id = replicate_id.strip()
        if not replicate_id:
            return BatchOpResult(message="Replicate is required.")
        return self._mutate_packages(
            package_dirs,
            label=f'Set replicate "{replicate_id}"',
            mutator=lambda package: replace(
                package,
                replicate=replicate_id,
                replicate_source="user_supplied",
            ),
        )

    def set_microscope(
        self,
        package_dirs: Iterable[str | Path],
        *,
        microscope: str,
    ) -> BatchOpResult:
        """Confirm and set ``microscope`` with ``microscope_source="user_supplied"`` in
        selected manifests, refusing blank values.
        """
        microscope = microscope.strip()
        if not microscope:
            return BatchOpResult(message="Microscope is required.")
        return self._mutate_packages(
            package_dirs,
            label=f'Set microscope "{microscope}"',
            mutator=lambda package: replace(
                package,
                microscope=microscope,
                microscope_source="user_supplied",
            ),
        )

    def mark_for_re_review(
        self,
        package_dirs: Iterable[str | Path],
    ) -> BatchOpResult:
        """Confirm and reset applicable ``parent_nucleus_links`` and ``basal_bodies``
        statuses to ``"incomplete"`` while zeroing link, orphan, and basal-body
        counts.

        Skips packages without ``annotation_status`` and preserves mask statuses,
        ``cilium_count``, and ``"not_applicable"`` entries.
        """
        return self._mutate_packages(
            package_dirs,
            label="Mark for re-review",
            mutator=_mark_package_for_re_review,
        )

    def run_inference(
        self,
        package_dirs: Iterable[str | Path],
    ) -> BatchOpResult:
        """Confirm and run the configured inference callback on ``package_dirs``,
        returning outcome or unavailability as ``BatchOpResult``.
        """
        return self._run_callback(
            package_dirs,
            label="Find cilia",
            callback=self._inference_runner,
        )

    def export_finalized(
        self,
        package_dirs: Iterable[str | Path],
    ) -> BatchOpResult:
        """Confirm and run the configured finalized-package CSV export callback on
        ``package_dirs``, returning outcome or unavailability as ``BatchOpResult``.
        """
        return self._run_callback(
            package_dirs,
            label="Write finalized-package CSV",
            callback=self._export_runner,
        )

    def _mutate_packages(
        self,
        package_dirs: Iterable[str | Path],
        *,
        label: str,
        mutator: Callable[[SamplePackage], SamplePackage | None],
    ) -> BatchOpResult:
        paths = _package_dirs_tuple(package_dirs)
        if not paths:
            return BatchOpResult(message="No sample packages selected.")
        # Every package is screened before any is changed: a finalized one
        # declines the whole operation, and one CiliaML wrote refuses it.
        finalized_paths = [
            path for path in paths if _has_finalization_block(path)
        ]
        if finalized_paths:
            return BatchOpResult(
                message=(
                    "Finalized packages are immutable; edit the source FOV "
                    "and finalize a replacement instead."
                )
            )
        for path in paths:
            try:
                refuse_writing_into_ciliaml_package(path)
            except CiliaMLWriteRefused as err:
                return BatchOpResult(
                    message=f"{label} changed nothing. {_as_sentence(str(err))}"
                )
        if not self._confirm(f"{label} for {len(paths)} selected sample packages?"):
            return BatchOpResult(message="Batch operation cancelled.")

        # Every package is read and changed in memory first, so a package
        # that cannot be read stops the operation before anything is written.
        planned: list[tuple[Path, SamplePackage, SamplePackage]] = []
        for package_dir in paths:
            try:
                package = _read_package(package_dir)
            except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError, OSError) as err:
                _LOG.warning("%s could not read %s", label, package_dir, exc_info=err)
                return BatchOpResult(
                    message=f"{label} changed nothing. {_unreadable(err, package_dir)}",
                    failed=True,
                )
            updated = mutator(package)
            if updated is None or updated.to_dict() == package.to_dict():
                continue
            planned.append((package_dir, package, updated))
        if not planned:
            return BatchOpResult(message=f"{label} found no eligible samples.")

        snapshots: list[tuple[Path, dict[str, object]]] = []
        changed_ids: list[str] = []
        failure: str | None = None
        for package_dir, package, updated in planned:
            try:
                rewrite_package_manifest(updated, package_dir)
            except Exception as err:
                _LOG.warning("%s could not write %s", label, package_dir, exc_info=err)
                why = _why_not_written(err)
                failure = (
                    f"{label} changed {len(changed_ids)} of {len(planned)} sample packages "
                    f"and could not write sample {updated.sample_id} ({why}); undo puts "
                    "back the ones it changed."
                    if changed_ids
                    else f"{label} changed nothing because sample {updated.sample_id} "
                    f"could not be written ({why})."
                )
                break
            snapshots.append((package_dir, package.to_dict()))
            changed_ids.append(updated.sample_id)
        if snapshots:
            self._undo_stack.append(tuple(snapshots))
            if self._workspace_history is not None:
                self._workspace_history.record(_BATCH_HISTORY_SECTION_ID)
        if failure is not None:
            return BatchOpResult(
                changed_sample_ids=tuple(changed_ids), message=failure, failed=True
            )
        return BatchOpResult(
            changed_sample_ids=tuple(changed_ids),
            message=f"{label} applied to {len(changed_ids)} sample packages.",
        )

    def _run_callback(
        self,
        package_dirs: Iterable[str | Path],
        *,
        label: str,
        callback: BatchCallback | None,
    ) -> BatchOpResult:
        paths = _package_dirs_tuple(package_dirs)
        if callback is None:
            return BatchOpResult(message=f"{label} is unavailable in this context.")
        if not paths:
            return BatchOpResult(message="No sample packages selected.")
        if not self._confirm(f"{label} for {len(paths)} selected sample packages?"):
            return BatchOpResult(message="Batch operation cancelled.")
        try:
            callback_result = callback(paths)
        except Exception as err:
            _LOG.warning("%s failed", label, exc_info=err)
            authored = _authored(err)
            reason = authored if authored is not None else _DETAILS_IN_THE_LOG
            return BatchOpResult(
                message=f"{label} failed. {_as_sentence(reason)}", failed=True
            )
        if isinstance(callback_result, BatchOpResult):
            return callback_result
        if callback_result is not None:
            sample_ids = tuple(callback_result)
        else:
            read_ids: list[str] = []
            for path in paths:
                try:
                    read_ids.append(_read_package(path).sample_id)
                except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError, OSError) as err:
                    _LOG.warning("%s could not read back %s", label, path, exc_info=err)
                    return BatchOpResult(
                        message=(
                            f"{label} completed for {len(paths)} sample packages. "
                            f"{_unreadable(err, path)}"
                        ),
                    )
            sample_ids = tuple(read_ids)
        if not sample_ids:
            return BatchOpResult(message=f"{label} found no eligible samples.")
        return BatchOpResult(
            changed_sample_ids=sample_ids,
            message=f"{label} completed for {len(sample_ids)} sample packages.",
        )


def _authored(error: BaseException) -> str | None:
    """The message of a refusal written for the person, without its full stop; else ``None``."""

    if isinstance(error, CiliaScopeError):
        return error.message.strip().rstrip(".") or None
    if isinstance(error, InputRefusal):
        return str(error).strip().rstrip(".") or None
    return None


def _why_not_written(error: BaseException) -> str:
    """Why a package's sample.yaml could not be written, in a few plain words.

    The error itself, with its path and the system's own text, is logged
    by the caller.
    """

    authored = _authored(error)
    if authored is not None:
        return authored
    if isinstance(error, DurabilityCapabilityError) and error.refused_while_in_use:
        return "another program, a sync or backup program for example, has its folder open"
    if isinstance(error, OSError):
        return os_error_in_words(error)
    return _DETAILS_IN_THE_LOG


def _unreadable(error: BaseException, package_dir: Path) -> str:
    """The sentence, with its full stop, for a package that could not be read."""

    if isinstance(error, OSError):
        return (
            f"The sample package {package_dir} could not be read "
            f"({os_error_in_words(error)})."
        )
    return _as_sentence(sample_package_error(error, context={"sample": package_dir}).message)


def _as_sentence(text: str) -> str:
    """``text`` with a capital first letter and one full stop at the end."""

    text = text.strip().rstrip(".")
    return f"{text[:1].upper()}{text[1:]}."


def _package_dirs_tuple(package_dirs: Iterable[str | Path]) -> tuple[Path, ...]:
    return tuple(Path(package_dir) for package_dir in package_dirs)


def _read_package(package_dir: Path) -> SamplePackage:
    return load_sample_package(package_dir / "sample.yaml")


def _has_finalization_block(package_dir: Path) -> bool:
    try:
        manifest = read_package_manifest(package_dir)
    except Exception:
        return False
    return manifest_carries_finalization_record(manifest)


def _mark_package_for_re_review(package: SamplePackage) -> SamplePackage | None:
    status = package.annotation_status
    if status is None:
        return None
    return replace(
        package,
        annotation_status=SampleAnnotationStatus(
            cilium_mask=status.cilium_mask,
            nucleus_mask=status.nucleus_mask,
            parent_nucleus_links=(
                "not_applicable"
                if status.parent_nucleus_links == "not_applicable"
                else "incomplete"
            ),
            basal_bodies=(
                "not_applicable"
                if status.basal_bodies == "not_applicable"
                else "incomplete"
            ),
            cilium_count=status.cilium_count,
            parent_link_count=0,
            explicit_orphan_count=0,
            basal_body_record_count=0,
        ),
    )
