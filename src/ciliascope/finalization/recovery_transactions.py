"""Recoverable Finalize and Unfinalize authority transactions."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from ciliascope.hashing import (
    recovery_tree_identity,
    recovery_tree_matches,
)
from ciliascope.errors import InputRefusal
from ciliascope.io.yaml_files import read_yaml
from ciliascope.finalization.finalized_packages import validate_finalized_sample_package
from ciliascope.finalization.sample_finalization import (
    FinalizeRequest,
    FinalizeResult,
    execute_finalize_request,
)
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace
from ciliascope.io.workspace.durable_fs import (
    ensure_directory_durably,
    ensure_path_not_reparse_point,
    flush_directory_required,
    flush_tree_required,
    move_tree_durably,
    promote_tree_durably,
)
from ciliascope.io.package.finalization_records import (
    UnfinalizeRequiresExportedAcknowledgment,
    UnfinalizeResult,
    read_source_fingerprint_lenient,
)
from ciliascope.io.package.naming import safe_sample_dir_name
from ciliascope.io.workspace.recovery_lock import (
    DifferentHostLeaseConfirmationRequired,
    SourceEditLock,
)
from ciliascope.io.workspace.recovery_store import (
    AutosaveSuperseded,
    GenerationDescriptor,
    RecoveryHeads,
    RecoveryStore,
)
from ciliascope.io.workspace.recovery_receipts import (
    AUTHORITY_RECEIPT_SCHEMA,
    ROLLED_BACK_FINALIZE_PREFIX,
    AuthorityReceipt,
    AuthorityReceiptHeader,
    FinalizeReceipt,
    ReceiptWithoutDigestVersion,
    ReconciliationResult,
    UnfinalizeReceipt,
    read_authority_receipt,
    write_authority_receipt,
)
from ciliascope.io.package.reader import (
    current_package_fingerprint,
    load_sample_package,
)
from ciliascope.io.package.source_fingerprints import (
    RecoverySourceIdentity,
    SourceFileIdentity,
)
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationSnapshot,
    find_pre_finalize_snapshot,
    snapshot_pre_finalize,
)
from ciliascope.io.workspace.ledger import (
    LedgerEntry,
    append_ledger_event,
    read_workspace_ledger,
)


# What Unfinalize says for a finalized package when the finalize record that
# names it has a package tree identity without a digest version, which only a
# finalize made by a build older than 0.3.2 has and this version does not read.
_FINALIZED_BY_AN_EARLIER_BUILD = (
    "This image's record of its finalizing was written by a CiliaSCOPE build older than "
    "0.3.2, which this version does not read, so it cannot be unfinalized; the finalized "
    "package was left as it is and still opens."
)


class UnfinalizeRefused(InputRefusal):
    """Unfinalize was refused before anything was moved or recorded.

    The message is one sentence for the person at the screen: what is
    wrong with this image's finalized package, or with what was kept when
    it was finalized, that the package was left as it is, and what can be
    done. Every surface shows it as it is.
    """


@dataclass(frozen=True)
class UnfinalizeRequest:
    workspace_root: Path
    sample_id: str
    package_dir: Path
    slide_id: str | None = None
    allow_replace_export: bool = False
    record_unfinalize_event: Callable[..., None] | None = None


_A_LATER_STATE_WAS_SAVED = (
    "a later state of this image was saved while it was being finalized, so the image "
    "was not finalized and nothing was changed; finalize it again to finalize the "
    "image as it is now."
)


class _PreparedFinalize:
    def __init__(self, request: FinalizeRequest, store: RecoveryStore) -> None:
        if request.snapshot.source_fingerprint != store.identity.source_fingerprint:
            raise ValueError("finalize request belongs to a different recovery store")
        if request.package_input.source_fingerprint != store.identity.source_fingerprint:
            raise ValueError("finalize package input belongs to a different recovery store")
        if request.package_input.sample_id != request.snapshot.sample_id:
            raise ValueError("finalize package input belongs to a different sample")
        if _normalized_slide(request.package_input.slide_id) != _normalized_slide(
            request.snapshot.slide_id
        ):
            raise ValueError("finalize package input belongs to a different slide")
        self.request = request
        self.store = store
        self.transaction_id = uuid.uuid4().hex
        self.prior_heads: RecoveryHeads | None = None
        self.intended_heads: RecoveryHeads | None = None
        self.receipt: FinalizeReceipt | None = None

    def prepare_snapshot(
        self,
        request: FinalizeRequest,
        phase_durations_s: dict[str, float],
    ) -> None:
        # The heads this write returns name the generation it wrote as the
        # newest autosave; read again afterwards, they could name a later
        # write of the image instead. A later state already saved refuses
        # this write, and with it the finalization of the earlier state:
        # the package would lack the edits the later state holds. Nothing
        # has been written when it is refused.
        try:
            prior = self.store.write_autosave(request.snapshot, key=request.key)
        except AutosaveSuperseded as superseded:
            raise InputRefusal(_A_LATER_STATE_WAS_SAVED) from superseded
        if prior.autosave is None:
            raise RuntimeError("finalize did not produce a verified active generation")
        self.prior_heads = prior
        self.intended_heads = replace(
            prior,
            revision=prior.revision + 1,
            autosave=None,
            previous_autosave=None,
            manual=None,
            authority_transaction_id=self.transaction_id,
            authority_transaction_kind="finalize",
        )
        snapshot_pre_finalize(
            request.destination.workspace_root,
            request.snapshot,
            transaction_id=self.transaction_id,
            phase_durations_s=phase_durations_s,
        )

    def prepare_pending_package(
        self,
        pending_package_dir: Path,
        *,
        final_package_dir: Path,
        finalization_block: Mapping[str, object],
        verified_package: object,
        package_fingerprint: str,
    ) -> None:
        if self.prior_heads is None or self.intended_heads is None:
            raise RuntimeError("pre-finalize generation was not prepared")
        package = verified_package.payload.package
        expected_source = self.store.identity.source_fingerprint
        if package.source_fingerprint != expected_source:
            raise ValueError("verified finalized package belongs to a different recovery store")
        if package.sample_id != self.request.snapshot.sample_id:
            raise ValueError("verified finalized package belongs to a different sample")
        if _normalized_slide(package.slide_id) != _normalized_slide(
            self.request.snapshot.slide_id
        ):
            raise ValueError("verified finalized package belongs to a different slide")
        if finalization_block.get("source_fingerprint") != expected_source:
            raise ValueError("finalization block belongs to a different recovery store")
        finalization_fingerprint = finalization_block.get("finalization_fingerprint")
        if not isinstance(finalization_fingerprint, str):
            raise ValueError("finalized package has no finalization fingerprint")
        identity = recovery_tree_identity(pending_package_dir)
        header = AuthorityReceiptHeader(
            schema=AUTHORITY_RECEIPT_SCHEMA,
            transaction_id=self.transaction_id,
            source_fingerprint=self.store.identity.source_fingerprint,
            expected_prior_revision=self.prior_heads.revision,
            intended_revision=self.intended_heads.revision,
            recorded_at_utc=datetime.now(UTC).isoformat(),
            session_id=self.store.source_lock.lease.session_id,
        )
        self.receipt = FinalizeReceipt(
            header=header,
            prior_heads=self.prior_heads,
            intended_heads=self.intended_heads,
            pre_finalize_generation=self.prior_heads.autosave,
            pending_package_location=str(pending_package_dir),
            final_package_location=str(final_package_dir),
            pending_package_identity=identity,
            final_package_identity=identity,
            finalization_fingerprint=finalization_fingerprint,
            package_fingerprint=package_fingerprint,
            finalized_at_utc=self.request.policy.finalized_at_utc,
            fencing_token=self.store.fencing_token,
            replacement_archive_location=(
                None
                if self.request.destination.replacement_archive_dir is None
                else str(self.request.destination.replacement_archive_dir / "package")
            ),
        )
        write_authority_receipt(self.store, self.receipt)

    def commit_promoted_package(
        self,
        final_package_dir: Path,
        *,
        package_fingerprint: str,
    ) -> None:
        if self.receipt is None or self.intended_heads is None:
            raise RuntimeError("finalization receipt was not prepared")
        if package_fingerprint != self.receipt.package_fingerprint:
            raise ValueError("promoted package fingerprint changed after preparation")
        if not recovery_tree_matches(final_package_dir, self.receipt.final_package_identity):
            raise ValueError("promoted package identity changed after preparation")

        def commit(current: RecoveryHeads) -> RecoveryHeads:
            if current == self.intended_heads:
                return current
            if current != self.receipt.prior_heads:
                raise RuntimeError("recovery heads changed during finalization")
            return self.intended_heads

        self.store.replace_heads(commit)


def finalize_with_recovery(
    request: FinalizeRequest,
    store: RecoveryStore,
) -> FinalizeResult:
    """Finalize through a prepared package receipt and committed empty heads."""

    transaction = _PreparedFinalize(request, store)
    return execute_finalize_request(request, recovery_transaction=transaction)


def unfinalize_with_recovery(
    request: UnfinalizeRequest,
    store: RecoveryStore,
) -> UnfinalizeResult:
    """Unfinalize without weakening the exported-package acknowledgement.

    A working folder that is CiliaML's as a whole is refused before
    anything is moved: unfinalizing adds to its ledger and its audit log.
    A refusal names the image and its slide, never the package's folder,
    whose full path would fill the line it is shown on.
    """

    refuse_writing_into_ciliaml_workspace(request.workspace_root)
    safe_sample_dir_name(request.sample_id)
    package_dir = Path(request.package_dir)
    ensure_path_not_reparse_point(package_dir)
    package_source = read_source_fingerprint_lenient(package_dir)
    if package_source != store.identity.source_fingerprint:
        raise UnfinalizeRefused(
            f"The finalized copy of {request.sample_id} names another source image than "
            "the image that is open, so it was left as it is; open the image it was made "
            "from to unfinalize it, or check whether its record file sample.yaml was edited."
        )
    block = validate_finalized_sample_package(package_dir)
    try:
        finalization_fingerprint = _required_sha256(
            block.get("finalization_fingerprint"),
            "finalization fingerprint",
        )
    except ValueError as err:
        raise UnfinalizeRefused(
            f"The finalization record of the finalized copy of {request.sample_id} is "
            "damaged (its finalization fingerprint is not a valid digest), so the copy was "
            "left as it is; restore it from a backup to unfinalize it."
        ) from err
    finalized_at = block.get("finalized_at")
    if not isinstance(finalized_at, str):
        raise UnfinalizeRefused(
            f"The finalization record of the finalized copy of {request.sample_id} records "
            "no time of finalizing, so the copy was left as it is; restore it from a backup "
            "to unfinalize it."
        )
    package_fingerprint = current_package_fingerprint(package_dir)
    package_identity = recovery_tree_identity(package_dir)
    package = load_sample_package(package_dir)
    if package.sample_id != request.sample_id:
        raise UnfinalizeRefused(
            f"The finalized copy found for {request.sample_id} is of the image "
            f"{package.sample_id}, so it was left as it is; open {package.sample_id} to "
            "unfinalize it."
        )
    if request.slide_id is not None and package.slide_id != request.slide_id:
        raise UnfinalizeRefused(
            f"The finalized copy of {request.sample_id} is of slide {package.slide_id}, not "
            f"of the open image's slide {request.slide_id}, so it was left as it is; set "
            "the slide the image was finalized under to unfinalize it."
        )
    finalize_receipt = _matching_finalize_receipt(
        store,
        sample_id=request.sample_id,
        package_dir=package_dir,
        current_identity=package_identity,
        finalization_fingerprint=finalization_fingerprint,
        package_fingerprint=package_fingerprint,
        finalized_at=finalized_at,
    )
    if finalize_receipt is None:
        # Finalizing writes its receipt before the package; a package no
        # receipt names (written by CiliaML, or whose receipt is gone) has
        # nothing that ties it to the saved draft to put back.
        raise UnfinalizeRefused(
            "This image's saved draft keeps no record of the finalizing that made this "
            "package, so it cannot be unfinalized; the finalized package was left as it is "
            "and still opens."
        )

    ledger_entry = _matching_ledger_entry(
        request.workspace_root,
        sample_id=request.sample_id,
        source_fingerprint=package_source,
        slide_id=package.slide_id or None,
    )
    was_exported = bool(ledger_entry and ledger_entry.exported_history)
    if was_exported and not request.allow_replace_export:
        # A question for the caller, not a refusal: the dock asks the person
        # to confirm and calls again with allow_replace_export. A headless
        # caller reads the same question in the message.
        raise UnfinalizeRequiresExportedAcknowledgment(
            f"Sample {request.sample_id} has been exported; unfinalizing it makes that "
            "export stale. Call again with allow_replace_export=True to go ahead."
        )

    snapshot = store.read_generation(
        finalize_receipt.pre_finalize_generation,
        context="Finalize receipt pre-finalize generation",
    )
    _validate_unfinalize_snapshot_binding(snapshot, package, request)
    prior = store.read_heads()
    # Finalize empties the working-copy heads, so heads that name a
    # generation and match neither side of the finalize receipt hold edits
    # made after finalizing. Unfinalize keeps them as the working copy; the
    # finalized snapshot is put back only when nothing newer exists.
    later_edits: GenerationDescriptor | None = None
    if prior not in (finalize_receipt.prior_heads, finalize_receipt.intended_heads):
        # The newest generation, in the order a reopened image reads them.
        later_edits = next(
            (
                head
                for head in (prior.autosave, prior.previous_autosave, prior.manual)
                if head is not None
            ),
            None,
        )
        if later_edits is not None:
            # Read before anything changes, so a damaged generation refuses
            # Unfinalize rather than leaving the working copy without it.
            store.read_generation(later_edits, context="working copy edited after finalizing")
        finalize_receipt = _rebind_finalized_package_to_snapshot(
            request.workspace_root,
            store,
            snapshot=snapshot,
            package_dir=package_dir,
            package_identity=package_identity,
            finalization_fingerprint=finalization_fingerprint,
            package_fingerprint=package_fingerprint,
            finalized_at=finalized_at,
        )
        snapshot_path = find_pre_finalize_snapshot(
            request.workspace_root,
            source_fingerprint=package_source,
            transaction_id=finalize_receipt.header.transaction_id,
        )
        if snapshot_path is None:
            raise RuntimeError("rebound pre-finalize snapshot was not promoted")
        prior = store.read_heads()
    if prior == finalize_receipt.prior_heads:
        store.replace_heads(
            lambda current: (
                finalize_receipt.intended_heads
                if current == finalize_receipt.prior_heads
                else current
            )
        )
        prior = store.read_heads()
    if prior != finalize_receipt.intended_heads:
        raise RuntimeError("recovery heads do not match the finalized package receipt")
    transaction_id = uuid.uuid4().hex
    # The generation the working copy holds after Unfinalize: the edits made
    # after finalizing when there are any, else the finalized snapshot.
    imported = (
        store.write_unreferenced_generation(snapshot, key=transaction_id)
        if later_edits is None
        else later_edits
    )
    intended = replace(
        prior,
        revision=prior.revision + 1,
        autosave=imported,
        previous_autosave=None,
        manual=imported,
        authority_transaction_id=transaction_id,
        authority_transaction_kind="unfinalize",
    )
    archive_parent = package_dir.parent / ".unfinalized"
    ensure_directory_durably(archive_parent)
    archive_path = archive_parent / f"{request.sample_id}-{transaction_id}"
    receipt = UnfinalizeReceipt(
        header=AuthorityReceiptHeader(
            schema=AUTHORITY_RECEIPT_SCHEMA,
            transaction_id=transaction_id,
            source_fingerprint=package_source,
            expected_prior_revision=prior.revision,
            intended_revision=intended.revision,
            recorded_at_utc=datetime.now(UTC).isoformat(),
            session_id=store.source_lock.lease.session_id,
        ),
        prior_heads=prior,
        intended_heads=intended,
        package_location=str(package_dir),
        package_identity=package_identity,
        reversible_package_archive_identity={
            "resolved_path": str(archive_path),
            **package_identity,
        },
        generation_mapping={
            finalize_receipt.pre_finalize_generation.generation_id: (imported.generation_id)
        },
        pre_finalize_generation=finalize_receipt.pre_finalize_generation,
        finalization_transaction_id=finalize_receipt.header.transaction_id,
        finalization_fingerprint=finalization_fingerprint,
        package_fingerprint=package_fingerprint,
        finalized_at_utc=finalized_at,
    )
    write_authority_receipt(store, receipt)
    move_tree_durably(package_dir, archive_path)
    if not recovery_tree_matches(archive_path, package_identity):
        raise ValueError("archived package identity changed during Unfinalize")

    def commit(current: RecoveryHeads) -> RecoveryHeads:
        if current == intended:
            return current
        if current != prior:
            raise RuntimeError("recovery heads changed during Unfinalize")
        return intended

    store.replace_heads(commit)
    unfinalized_at = receipt.header.recorded_at_utc
    _append_unfinalize_ledger_once(
        request.workspace_root,
        sample_id=request.sample_id,
        batch_id=ledger_entry.batch_id if ledger_entry else None,
        slide_id=ledger_entry.slide_id if ledger_entry else request.slide_id,
        source_fingerprint=package_source,
        finalize_utc=finalized_at,
        unfinalize_utc=unfinalized_at,
        had_been_exported=was_exported,
    )
    if request.record_unfinalize_event is not None:
        try:
            request.record_unfinalize_event(
                request.workspace_root,
                sample_id=request.sample_id,
                batch_id=ledger_entry.batch_id if ledger_entry else None,
                slide_id=ledger_entry.slide_id if ledger_entry else request.slide_id,
                finalize_utc=finalized_at,
                unfinalize_utc=unfinalized_at,
                had_been_exported=was_exported,
            )
        except (OSError, ValueError):
            pass
    return UnfinalizeResult(
        sample_id=request.sample_id,
        batch_id=ledger_entry.batch_id if ledger_entry else None,
        was_exported_before_unfinalize=was_exported,
        # ``None`` when the edits made after finalizing were kept: the
        # working copy and the canvas already hold them.
        restored_snapshot_path=(
            store.generations_root / imported.generation_id if later_edits is None else None
        ),
        archived_package_path=archive_path,
    )


def _validate_unfinalize_snapshot_binding(
    snapshot: WorkingAnnotationSnapshot,
    package: object,
    request: UnfinalizeRequest,
) -> None:
    if snapshot.sample_id != request.sample_id:
        raise UnfinalizeRefused(
            f"The saved draft kept when this image was finalized is of sample "
            f"{snapshot.sample_id}, not {request.sample_id}, so it cannot be restored and the "
            "finalized package was left as it is."
        )
    if _normalized_slide(snapshot.slide_id) != _normalized_slide(
        getattr(package, "slide_id", None)
    ):
        raise UnfinalizeRefused(
            "The saved draft kept when this image was finalized is of another slide than "
            "the finalized package, so it cannot be restored and the finalized package was "
            "left as it is."
        )


def reconcile_finalization_transactions(
    workspace_root: Path,
) -> tuple[ReconciliationResult, ...]:
    """Reconcile recoverable finalization transactions in a workspace."""

    results: list[ReconciliationResult] = []
    parent = Path(workspace_root) / "working-annotations"
    if not parent.is_dir():
        return ()
    for store_root in sorted(parent.iterdir(), key=lambda path: path.name):
        ownership_path = store_root / "ownership.yaml"
        if not store_root.is_dir() or not ownership_path.is_file():
            continue
        try:
            identity = _identity_from_ownership(ownership_path)
            acquired = SourceEditLock.try_acquire(store_root, identity)
            if isinstance(acquired, DifferentHostLeaseConfirmationRequired):
                acquired.cancel()
                results.append(
                    ReconciliationResult(
                        authority="blocked",
                        blocked_reason=(
                            "different-host recovery lease requires explicit confirmation"
                        ),
                        person_reason=(
                            "its saved draft was last edited on another computer, and "
                            "taking it over here needs a confirmation that is asked when "
                            "the image is opened"
                        ),
                    )
                )
                continue
            if not isinstance(acquired, SourceEditLock):
                results.append(
                    ReconciliationResult(
                        authority="blocked",
                        blocked_reason="recovery store is locked by another editor",
                        person_reason="it is open for editing in another CiliaSCOPE window",
                    )
                )
                continue
            with acquired:
                store = RecoveryStore(store_root, identity, acquired)
                results.extend(reconcile_finalization_store(Path(workspace_root), store))
        except Exception as exc:
            results.append(
                ReconciliationResult(
                    authority="blocked",
                    blocked_reason=f"finalization reconciliation failed: {exc}",
                    person_reason="the records of its saved draft could not be checked",
                )
            )
    return tuple(results)


def reconcile_finalization_store(
    workspace_root: Path,
    store: RecoveryStore,
) -> tuple[ReconciliationResult, ...]:
    """Reconcile finalization receipts while the caller holds the source lock."""

    receipt_paths = sorted(
        (
            *store.archive_root.glob("finalized-*.yaml"),
            *store.archive_root.glob("unfinalize-*.yaml"),
        ),
        key=lambda path: path.name,
    )
    receipts = [
        receipt for receipt in map(_receipt_this_build_reads, receipt_paths) if receipt is not None
    ]
    results: list[ReconciliationResult] = []
    unfinalize_receipts = [
        receipt for receipt in receipts if isinstance(receipt, UnfinalizeReceipt)
    ]
    ordered_unfinalize_receipts = sorted(
        unfinalize_receipts,
        key=lambda receipt: (
            not Path(
                str(receipt.reversible_package_archive_identity["resolved_path"])
            ).is_dir(),
            receipt.header.recorded_at_utc,
        ),
    )
    for receipt in ordered_unfinalize_receipts:
        current = store.read_heads()
        if not _receipt_controls_current_authority(receipt, current):
            continue
        results.append(
            _reconcile_unfinalize_receipt(
                Path(workspace_root),
                store,
                receipt,
            )
        )
    committed_unfinalize_receipts = [
        receipt
        for receipt in unfinalize_receipts
        if Path(
            str(receipt.reversible_package_archive_identity["resolved_path"])
        ).is_dir()
    ]
    superseded_finalize_ids = {
        receipt.finalization_transaction_id for receipt in committed_unfinalize_receipts
    }
    superseded_finalize_ids.update(
        receipt.header.transaction_id
        for receipt in receipts
        if isinstance(receipt, FinalizeReceipt)
        and any(
            _finalize_receipt_matches_unfinalize(receipt, unfinalize)
            for unfinalize in committed_unfinalize_receipts
        )
    )
    finalize_receipts = sorted(
        (
            receipt
            for receipt in receipts
            if isinstance(receipt, FinalizeReceipt)
            and receipt.header.transaction_id not in superseded_finalize_ids
        ),
        key=lambda receipt: (
            receipt.header.intended_revision,
            receipt.header.recorded_at_utc,
        ),
        reverse=True,
    )
    for receipt in finalize_receipts:
        current = store.read_heads()
        if _receipt_controls_current_authority(receipt, current):
            results.append(
                _reconcile_finalize_receipt(
                    Path(workspace_root),
                    store,
                    receipt,
                )
            )
    return tuple(results)


def _receipt_this_build_reads(path: Path) -> AuthorityReceipt | None:
    """The receipt at ``path``, or ``None`` for one whose tree identity has no digest version.

    That is a finalize made by a build older than 0.3.2, or the unfinalize of
    one. Such a receipt is passed over, as if the image had none for that
    step: it neither holds the image read-only nor is acted on, and it and
    everything it names stay where they are.
    """

    try:
        return read_authority_receipt(path)
    except ReceiptWithoutDigestVersion:
        return None


def _receipt_controls_current_authority(
    receipt: FinalizeReceipt | UnfinalizeReceipt,
    current: RecoveryHeads,
) -> bool:
    return current in (receipt.prior_heads, receipt.intended_heads) or (
        current.authority_transaction_id == receipt.header.transaction_id
        and current.authority_transaction_kind == receipt.kind
    )


def _finalize_receipt_matches_unfinalize(
    finalize: FinalizeReceipt,
    unfinalize: UnfinalizeReceipt,
) -> bool:
    return (
        Path(finalize.final_package_location).resolve()
        == Path(unfinalize.package_location).resolve()
        and dict(finalize.final_package_identity) == dict(unfinalize.package_identity)
        and finalize.finalization_fingerprint == unfinalize.finalization_fingerprint
        and finalize.package_fingerprint == unfinalize.package_fingerprint
        and finalize.finalized_at_utc == unfinalize.finalized_at_utc
    )


def _matching_finalize_receipt(
    store: RecoveryStore,
    *,
    sample_id: str,
    package_dir: Path,
    current_identity: Mapping[str, object],
    finalization_fingerprint: str,
    package_fingerprint: str,
    finalized_at: str,
) -> FinalizeReceipt | None:
    """The one committed finalize receipt that names this package as it stands."""

    matches: list[FinalizeReceipt] = []
    unread_names_package = False
    for path in sorted(store.archive_root.glob("finalized-*.yaml")):
        receipt = _receipt_this_build_reads(path)
        if receipt is None:
            unread_names_package = unread_names_package or _unread_finalize_names_package(
                path,
                source_fingerprint=store.identity.source_fingerprint,
                package_dir=package_dir,
                finalization_fingerprint=finalization_fingerprint,
                package_fingerprint=package_fingerprint,
                finalized_at=finalized_at,
            )
            continue
        if not isinstance(receipt, FinalizeReceipt):
            continue
        if (
            receipt.header.source_fingerprint != store.identity.source_fingerprint
            or Path(receipt.final_package_location).resolve() != package_dir.resolve()
        ):
            continue
        if (
            dict(receipt.final_package_identity) == dict(current_identity)
            and receipt.finalization_fingerprint == finalization_fingerprint
            and receipt.package_fingerprint == package_fingerprint
            and receipt.finalized_at_utc == finalized_at
        ):
            matches.append(receipt)
    if not matches:
        if unread_names_package:
            raise UnfinalizeRefused(_FINALIZED_BY_AN_EARLIER_BUILD)
        return None
    current = store.read_heads()
    active = [
        receipt for receipt in matches if current in (receipt.prior_heads, receipt.intended_heads)
    ]
    if len(active) == 1:
        return active[0]
    if len(matches) != 1:
        raise UnfinalizeRefused(
            f"The records kept in the workspace name {len(matches)} finalizings of "
            f"{sample_id}, so which one to take back cannot be told and its finalized "
            "copy was left as it is."
        )
    return matches[0]


def _unread_finalize_names_package(
    path: Path,
    *,
    source_fingerprint: str,
    package_dir: Path,
    finalization_fingerprint: str,
    package_fingerprint: str,
    finalized_at: str,
) -> bool:
    """Check raw YAML fields of an unreadable pre-0.3.2 finalize receipt at ``path``
    against this package's identity.

    Matches ``kind == "finalize"``, ``source_fingerprint``, resolved ``package_dir``,
    ``finalization_fingerprint``, ``package_fingerprint``, and ``finalized_at_utc``
    without comparing tree digests.
    """

    record = read_yaml(path)
    location = record.get("final_package_location")
    return (
        record.get("kind") == "finalize"
        and record.get("source_fingerprint") == source_fingerprint
        and isinstance(location, str)
        and Path(location).resolve() == package_dir.resolve()
        and record.get("finalization_fingerprint") == finalization_fingerprint
        and record.get("package_fingerprint") == package_fingerprint
        and record.get("finalized_at_utc") == finalized_at
    )


def _rebind_finalized_package_to_snapshot(
    workspace_root: Path,
    store: RecoveryStore,
    *,
    snapshot: WorkingAnnotationSnapshot,
    package_dir: Path,
    package_identity: Mapping[str, object],
    finalization_fingerprint: str,
    package_fingerprint: str,
    finalized_at: str,
) -> FinalizeReceipt:
    """Record a finalize receipt for heads that moved on after finalizing.

    The receipt's prior heads are the current ones, so the Unfinalize that
    follows pairs with a receipt whose heads it can check, and the edits
    those heads name stay on record.
    """

    prior = store.read_heads()
    transaction_id = f"rebind-{uuid.uuid4().hex}"
    pre_finalize_generation = store.write_unreferenced_generation(
        snapshot,
        key=transaction_id,
    )
    snapshot_pre_finalize(
        workspace_root,
        snapshot,
        transaction_id=transaction_id,
    )
    intended = replace(
        prior,
        revision=prior.revision + 1,
        autosave=None,
        previous_autosave=None,
        manual=None,
        authority_transaction_id=transaction_id,
        authority_transaction_kind="finalize",
    )
    receipt = FinalizeReceipt(
        header=AuthorityReceiptHeader(
            schema=AUTHORITY_RECEIPT_SCHEMA,
            transaction_id=transaction_id,
            source_fingerprint=store.identity.source_fingerprint,
            expected_prior_revision=prior.revision,
            intended_revision=intended.revision,
            recorded_at_utc=datetime.now(UTC).isoformat(),
            session_id=store.source_lock.lease.session_id,
        ),
        prior_heads=prior,
        intended_heads=intended,
        pre_finalize_generation=pre_finalize_generation,
        pending_package_location=str(package_dir),
        final_package_location=str(package_dir),
        pending_package_identity=dict(package_identity),
        final_package_identity=dict(package_identity),
        finalization_fingerprint=finalization_fingerprint,
        package_fingerprint=package_fingerprint,
        finalized_at_utc=finalized_at,
        fencing_token=store.fencing_token,
    )
    write_authority_receipt(store, receipt)
    store.replace_heads(lambda current: intended if current == prior else current)
    if store.read_heads() != intended:
        raise RuntimeError("recovery heads changed while preserving later edit lineage")
    return receipt


def _required_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _normalized_slide(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _identity_from_ownership(path: Path) -> RecoverySourceIdentity:
    payload = read_yaml(path)
    if not isinstance(payload, dict):
        raise ValueError("recovery ownership must be a mapping")
    files_payload = payload.get("files")
    if not isinstance(files_payload, dict) or not files_payload:
        raise ValueError("recovery ownership files are missing")
    files: dict[str, SourceFileIdentity] = {}
    for role, raw_record in files_payload.items():
        if not isinstance(role, str) or not isinstance(raw_record, dict):
            raise ValueError("recovery ownership file record is invalid")
        files[role] = SourceFileIdentity(
            role=str(raw_record["role"]),
            resolved_path=str(raw_record["resolved_path"]),
            size_bytes=int(raw_record["size_bytes"]),
            sha256=str(raw_record["sha256"]),
        )
    return RecoverySourceIdentity(
        source_fingerprint=str(payload["source_fingerprint"]),
        working_key=str(payload["working_key"]),
        fov_identity=(
            str(payload["fov_identity"]) if payload.get("fov_identity") is not None else None
        ),
        files=files,
    )


def _reconcile_finalize_receipt(
    workspace_root: Path,
    store: RecoveryStore,
    receipt: FinalizeReceipt,
) -> ReconciliationResult:
    current = store.read_heads()
    final_path = Path(receipt.final_package_location)
    pending_path = Path(receipt.pending_package_location)
    if final_path.is_dir():
        try:
            _verify_finalized_receipt_package(receipt, final_path)
        except (OSError, ValueError) as exc:
            replacement_archive = (
                None
                if receipt.replacement_archive_location is None
                else Path(receipt.replacement_archive_location)
            )
            if (
                current == receipt.prior_heads
                and not pending_path.exists()
                and (
                    replacement_archive is None
                    or not replacement_archive.exists()
                )
            ):
                return ReconciliationResult(
                    authority="prior",
                    warnings=("prepared replacement restored the prior package",),
                )
            return ReconciliationResult(
                authority="blocked",
                blocked_reason=f"promoted finalized package is invalid: {exc}",
                person_reason=(
                    "the package its last finalize saved for training does not read as a "
                    "whole package"
                ),
            )
        _flush_distinct_directories(
            pending_path.parent,
            final_path.parent,
            *(
                ()
                if receipt.replacement_archive_location is None
                else (Path(receipt.replacement_archive_location).parent,)
            ),
        )
        if current == receipt.prior_heads:
            store.replace_heads(
                lambda latest: receipt.intended_heads if latest == receipt.prior_heads else latest
            )
        elif current != receipt.intended_heads and not (
            current.authority_transaction_id == receipt.header.transaction_id
            and current.authority_transaction_kind == receipt.kind
        ):
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="finalize receipt and recovery heads disagree",
                person_reason=(
                    "the record of its last finalize does not agree with its saved draft"
                ),
            )
        package = load_sample_package(final_path)
        append_ledger_event(
            workspace_root,
            sample_id=package.sample_id,
            slide_id=package.slide_id or None,
            source_fingerprint=package.source_fingerprint,
            event="finalize",
            finalized_at=receipt.finalized_at_utc,
        )
        return ReconciliationResult(authority="intended")
    if current == receipt.prior_heads and not pending_path.exists():
        return ReconciliationResult(
            authority="prior",
            warnings=("prepared finalize did not promote a package",),
        )
    if current == receipt.prior_heads and pending_path.is_dir():
        if not recovery_tree_matches(pending_path, receipt.pending_package_identity):
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="pending finalized package identity changed",
                person_reason=(
                    "the package its last finalize was saving for training was changed "
                    "before the save finished"
                ),
            )
        replacement_archive = (
            None
            if receipt.replacement_archive_location is None
            else Path(receipt.replacement_archive_location)
        )
        if replacement_archive is not None and replacement_archive.is_dir():
            flush_tree_required(pending_path)
            promote_tree_durably(pending_path, final_path)
            return _reconcile_finalize_receipt(workspace_root, store, receipt)
        rollback_path = store.archive_root / (
            f"{ROLLED_BACK_FINALIZE_PREFIX}{receipt.header.transaction_id}"
        )
        if not rollback_path.exists():
            move_tree_durably(pending_path, rollback_path)
        return ReconciliationResult(
            authority="prior",
            warnings=("prepared finalize package was rolled back",),
        )
    return ReconciliationResult(
        authority="blocked",
        blocked_reason="committed finalize has no valid promoted package",
        person_reason=(
            "the record of its last finalize names a package for training that is not "
            "there as a whole package"
        ),
    )


def _reconcile_unfinalize_receipt(
    workspace_root: Path,
    store: RecoveryStore,
    receipt: UnfinalizeReceipt,
) -> ReconciliationResult:
    current = store.read_heads()
    active_path = Path(receipt.package_location)
    archive_path = Path(str(receipt.reversible_package_archive_identity["resolved_path"]))
    archive_exists = archive_path.is_dir()
    if archive_exists:
        if not recovery_tree_matches(
            archive_path, receipt.reversible_package_archive_identity
        ):
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="Unfinalize package archive identity changed",
                person_reason=(
                    "the package its last unfinalize set aside was changed afterwards"
                ),
            )
        if active_path.exists():
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="Unfinalize left both active and archived packages",
                person_reason=(
                    "its last unfinalize left both the package for training and the copy "
                    "it set aside"
                ),
            )
        _flush_distinct_directories(active_path.parent, archive_path.parent)
        if current == receipt.prior_heads:
            store.replace_heads(
                lambda latest: receipt.intended_heads if latest == receipt.prior_heads else latest
            )
        elif current != receipt.intended_heads and not (
            current.authority_transaction_id == receipt.header.transaction_id
            and current.authority_transaction_kind == receipt.kind
        ):
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="Unfinalize receipt and recovery heads disagree",
                person_reason=(
                    "the record of its last unfinalize does not agree with its saved draft"
                ),
            )
        package = load_sample_package(archive_path)
        if package.source_fingerprint != receipt.header.source_fingerprint:
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="Unfinalize package source does not match receipt",
                person_reason=(
                    "the package its last unfinalize set aside was made from another image"
                ),
            )
        if receipt.header.source_fingerprint != store.identity.source_fingerprint:
            return ReconciliationResult(
                authority="blocked",
                blocked_reason="Unfinalize receipt belongs to a different recovery store",
                person_reason="the record of its last unfinalize is about another image",
            )
        ledger_entry = _matching_ledger_entry(
            workspace_root,
            sample_id=package.sample_id,
            source_fingerprint=package.source_fingerprint,
            slide_id=package.slide_id or None,
        )
        _append_unfinalize_ledger_once(
            workspace_root,
            sample_id=package.sample_id,
            batch_id=ledger_entry.batch_id if ledger_entry else None,
            slide_id=package.slide_id or None,
            source_fingerprint=package.source_fingerprint,
            finalize_utc=receipt.finalized_at_utc,
            unfinalize_utc=receipt.header.recorded_at_utc,
            had_been_exported=bool(ledger_entry and ledger_entry.exported_history),
        )
        return ReconciliationResult(authority="intended")
    if current == receipt.prior_heads and active_path.is_dir():
        return ReconciliationResult(
            authority="prior",
            warnings=("prepared Unfinalize did not archive the package",),
        )
    return ReconciliationResult(
        authority="blocked",
        blocked_reason="Unfinalize package archive and heads disagree",
        person_reason=(
            "its last unfinalize stopped part way, and what it moved does not agree "
            "with its saved draft"
        ),
    )


def _flush_distinct_directories(*directories: Path) -> None:
    for directory in dict.fromkeys(Path(path) for path in directories):
        flush_directory_required(directory)


def _verify_finalized_receipt_package(
    receipt: FinalizeReceipt,
    package_path: Path,
) -> None:
    if not recovery_tree_matches(package_path, receipt.final_package_identity):
        raise ValueError("package tree identity does not match receipt")
    block = validate_finalized_sample_package(package_path)
    if block.get("source_fingerprint") != receipt.header.source_fingerprint:
        raise ValueError("package source fingerprint does not match receipt")
    if block.get("finalization_fingerprint") != receipt.finalization_fingerprint:
        raise ValueError("finalization fingerprint does not match receipt")
    if block.get("finalized_at") != receipt.finalized_at_utc:
        raise ValueError("finalized timestamp does not match receipt")
    if current_package_fingerprint(package_path) != receipt.package_fingerprint:
        raise ValueError("package fingerprint does not match receipt")
    package = load_sample_package(package_path)
    if package.source_fingerprint != receipt.header.source_fingerprint:
        raise ValueError("verified package source does not match receipt")


def _append_unfinalize_ledger_once(
    workspace_root: Path,
    *,
    sample_id: str,
    batch_id: str | None,
    slide_id: str | None,
    source_fingerprint: str,
    finalize_utc: str,
    unfinalize_utc: str,
    had_been_exported: bool,
) -> None:
    entries = read_workspace_ledger(workspace_root)
    ledger_entry = next(
        (
            entry
            for entry in entries
            if entry.sample_id == sample_id
            and entry.source_fingerprint == source_fingerprint
            and (slide_id is None or entry.slide_id == slide_id)
        ),
        None,
    )
    if ledger_entry is not None and any(
        item.finalize_utc == finalize_utc
        and item.unfinalize_utc == unfinalize_utc
        and item.had_been_exported == had_been_exported
        for item in ledger_entry.unfinalize_history
    ):
        return
    append_ledger_event(
        workspace_root,
        sample_id=sample_id,
        event="unfinalize",
        batch_id=batch_id,
        slide_id=slide_id,
        source_fingerprint=source_fingerprint,
        finalize_utc=finalize_utc,
        unfinalize_utc=unfinalize_utc,
        had_been_exported=had_been_exported,
    )


def _matching_ledger_entry(
    workspace_root: Path,
    *,
    sample_id: str,
    source_fingerprint: str,
    slide_id: str | None,
) -> LedgerEntry | None:
    """The workspace record of the package, by its source fingerprint.

    Failing an exact match, the one record of the same sample (and slide)
    that names no fingerprint. A finalize takes such a record over, but one
    whose write to the record failed leaves it as it was, and an export held
    there is still the package's export.
    """
    entries = read_workspace_ledger(workspace_root)
    exact = [
        entry
        for entry in entries
        if entry.sample_id == sample_id
        and entry.source_fingerprint == source_fingerprint
    ]
    if len(exact) > 1:
        raise ValueError("ambiguous ledger entries match the package source fingerprint")
    if exact:
        return exact[0]
    sourceless = [
        entry
        for entry in entries
        if entry.sample_id == sample_id
        and entry.source_fingerprint is None
        and (slide_id is None or entry.slide_id == slide_id)
    ]
    if len(sourceless) > 1:
        raise ValueError(
            "more than one finalization record without a source fingerprint matches the package"
        )
    return sourceless[0] if sourceless else None


__all__ = [
    "UnfinalizeRefused",
    "UnfinalizeRequest",
    "finalize_with_recovery",
    "reconcile_finalization_transactions",
    "reconcile_finalization_store",
    "unfinalize_with_recovery",
]
