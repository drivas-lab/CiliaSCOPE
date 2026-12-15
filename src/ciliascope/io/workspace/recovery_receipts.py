"""Immutable authority receipts (``archive/<prefix>-<transaction_id>.yaml``),
deterministic head-based reconciliation, and fail-closed cleanup for recovery stores.

Every authority transition (``pre-restore``, ``start-fresh``, ``relink``,
``finalized``, ``unfinalize``) writes its receipt before changing heads so
interrupted steps reconcile by comparing heads rather than timestamps. Cleanup
deletes only after rebuilding and matching a content-addressed preview token under
lock.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml

from ciliascope.contracts.serde import require_schema
from ciliascope.hashing import (
    RECOVERY_TREE_DIGEST_VERSION,
    recovery_tree_matches,
    sha256_of_file,
)
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import require_sha256, require_text
from ciliascope.io.workspace import recovery_store as recovery_store_module
from ciliascope.io.workspace.durable_fs import (
    ensure_directory_durably,
    ensure_path_not_reparse_point,
    flush_tree_required,
    durable_write_target,
    write_file_durably,
)
from ciliascope.io.workspace.recovery_lock import (
    STALE_LEASE_PREFIX,
    UNREADABLE_LEASE_PREFIX,
)
from ciliascope.io.workspace.recovery_store import (
    GenerationDescriptor,
    RecoveryHeads,
    RecoverySelection,
    RecoveryStore,
    head_generation_ids,
)
from ciliascope.io.workspace.working_annotations import assert_working_snapshot_readable

AUTHORITY_RECEIPT_SCHEMA = "ciliascope-authority-receipt-v1"
_RECEIPT_PREFIXES = (
    "pre-restore-",
    "start-fresh-",
    "relink-",
    "finalized-",
    "unfinalize-",
)
_LEASE_RECORD_PREFIXES = (STALE_LEASE_PREFIX, UNREADABLE_LEASE_PREFIX)
# A finalize that wrote its receipt but never promoted its package is rolled
# back at start-up by moving the pending package, whole, to the folder
# ``archive/aborted-finalize-<transaction id>/``. That folder is the
# annotator's finalized package and nothing regenerates it, so cleanup never
# lists it.
ROLLED_BACK_FINALIZE_PREFIX = "aborted-finalize-"
_COMMON_FIELDS = {
    "schema",
    "kind",
    "transaction_id",
    "source_fingerprint",
    "expected_prior_revision",
    "intended_revision",
    "recorded_at_utc",
    "session_id",
}


class AuthorityReceiptError(RuntimeError):
    """An authority receipt is unreadable, inconsistent, or mutable."""


class ReceiptWithoutDigestVersion(AuthorityReceiptError):
    """Raised for a finalize or unfinalize receipt whose package tree identity lacks
    ``tree_digest_version`` (pre-0.3.2 format).

    Readers skip such receipts without modifying them, and cleanup protects every
    identifier they reference.
    """


class CleanupSafetyError(RuntimeError):
    """Cleanup cannot prove that every candidate belongs to this store."""


class CleanupChangedError(CleanupSafetyError):
    """Verified cleanup inputs changed after the user reviewed the preview."""


@dataclass(frozen=True)
class AuthorityReceiptHeader:
    """The fields every receipt carries; ``intended_revision`` is ``expected_prior_revision + 1``."""

    schema: str
    transaction_id: str
    source_fingerprint: str
    expected_prior_revision: int
    intended_revision: int
    recorded_at_utc: str
    session_id: str

    def to_payload(self, *, kind: str) -> dict[str, object]:
        return {
            "schema": self.schema,
            "kind": kind,
            "transaction_id": self.transaction_id,
            "source_fingerprint": self.source_fingerprint,
            "expected_prior_revision": self.expected_prior_revision,
            "intended_revision": self.intended_revision,
            "recorded_at_utc": self.recorded_at_utc,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class RestoreReceipt:
    """Receipt of restoring the pinned manual checkpoint as the autosave head (``pre-restore-*``)."""

    header: AuthorityReceiptHeader
    prior_heads: RecoveryHeads
    selected_manual_generation: str
    intended_heads: RecoveryHeads
    archived_post_restore_lineage: RecoveryHeads

    @property
    def kind(self) -> str:
        return "restore"

    def to_payload(self) -> dict[str, object]:
        return self.header.to_payload(kind=self.kind) | {
            "prior_heads": self.prior_heads.to_payload(),
            "selected_manual_generation": self.selected_manual_generation,
            "intended_heads": self.intended_heads.to_payload(),
            "archived_post_restore_lineage": (
                self.archived_post_restore_lineage.to_payload()
            ),
        }


@dataclass(frozen=True)
class StartFreshReceipt:
    """Receipt of emptying every generation head to start the image afresh (``start-fresh-*``)."""

    header: AuthorityReceiptHeader
    prior_heads: RecoveryHeads
    intended_heads: RecoveryHeads
    archived_post_fresh_lineage: RecoveryHeads
    reason: str

    @property
    def kind(self) -> str:
        return "start_fresh"

    def to_payload(self) -> dict[str, object]:
        return self.header.to_payload(kind=self.kind) | {
            "prior_heads": self.prior_heads.to_payload(),
            "intended_heads": self.intended_heads.to_payload(),
            "archived_post_fresh_lineage": (
                self.archived_post_fresh_lineage.to_payload()
            ),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RelinkReceipt:
    """Authority receipt (``relink-*``) moving a store's head generations one-to-one
    into an empty target store whose source files match byte-for-byte per role.
    """

    header: AuthorityReceiptHeader
    prior_heads: RecoveryHeads
    intended_heads: RecoveryHeads
    old_heads: RecoveryHeads
    old_source_fingerprint: str
    new_source_fingerprint: str
    old_working_key: str
    new_working_key: str
    expected_empty_target_revision: int
    old_files: Mapping[str, object]
    new_files: Mapping[str, object]
    fov_identity: str | None
    generation_mapping: Mapping[str, str]

    @property
    def kind(self) -> str:
        return "relink"

    def to_payload(self) -> dict[str, object]:
        return self.header.to_payload(kind=self.kind) | {
            "prior_heads": self.prior_heads.to_payload(),
            "intended_heads": self.intended_heads.to_payload(),
            "old_heads": self.old_heads.to_payload(),
            "old_source_fingerprint": self.old_source_fingerprint,
            "new_source_fingerprint": self.new_source_fingerprint,
            "old_working_key": self.old_working_key,
            "new_working_key": self.new_working_key,
            "expected_empty_target_revision": self.expected_empty_target_revision,
            "old_files": dict(self.old_files),
            "new_files": dict(self.new_files),
            "fov_identity": self.fov_identity,
            "generation_mapping": dict(self.generation_mapping),
        }


@dataclass(frozen=True)
class FinalizeReceipt:
    """Receipt of finalizing a working copy into a package, leaving the heads empty (``finalized-*``).

    The pending and final package identities must match; the fencing token
    must be the store's current one when the receipt is written.
    """

    header: AuthorityReceiptHeader
    prior_heads: RecoveryHeads
    intended_heads: RecoveryHeads
    pre_finalize_generation: GenerationDescriptor
    pending_package_location: str
    final_package_location: str
    pending_package_identity: Mapping[str, object]
    final_package_identity: Mapping[str, object]
    finalization_fingerprint: str
    package_fingerprint: str
    finalized_at_utc: str
    fencing_token: str
    replacement_archive_location: str | None = None

    @property
    def kind(self) -> str:
        return "finalize"

    def to_payload(self) -> dict[str, object]:
        return self.header.to_payload(kind=self.kind) | {
            "prior_heads": self.prior_heads.to_payload(),
            "intended_heads": self.intended_heads.to_payload(),
            "pre_finalize_generation": self.pre_finalize_generation.to_payload(),
            "pending_package_location": self.pending_package_location,
            "final_package_location": self.final_package_location,
            "pending_package_identity": dict(self.pending_package_identity),
            "final_package_identity": dict(self.final_package_identity),
            "finalization_fingerprint": self.finalization_fingerprint,
            "package_fingerprint": self.package_fingerprint,
            "finalized_at_utc": self.finalized_at_utc,
            "fencing_token": self.fencing_token,
            "replacement_archive_location": self.replacement_archive_location,
        }


@dataclass(frozen=True)
class UnfinalizeReceipt:
    """Authority receipt (``unfinalize-*``) bound to a committed
    ``finalized-<finalization_transaction_id>.yaml`` receipt, restoring its
    pre-finalize generation as both autosave and manual heads.
    """

    header: AuthorityReceiptHeader
    prior_heads: RecoveryHeads
    intended_heads: RecoveryHeads
    package_location: str
    package_identity: Mapping[str, object]
    reversible_package_archive_identity: Mapping[str, object]
    generation_mapping: Mapping[str, str]
    pre_finalize_generation: GenerationDescriptor
    finalization_transaction_id: str
    finalization_fingerprint: str
    package_fingerprint: str
    finalized_at_utc: str

    @property
    def kind(self) -> str:
        return "unfinalize"

    def to_payload(self) -> dict[str, object]:
        return self.header.to_payload(kind=self.kind) | {
            "prior_heads": self.prior_heads.to_payload(),
            "intended_heads": self.intended_heads.to_payload(),
            "package_location": self.package_location,
            "package_identity": dict(self.package_identity),
            "reversible_package_archive_identity": dict(
                self.reversible_package_archive_identity
            ),
            "generation_mapping": dict(self.generation_mapping),
            "pre_finalize_generation": self.pre_finalize_generation.to_payload(),
            "finalization_transaction_id": self.finalization_transaction_id,
            "finalization_fingerprint": self.finalization_fingerprint,
            "package_fingerprint": self.package_fingerprint,
            "finalized_at_utc": self.finalized_at_utc,
        }


type AuthorityReceipt = (
    RestoreReceipt
    | StartFreshReceipt
    | RelinkReceipt
    | FinalizeReceipt
    | UnfinalizeReceipt
)


@dataclass(frozen=True)
class ReconciliationResult:
    """Classification of one authority receipt against current heads: ``authority``
    (``"prior"``, ``"intended"``, or ``"blocked"``), log ``warnings``, technical
    ``blocked_reason``, and user-facing ``person_reason`` (set whenever
    ``blocked_reason`` is).
    """

    authority: Literal["prior", "intended", "blocked"]
    warnings: tuple[str, ...] = ()
    blocked_reason: str | None = None
    person_reason: str | None = None


@dataclass(frozen=True)
class CleanupEntry:
    """One generation folder or receipt file cleanup would delete, with its size in bytes."""

    path: Path
    kind: Literal["generation", "receipt"]
    bytes: int


@dataclass(frozen=True)
class CleanupPreview:
    """Approved deletion list and SHA-256 ``token`` binding current heads, listed
    entries, ownership records, head backups/retirements, all receipts (including
    unread ones), and candidate generation ownership files.
    """

    token: str
    entries: tuple[CleanupEntry, ...]
    bytes: int


_RECEIPT_FIELDS: dict[str, set[str]] = {
    "restore": _COMMON_FIELDS
    | {
        "prior_heads",
        "selected_manual_generation",
        "intended_heads",
        "archived_post_restore_lineage",
    },
    "start_fresh": _COMMON_FIELDS
    | {
        "prior_heads",
        "intended_heads",
        "archived_post_fresh_lineage",
        "reason",
    },
    "relink": _COMMON_FIELDS
    | {
        "prior_heads",
        "intended_heads",
        "old_heads",
        "old_source_fingerprint",
        "new_source_fingerprint",
        "old_working_key",
        "new_working_key",
        "expected_empty_target_revision",
        "old_files",
        "new_files",
        "fov_identity",
        "generation_mapping",
    },
    "finalize": _COMMON_FIELDS
    | {
        "prior_heads",
        "intended_heads",
        "pre_finalize_generation",
        "pending_package_location",
        "final_package_location",
        "pending_package_identity",
        "final_package_identity",
        "finalization_fingerprint",
        "package_fingerprint",
        "finalized_at_utc",
        "fencing_token",
        "replacement_archive_location",
    },
    "unfinalize": _COMMON_FIELDS
    | {
        "prior_heads",
        "intended_heads",
        "package_location",
        "package_identity",
        "reversible_package_archive_identity",
        "generation_mapping",
        "pre_finalize_generation",
        "finalization_transaction_id",
        "finalization_fingerprint",
        "package_fingerprint",
        "finalized_at_utc",
    },
}


def read_authority_receipt(path: str | Path) -> AuthorityReceipt:
    """Read and strictly validate one discriminated authority receipt from ``path``.

    Raises :exc:`ReceiptWithoutDigestVersion` when a package identity omits
    ``tree_digest_version``, :exc:`AuthorityReceiptError` on unreadable, unknown, or
    inconsistent receipts, and :exc:`DurabilityCapabilityError` on links or reparse
    points.
    """

    receipt_path = Path(path)
    ensure_path_not_reparse_point(receipt_path)
    try:
        payload = read_yaml(receipt_path)
        return _authority_receipt_from_payload(payload)
    except AuthorityReceiptError:
        raise
    except Exception as exc:
        raise AuthorityReceiptError(
            f"authority receipt is unreadable: {receipt_path}: {exc}"
        ) from exc


def _authority_receipt_from_payload(payload: Mapping[str, object]) -> AuthorityReceipt:
    """Parse supplied authority metadata with the same discriminated contract."""
    if not isinstance(payload, Mapping):
        raise AuthorityReceiptError("authority receipt must contain a mapping")
    kind = _receipt_text(payload.get("kind"), "kind")
    expected = _RECEIPT_FIELDS.get(kind)
    if expected is None:
        raise AuthorityReceiptError(f"unsupported authority receipt kind: {kind}")
    _require_exact_fields(payload, expected, f"{kind} receipt")
    header = _parse_header(payload)
    prior = RecoveryHeads.from_payload(payload["prior_heads"])
    intended = RecoveryHeads.from_payload(payload["intended_heads"])
    if kind == "restore":
        receipt: AuthorityReceipt = RestoreReceipt(
            header=header,
            prior_heads=prior,
            selected_manual_generation=_receipt_text(
                payload["selected_manual_generation"],
                "selected_manual_generation",
            ),
            intended_heads=intended,
            archived_post_restore_lineage=RecoveryHeads.from_payload(
                payload["archived_post_restore_lineage"]
            ),
        )
    elif kind == "start_fresh":
        receipt = StartFreshReceipt(
            header=header,
            prior_heads=prior,
            intended_heads=intended,
            archived_post_fresh_lineage=RecoveryHeads.from_payload(
                payload["archived_post_fresh_lineage"]
            ),
            reason=_receipt_text(payload["reason"], "reason"),
        )
    elif kind == "relink":
        receipt = RelinkReceipt(
            header=header,
            prior_heads=prior,
            intended_heads=intended,
            old_heads=RecoveryHeads.from_payload(payload["old_heads"]),
            old_source_fingerprint=_receipt_sha256(
                payload["old_source_fingerprint"],
                "old_source_fingerprint",
            ),
            new_source_fingerprint=_receipt_sha256(
                payload["new_source_fingerprint"],
                "new_source_fingerprint",
            ),
            old_working_key=_safe_component(
                payload["old_working_key"],
                "old_working_key",
            ),
            new_working_key=_safe_component(
                payload["new_working_key"],
                "new_working_key",
            ),
            expected_empty_target_revision=_nonnegative_int(
                payload["expected_empty_target_revision"],
                "expected_empty_target_revision",
            ),
            old_files=_plain_mapping(payload["old_files"], "old_files"),
            new_files=_plain_mapping(payload["new_files"], "new_files"),
            fov_identity=_receipt_optional_text(payload["fov_identity"], "fov_identity"),
            generation_mapping=_string_mapping(
                payload["generation_mapping"],
                "generation_mapping",
            ),
        )
    elif kind == "finalize":
        receipt = FinalizeReceipt(
            header=header,
            prior_heads=prior,
            intended_heads=intended,
            pre_finalize_generation=GenerationDescriptor.from_payload(
                payload["pre_finalize_generation"]
            ),
            pending_package_location=_receipt_text(
                payload["pending_package_location"],
                "pending_package_location",
            ),
            final_package_location=_receipt_text(
                payload["final_package_location"],
                "final_package_location",
            ),
            pending_package_identity=_artifact_identity(
                payload["pending_package_identity"],
                "pending_package_identity",
            ),
            final_package_identity=_artifact_identity(
                payload["final_package_identity"],
                "final_package_identity",
            ),
            finalization_fingerprint=_receipt_sha256(
                payload["finalization_fingerprint"],
                "finalization_fingerprint",
            ),
            package_fingerprint=_receipt_sha256(
                payload["package_fingerprint"],
                "package_fingerprint",
            ),
            finalized_at_utc=_aware_timestamp(
                payload["finalized_at_utc"],
                "finalized_at_utc",
            ),
            fencing_token=_receipt_text(
                payload["fencing_token"],
                "fencing_token",
            ),
            replacement_archive_location=_receipt_optional_text(
                payload["replacement_archive_location"],
                "replacement_archive_location",
            ),
        )
    else:
        receipt = UnfinalizeReceipt(
            header=header,
            prior_heads=prior,
            intended_heads=intended,
            package_location=_receipt_text(
                payload["package_location"],
                "package_location",
            ),
            package_identity=_artifact_identity(
                payload["package_identity"],
                "package_identity",
            ),
            reversible_package_archive_identity=_archive_identity(
                payload["reversible_package_archive_identity"],
                "reversible_package_archive_identity",
            ),
            generation_mapping=_string_mapping(
                payload["generation_mapping"],
                "generation_mapping",
            ),
            pre_finalize_generation=GenerationDescriptor.from_payload(
                payload["pre_finalize_generation"]
            ),
            finalization_transaction_id=_safe_component(
                payload["finalization_transaction_id"],
                "finalization_transaction_id",
            ),
            finalization_fingerprint=_receipt_sha256(
                payload["finalization_fingerprint"],
                "finalization_fingerprint",
            ),
            package_fingerprint=_receipt_sha256(
                payload["package_fingerprint"],
                "package_fingerprint",
            ),
            finalized_at_utc=_aware_timestamp(
                payload["finalized_at_utc"],
                "finalized_at_utc",
            ),
        )
    _validate_receipt(receipt)
    return receipt


def write_authority_receipt(
    store: RecoveryStore,
    receipt: AuthorityReceipt,
) -> Path:
    """Durably create an immutable receipt in ``store.archive_root`` under the heads
    executor while heads still equal ``receipt.prior_heads`` or
    ``receipt.intended_heads``, returning its path (idempotent when an identical
    receipt already exists).

    Raises :exc:`AuthorityReceiptError` on invalid receipt, source/fence mismatch,
    moved heads, conflicting existing file, or readback mismatch.
    """

    _validate_receipt(receipt)
    if receipt.header.source_fingerprint != store.identity.source_fingerprint:
        raise AuthorityReceiptError("receipt source does not own this recovery store")
    if (
        isinstance(receipt, FinalizeReceipt)
        and receipt.fencing_token != store.fencing_token
    ):
        raise AuthorityReceiptError(
            "finalize receipt fencing token is not current for this store"
        )
    path = store.archive_root / _receipt_filename(receipt)

    def write(current: RecoveryHeads) -> RecoveryHeads:
        if current not in (receipt.prior_heads, receipt.intended_heads):
            raise AuthorityReceiptError(
                "receipt cannot be written after recovery authority changed"
            )
        store._validate_head_references(
            receipt.prior_heads,
            context="receipt prior heads",
        )
        store._validate_head_references(
            receipt.intended_heads,
            context="receipt intended heads",
        )
        _validate_receipt_store_references(store, receipt)
        ensure_directory_durably(store.archive_root, backend=store.backend)
        ensure_path_not_reparse_point(path)
        if path.exists():
            existing = read_authority_receipt(path)
            if existing != receipt:
                raise AuthorityReceiptError("authority receipt is immutable")
            return current
        _write_yaml_durably(path, receipt.to_payload(), store=store)
        store._assert_owned()
        if read_authority_receipt(path) != receipt:
            raise AuthorityReceiptError("authority receipt readback did not match")
        return current

    store.replace_heads(write)
    return path


def restore_manual_checkpoint(store: RecoveryStore) -> RecoverySelection:
    """Write a :class:`RestoreReceipt` and move ``store``'s heads so the pinned manual
    checkpoint becomes ``autosave`` (rotating the prior autosave to
    ``previous_autosave``), returning the restored :class:`RecoverySelection`.

    Raises :exc:`AuthorityReceiptError` if no manual checkpoint exists or heads
    change concurrently.
    """

    prior = store.read_heads()
    selection = store.read_manual_checkpoint()
    descriptor = selection.descriptor
    if descriptor is None or prior.manual != descriptor:
        raise AuthorityReceiptError("manual checkpoint changed during restore")
    transaction_id = uuid.uuid4().hex
    intended = replace(
        prior,
        revision=prior.revision + 1,
        autosave=descriptor,
        previous_autosave=prior.autosave,
        manual=descriptor,
        authority_transaction_id=transaction_id,
        authority_transaction_kind="restore",
    )
    receipt = RestoreReceipt(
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
        selected_manual_generation=descriptor.generation_id,
        intended_heads=intended,
        archived_post_restore_lineage=intended,
    )
    write_authority_receipt(store, receipt)
    committed = store.replace_heads(
        lambda current: intended if current == prior else current
    )
    if committed != intended:
        raise AuthorityReceiptError("recovery heads changed during restore")
    return selection


def reconcile_authority_receipt(
    store: RecoveryStore,
    receipt: AuthorityReceipt,
) -> ReconciliationResult:
    """Compare current heads with the receipt, ignoring timestamps. A later revision
    under the same transaction counts as intended. An unrelated advance counts as
    prior. Report blocked when verification fails or the heads cannot be reconciled.
    """

    _validate_receipt(receipt)
    result: ReconciliationResult | None = None

    def inspect(current: RecoveryHeads) -> RecoveryHeads:
        nonlocal result
        try:
            if receipt.header.source_fingerprint != store.identity.source_fingerprint:
                raise AuthorityReceiptError(
                    "receipt source fingerprint does not match the open store"
                )
            store._validate_heads_identity(receipt.prior_heads)
            store._validate_heads_identity(receipt.intended_heads)
            store._validate_head_references(
                receipt.prior_heads,
                context="receipt prior heads",
            )
            store._validate_head_references(
                receipt.intended_heads,
                context="receipt intended heads",
            )
            _validate_receipt_store_references(store, receipt)
            store._validate_head_references(
                current,
                context="current recovery authority",
            )
        except Exception as exc:
            result = ReconciliationResult(
                authority="blocked",
                blocked_reason=f"receipt authority cannot be verified: {exc}",
                person_reason=(
                    "the record of an earlier step on its saved draft could not be checked"
                ),
            )
            return current
        if current == receipt.prior_heads:
            result = ReconciliationResult(
                authority="prior",
                warnings=("prepared receipt did not change recovery authority",),
            )
        elif current == receipt.intended_heads:
            result = ReconciliationResult(authority="intended")
        elif current.revision > receipt.header.intended_revision:
            if current.authority_transaction_id == receipt.header.transaction_id:
                if current.authority_transaction_kind != receipt.kind:
                    result = ReconciliationResult(
                        authority="blocked",
                        blocked_reason=(
                            "advanced recovery authority reuses the receipt transaction "
                            "ID with a different transaction kind"
                        ),
                        person_reason=(
                            "the records of two steps on its saved draft contradict "
                            "each other"
                        ),
                    )
                else:
                    result = ReconciliationResult(
                        authority="intended",
                        warnings=("committed authority advanced after this receipt",),
                    )
            else:
                result = ReconciliationResult(
                    authority="prior",
                    warnings=("receipt was superseded by later recovery authority",),
                )
        else:
            result = ReconciliationResult(
                authority="blocked",
                blocked_reason=(
                    "heads do not exactly match the receipt's prior or intended "
                    "revision and transaction identity"
                ),
                person_reason=(
                    "an earlier step on its saved draft stopped part way, and its record "
                    "does not agree with the saved draft"
                ),
            )
        return current

    try:
        store._executor.transform(inspect, _allow_invalid_references=True)
    except Exception as exc:
        return ReconciliationResult(
            authority="blocked",
            blocked_reason=f"current recovery authority cannot be verified: {exc}",
            person_reason="its saved draft could not be checked",
        )
    assert result is not None
    return result


def reconcile_authority_receipts(
    store: RecoveryStore,
) -> tuple[ReconciliationResult, ...]:
    """Read all receipts in ``store.archive_root`` in filename order, skipping
    :exc:`ReceiptWithoutDigestVersion` records, and return each
    :func:`reconcile_authority_receipt` result (or a single ``"blocked"`` result if
    receipts cannot be read).
    """

    try:
        receipts = _read_store_receipts(store)
    except Exception as exc:
        return (
            ReconciliationResult(
                authority="blocked",
                blocked_reason=f"authority receipts cannot be read: {exc}",
                person_reason=(
                    "the records of earlier steps on its saved draft cannot be read"
                ),
            ),
        )
    return tuple(reconcile_authority_receipt(store, receipt) for _, receipt in receipts)


def build_cleanup_preview(store: RecoveryStore) -> CleanupPreview:
    """Build a fail-closed, content-addressed :class:`CleanupPreview` under ``store``'s
    heads lock (unfinalize receipts first, then other receipts, then unreferenced
    generations).

    Protects generations referenced by current heads, unretired head backups, kept
    receipts (active transaction, pending finalize/unfinalize, standing finalized
    packages and their bound receipts), unread receipts, rolled-back finalize
    folders, and hidden temporaries. Raises :exc:`CleanupSafetyError` on unrecognized
    entries, verification failures, or blocked reconciliation.
    """

    preview: CleanupPreview | None = None

    def build(heads: RecoveryHeads) -> RecoveryHeads:
        nonlocal preview
        preview = _build_cleanup_preview_locked(store, heads)
        return heads

    try:
        store.replace_heads(build)
    except CleanupSafetyError:
        raise
    except Exception as exc:
        raise CleanupSafetyError("recovery cleanup inputs cannot be verified") from exc
    assert preview is not None
    return preview


def confirm_cleanup(
    store: RecoveryStore,
    preview: CleanupPreview,
) -> tuple[Path, ...]:
    """Rebuild the cleanup preview under ``store``'s heads lock, verify equality with
    ``preview``, and delete and flush each listed path in preview order, returning
    deleted paths.

    Raises :exc:`CleanupChangedError` without deleting anything if inputs changed
    since ``preview``, and :exc:`CleanupSafetyError` on verification, deletion, or
    flush failures.
    """

    removed: list[Path] = []

    def cleanup(heads: RecoveryHeads) -> RecoveryHeads:
        current = _build_cleanup_preview_locked(store, heads)
        if current != preview:
            raise CleanupChangedError(
                "recovery cleanup inputs changed after the preview was confirmed"
            )
        for entry in current.entries:
            _ensure_owned_path(store, entry.path)
            if entry.path.is_dir():
                shutil.rmtree(entry.path)
            else:
                entry.path.unlink()
            flush_tree_required(entry.path.parent, backend=store.backend)
            removed.append(entry.path)
        return heads

    try:
        store.replace_heads(cleanup)
    except CleanupSafetyError:
        raise
    except Exception as exc:
        raise CleanupSafetyError("recovery cleanup confirmation failed closed") from exc
    return tuple(removed)


def _validate_receipt(receipt: AuthorityReceipt) -> None:
    header = receipt.header
    try:
        require_schema({"schema": header.schema}, AUTHORITY_RECEIPT_SCHEMA, source="authority receipt")
    except ValueError as error:
        raise AuthorityReceiptError(str(error)) from error
    _safe_component(header.transaction_id, "transaction_id")
    _receipt_sha256(header.source_fingerprint, "source_fingerprint")
    _nonnegative_int(header.expected_prior_revision, "expected_prior_revision")
    _nonnegative_int(header.intended_revision, "intended_revision")
    _aware_timestamp(header.recorded_at_utc, "recorded_at_utc")
    _receipt_text(header.session_id, "session_id")
    if header.intended_revision != header.expected_prior_revision + 1:
        raise AuthorityReceiptError("intended revision must immediately follow prior")
    if receipt.prior_heads.revision != header.expected_prior_revision:
        raise AuthorityReceiptError("receipt prior revision does not match its header")
    if receipt.intended_heads.revision != header.intended_revision:
        raise AuthorityReceiptError("receipt intended revision does not match its header")
    for heads in (receipt.prior_heads, receipt.intended_heads):
        _validate_heads_record(heads, "receipt heads")
        if heads.source_fingerprint != header.source_fingerprint:
            raise AuthorityReceiptError("receipt heads belong to a different source")
    if receipt.intended_heads.authority_transaction_id != header.transaction_id:
        raise AuthorityReceiptError("intended heads do not name this transaction")
    if receipt.intended_heads.authority_transaction_kind != receipt.kind:
        raise AuthorityReceiptError("intended heads do not name this receipt kind")
    if isinstance(receipt, RestoreReceipt):
        _safe_component(
            receipt.selected_manual_generation,
            "selected_manual_generation",
        )
        if (
            receipt.prior_heads.manual is None
            or receipt.prior_heads.manual.generation_id
            != receipt.selected_manual_generation
        ):
            raise AuthorityReceiptError("restore receipt does not select the prior manual head")
        if receipt.intended_heads.autosave != receipt.prior_heads.manual:
            raise AuthorityReceiptError("restore must select the pinned manual generation")
        if receipt.intended_heads.previous_autosave != receipt.prior_heads.autosave:
            raise AuthorityReceiptError("restore must rotate the former autosave")
        if receipt.intended_heads.manual != receipt.prior_heads.manual:
            raise AuthorityReceiptError("restore must retain the pinned manual generation")
        _validate_archived_lineage(
            receipt.archived_post_restore_lineage,
            receipt,
            "archived_post_restore_lineage",
        )
        if receipt.archived_post_restore_lineage != receipt.intended_heads:
            raise AuthorityReceiptError(
                "archived post-restore lineage must equal the intended heads"
            )
    elif isinstance(receipt, StartFreshReceipt):
        _receipt_text(receipt.reason, "reason")
        _require_empty_head_slots(receipt.intended_heads, "start fresh")
        _validate_archived_lineage(
            receipt.archived_post_fresh_lineage,
            receipt,
            "archived_post_fresh_lineage",
        )
        if receipt.archived_post_fresh_lineage != receipt.intended_heads:
            raise AuthorityReceiptError(
                "archived post-fresh lineage must equal the intended heads"
            )
    elif isinstance(receipt, RelinkReceipt):
        _receipt_sha256(receipt.old_source_fingerprint, "old_source_fingerprint")
        if (
            _receipt_sha256(receipt.new_source_fingerprint, "new_source_fingerprint")
            != header.source_fingerprint
        ):
            raise AuthorityReceiptError("relink target fingerprint differs from receipt source")
        _safe_component(receipt.old_working_key, "old_working_key")
        _safe_component(receipt.new_working_key, "new_working_key")
        if receipt.old_source_fingerprint == receipt.new_source_fingerprint:
            raise AuthorityReceiptError("relink source fingerprints must differ")
        if receipt.old_working_key == receipt.new_working_key:
            raise AuthorityReceiptError("relink working keys must differ")
        _nonnegative_int(
            receipt.expected_empty_target_revision,
            "expected_empty_target_revision",
        )
        _validate_source_file_records(receipt.old_files, "old_files")
        _validate_source_file_records(receipt.new_files, "new_files")
        _validate_generation_mapping(receipt.generation_mapping)
        _validate_heads_record(receipt.old_heads, "relink old heads")
        if receipt.old_heads.source_fingerprint != receipt.old_source_fingerprint:
            raise AuthorityReceiptError(
                "relink old heads do not match the old source fingerprint"
            )
        for descriptor in (
            receipt.old_heads.autosave,
            receipt.old_heads.previous_autosave,
            receipt.old_heads.manual,
        ):
            if (
                descriptor is not None
                and descriptor.source_fingerprint != receipt.old_source_fingerprint
            ):
                raise AuthorityReceiptError(
                    "relink old heads contain a generation from another source"
                )
        _require_empty_head_slots(receipt.prior_heads, "relink target")
        if receipt.expected_empty_target_revision != receipt.prior_heads.revision:
            raise AuthorityReceiptError("relink target revision does not match prior heads")
        _validate_relink_file_pairs(receipt)
        _require_complete_generation_mapping(receipt)
    elif isinstance(receipt, FinalizeReceipt):
        if (
            receipt.pre_finalize_generation.source_fingerprint
            != receipt.header.source_fingerprint
        ):
            raise AuthorityReceiptError(
                "pre-finalize generation belongs to a different source"
            )
        # A finalize receipt may deliberately bind a verified generation no
        # head references yet (a lineage rebind is one), so the receipt is
        # durable before authority changes. ``write_authority_receipt``
        # validates the descriptor against the open store before persisting
        # the receipt.
        _receipt_text(receipt.pending_package_location, "pending_package_location")
        _receipt_text(receipt.final_package_location, "final_package_location")
        _artifact_identity(receipt.pending_package_identity, "pending_package_identity")
        _artifact_identity(receipt.final_package_identity, "final_package_identity")
        if dict(receipt.pending_package_identity) != dict(receipt.final_package_identity):
            raise AuthorityReceiptError("pending and final package identities must match")
        _receipt_sha256(receipt.finalization_fingerprint, "finalization_fingerprint")
        _receipt_sha256(receipt.package_fingerprint, "package_fingerprint")
        _aware_timestamp(receipt.finalized_at_utc, "finalized_at_utc")
        _receipt_text(receipt.fencing_token, "fencing_token")
        if receipt.replacement_archive_location is not None:
            _receipt_text(
                receipt.replacement_archive_location,
                "replacement_archive_location",
            )
        _require_empty_head_slots(receipt.intended_heads, "finalize")
    elif isinstance(receipt, UnfinalizeReceipt):
        _receipt_text(receipt.package_location, "package_location")
        _artifact_identity(receipt.package_identity, "package_identity")
        _archive_identity(
            receipt.reversible_package_archive_identity,
            "reversible_package_archive_identity",
        )
        _validate_generation_mapping(receipt.generation_mapping)
        _safe_component(
            receipt.finalization_transaction_id,
            "finalization_transaction_id",
        )
        _receipt_sha256(receipt.finalization_fingerprint, "finalization_fingerprint")
        _receipt_sha256(receipt.package_fingerprint, "package_fingerprint")
        _aware_timestamp(receipt.finalized_at_utc, "finalized_at_utc")
        if (
            receipt.pre_finalize_generation.source_fingerprint
            != receipt.header.source_fingerprint
        ):
            raise AuthorityReceiptError(
                "unfinalize pre-finalize generation belongs to another source"
            )
        _require_empty_head_slots(receipt.prior_heads, "unfinalize prior authority")
        _require_imported_dual_heads(receipt.intended_heads, "unfinalize")
        _require_complete_generation_mapping(receipt)
        archive_identity = dict(receipt.reversible_package_archive_identity)
        archive_identity.pop("resolved_path")
        if dict(receipt.package_identity) != archive_identity:
            raise AuthorityReceiptError(
                "unfinalize package archive identity must match the package"
            )


def _validate_heads_record(heads: RecoveryHeads, field: str) -> None:
    try:
        parsed = RecoveryHeads.from_payload(heads.to_payload())
    except Exception as exc:
        raise AuthorityReceiptError(f"{field} is structurally invalid") from exc
    if parsed != heads:
        raise AuthorityReceiptError(f"{field} does not round-trip exactly")


def _validate_archived_lineage(
    heads: RecoveryHeads,
    receipt: AuthorityReceipt,
    field: str,
) -> None:
    _validate_heads_record(heads, field)
    if heads.source_fingerprint != receipt.header.source_fingerprint:
        raise AuthorityReceiptError(f"{field} belongs to a different source")
    for descriptor in (heads.autosave, heads.previous_autosave, heads.manual):
        if (
            descriptor is not None
            and descriptor.source_fingerprint != receipt.header.source_fingerprint
        ):
            raise AuthorityReceiptError(
                f"{field} contains a generation from a different source"
            )


def _require_empty_head_slots(heads: RecoveryHeads, operation: str) -> None:
    if any((heads.autosave, heads.previous_autosave, heads.manual)):
        raise AuthorityReceiptError(f"{operation} requires empty generation heads")


def _require_imported_dual_heads(heads: RecoveryHeads, operation: str) -> None:
    if (
        heads.autosave is None
        or heads.manual != heads.autosave
        or heads.previous_autosave is not None
    ):
        raise AuthorityReceiptError(
            f"{operation} must establish the same autosave and manual generation"
        )


def _require_complete_generation_mapping(
    receipt: RelinkReceipt | UnfinalizeReceipt,
) -> None:
    mapping = dict(receipt.generation_mapping)
    intended_ids = head_generation_ids(receipt.intended_heads)
    if isinstance(receipt, RelinkReceipt):
        expected_old_ids = head_generation_ids(receipt.old_heads)
    else:
        expected_old_ids = {receipt.pre_finalize_generation.generation_id}
    if set(mapping) != expected_old_ids or set(mapping.values()) != intended_ids:
        raise AuthorityReceiptError(
            f"{receipt.kind} generation mapping does not cover intended heads"
        )
    if len(mapping) != len(set(mapping.values())):
        raise AuthorityReceiptError(
            f"{receipt.kind} generation mapping must be one-to-one"
        )
    if any(old == new for old, new in mapping.items()):
        raise AuthorityReceiptError(
            f"{receipt.kind} generation mapping cannot reuse an old generation ID"
        )
    if isinstance(receipt, RelinkReceipt):
        for slot in ("autosave", "previous_autosave", "manual"):
            old_descriptor = getattr(receipt.old_heads, slot)
            intended_descriptor = getattr(receipt.intended_heads, slot)
            if old_descriptor is None:
                slot_matches = intended_descriptor is None
            else:
                slot_matches = (
                    intended_descriptor is not None
                    and mapping[old_descriptor.generation_id]
                    == intended_descriptor.generation_id
                )
            if not slot_matches:
                raise AuthorityReceiptError(
                    f"relink generation mapping does not preserve the {slot} head slot"
                )


def _validate_relink_file_pairs(receipt: RelinkReceipt) -> None:
    old_files = dict(receipt.old_files)
    new_files = dict(receipt.new_files)
    if set(old_files) != set(new_files):
        raise AuthorityReceiptError("relink source roles do not match")
    for role in old_files:
        old = dict(old_files[role])
        new = dict(new_files[role])
        if old["sha256"] != new["sha256"] or old["size_bytes"] != new["size_bytes"]:
            raise AuthorityReceiptError(
                f"relink source bytes differ for role {role!r}"
            )


def _validate_receipt_store_references(
    store: RecoveryStore,
    receipt: AuthorityReceipt,
) -> None:
    for context, heads in (
        ("receipt prior heads", receipt.prior_heads),
        ("receipt intended heads", receipt.intended_heads),
    ):
        store._validate_heads_identity(heads)
        store._validate_head_references(heads, context=context)
    archived: list[tuple[str, RecoveryHeads]] = []
    if isinstance(receipt, RestoreReceipt):
        archived.append(
            ("archived post-restore lineage", receipt.archived_post_restore_lineage)
        )
    elif isinstance(receipt, StartFreshReceipt):
        archived.append(
            ("archived post-fresh lineage", receipt.archived_post_fresh_lineage)
        )
    for context, heads in archived:
        store._validate_heads_identity(heads)
        store._validate_head_references(heads, context=context)
    if isinstance(receipt, FinalizeReceipt):
        store._validate_generation_descriptor(
            receipt.pre_finalize_generation,
            context="pre-finalize receipt generation",
        )
    elif isinstance(receipt, UnfinalizeReceipt):
        store._validate_generation_descriptor(
            receipt.pre_finalize_generation,
            context="unfinalize pre-finalize generation",
        )
        _validate_unfinalize_finalize_binding(store, receipt)
    if isinstance(receipt, RelinkReceipt):
        if receipt.new_working_key != store.identity.working_key:
            raise AuthorityReceiptError(
                "relink target working key does not match the open store"
            )
        expected_files = {
            role: {
                "role": item.role,
                "resolved_path": item.resolved_path,
                "sha256": item.sha256,
                "size_bytes": item.size_bytes,
            }
            for role, item in store.identity.files.items()
        }
        if dict(receipt.new_files) != expected_files:
            raise AuthorityReceiptError(
                "relink target files do not match the open store identity"
            )
        if receipt.fov_identity != store.identity.fov_identity:
            raise AuthorityReceiptError(
                "relink FOV identity does not match the open store"
            )


def _validate_unfinalize_finalize_binding(
    store: RecoveryStore,
    receipt: UnfinalizeReceipt,
) -> None:
    finalize_path = (
        store.archive_root
        / f"finalized-{receipt.finalization_transaction_id}.yaml"
    )
    if not finalize_path.is_file():
        raise AuthorityReceiptError(
            "unfinalize receipt has no matching committed finalize receipt"
        )
    matched = read_authority_receipt(finalize_path)
    if not isinstance(matched, FinalizeReceipt):
        raise AuthorityReceiptError(
            "unfinalize receipt does not reference a finalize receipt"
        )
    bindings_match = (
        matched.header.transaction_id == receipt.finalization_transaction_id
        and matched.header.source_fingerprint
        == receipt.header.source_fingerprint
        and matched.intended_heads == receipt.prior_heads
        and matched.pre_finalize_generation == receipt.pre_finalize_generation
        and matched.final_package_location == receipt.package_location
        and dict(matched.final_package_identity) == dict(receipt.package_identity)
        and matched.finalization_fingerprint
        == receipt.finalization_fingerprint
        and matched.package_fingerprint == receipt.package_fingerprint
        and matched.finalized_at_utc == receipt.finalized_at_utc
    )
    if not bindings_match:
        raise AuthorityReceiptError(
            "unfinalize receipt does not match its committed finalize receipt"
        )


def _build_cleanup_preview_locked(
    store: RecoveryStore,
    heads: RecoveryHeads,
) -> CleanupPreview:
    _validate_store_topology(store)
    _validate_canonical_heads(store, heads)
    protected = set(store.protected_generation_ids())
    without_digest_version: list[Path] = []
    receipts = _read_store_receipts(store, without_digest_version=without_digest_version)
    for path in without_digest_version:
        protected.update(_names_in_record(read_yaml(path)))
    entries: list[CleanupEntry] = []
    current_transaction_id = heads.authority_transaction_id
    protected_receipt_paths = {
        path
        for path, receipt in receipts
        if receipt.header.transaction_id == current_transaction_id
    }
    protected_receipt_paths.update(
        path
        for path, receipt in receipts
        if isinstance(receipt, (FinalizeReceipt, UnfinalizeReceipt))
        and heads == receipt.prior_heads
    )
    # A finalize whose package still stands where it was finalized, as it was
    # finalized, is what a later Unfinalize of that package pairs with, however
    # many steps the store has taken since (a checkpoint restored after
    # finalizing is one).
    protected_receipt_paths.update(
        path
        for path, receipt in receipts
        if isinstance(receipt, FinalizeReceipt)
        and _finalized_package_stands(receipt)
    )
    for path, receipt in receipts:
        if path not in protected_receipt_paths or not isinstance(
            receipt, UnfinalizeReceipt
        ):
            continue
        protected_receipt_paths.add(
            store.archive_root
            / f"finalized-{receipt.finalization_transaction_id}.yaml"
        )
    receipt_candidates: list[tuple[Path, AuthorityReceipt]] = []
    for path, receipt in receipts:
        reconciliation = reconcile_authority_receipt(store, receipt)
        if reconciliation.authority == "blocked":
            raise CleanupSafetyError(
                "authority receipt reconciliation is blocked: "
                f"{path}: {reconciliation.blocked_reason}"
            )
        if path in protected_receipt_paths:
            protected.update(_receipt_generation_ids(receipt))
        else:
            receipt_candidates.append((path, receipt))
    receipt_candidates.sort(
        key=lambda item: (
            0 if isinstance(item[1], UnfinalizeReceipt) else 1,
            str(item[0].relative_to(store.store_root)),
        )
    )
    entries.extend(
        CleanupEntry(
            path=path,
            kind="receipt",
            bytes=_tree_size(path, store=store),
        )
        for path, _receipt in receipt_candidates
    )
    for path in sorted(store.generations_root.iterdir(), key=lambda item: item.name):
        _ensure_owned_path(store, path)
        if path.name.startswith("."):
            # A temporary of an unfinished write, or the marker of a
            # generation such a write left; the start-up repair removes them.
            continue
        if not path.is_dir():
            raise CleanupSafetyError(f"unknown generation-store entry: {path}")
        if path.name in protected:
            continue
        _validate_cleanup_generation(store, path)
        entries.append(
            CleanupEntry(
                path=path,
                kind="generation",
                bytes=_tree_size(path, store=store),
            )
        )
    token = _cleanup_token(store, heads, receipts, entries, without_digest_version)
    return CleanupPreview(
        token=token,
        entries=tuple(entries),
        bytes=sum(entry.bytes for entry in entries),
    )


_STORE_RECORD_FILES = frozenset({"ownership.yaml", "edit.lock", "lease.yaml", "heads.yaml"})
_HEADS_BACKUP_PREFIXES = ("heads.yaml.backup-", "heads.yaml.retirement-")


def _is_store_record_name(name: str) -> bool:
    return name in _STORE_RECORD_FILES or name.startswith(_HEADS_BACKUP_PREFIXES)


def _is_archive_record_name(name: str) -> bool:
    return name.startswith((*_LEASE_RECORD_PREFIXES, *_RECEIPT_PREFIXES))


def _is_stopped_write_of(path: Path, is_record_name: Callable[[str], bool]) -> bool:
    """Whether ``path`` is the temporary file a stopped write of one of these records left.

    Such a file is kept where it is: it may hold the only copy of what was
    being written.
    """

    target = durable_write_target(path.name)
    return target is not None and is_record_name(target) and path.is_file()


def _validate_store_topology(store: RecoveryStore) -> None:
    _ensure_owned_path(store, store.store_root)
    for path in store.store_root.iterdir():
        _ensure_owned_path(store, path)
        if path.name in {"generations", "archive"} or _is_store_record_name(path.name):
            continue
        if _is_stopped_write_of(path, _is_store_record_name):
            continue
        raise CleanupSafetyError(f"unknown recovery-store entry: {path}")
    if not (store.store_root / "ownership.yaml").is_file():
        raise CleanupSafetyError("recovery store is missing ownership.yaml")
    try:
        recovery_store_module._read_and_validate_store_ownership(
            store.store_root,
            store.identity,
        )
    except Exception as exc:
        raise CleanupSafetyError(
            "recovery store ownership cannot be verified"
        ) from exc
    if not store.generations_root.is_dir() or not store.archive_root.is_dir():
        raise CleanupSafetyError("recovery store directories are incomplete")
    for path in store.archive_root.iterdir():
        _ensure_owned_path(store, path)
        if path.name.startswith(_LEASE_RECORD_PREFIXES):
            if not path.is_file():
                raise CleanupSafetyError(f"lease record is not a file: {path}")
            continue
        if path.name.startswith(ROLLED_BACK_FINALIZE_PREFIX):
            if not path.is_dir():
                raise CleanupSafetyError(
                    f"rolled-back finalized package is not a folder: {path}"
                )
            continue
        if path.name.startswith(_RECEIPT_PREFIXES):
            if not path.is_file():
                raise CleanupSafetyError(f"authority receipt is not a file: {path}")
            continue
        if _is_stopped_write_of(path, _is_archive_record_name):
            continue
        raise CleanupSafetyError(f"unknown recovery archive entry: {path}")


def _validate_canonical_heads(store: RecoveryStore, heads: RecoveryHeads) -> None:
    if not store.heads_path.exists():
        if heads != RecoveryHeads.empty(store.identity.source_fingerprint):
            raise CleanupSafetyError(
                "canonical heads are missing while backup authority is active"
            )
        return
    if not store.heads_path.is_file():
        raise CleanupSafetyError("canonical heads path is not a file")
    try:
        canonical = store._read_main_heads_unlocked()
        store._validate_head_references(canonical, context="canonical heads")
    except Exception as exc:
        raise CleanupSafetyError("canonical heads cannot be verified") from exc
    if canonical != heads:
        raise CleanupSafetyError(
            "canonical heads do not match the executor authority"
        )


def _validate_cleanup_generation(store: RecoveryStore, path: Path) -> None:
    if path.name.startswith("."):
        raise CleanupSafetyError(
            f"temporary generation lacks a completed ownership proof: {path}"
        )
    expected = {"ownership.yaml", "working.yaml", "working.zarr"}
    actual = {entry.name for entry in path.iterdir()}
    if actual != expected:
        raise CleanupSafetyError(
            f"generation fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    ownership_path = path / "ownership.yaml"
    try:
        ownership = recovery_store_module._read_generation_ownership(ownership_path)
        fencing_token = _receipt_text(ownership["fencing_token"], "fencing_token")
        recovery_store_module._validate_ownership_payload(
            ownership,
            store.identity,
            store_key=store.store_key,
            generation_id=path.name,
            fencing_token=fencing_token,
        )
        manifest = read_yaml(path / "working.yaml")
        if manifest.get("source_fingerprint") != store.identity.source_fingerprint:
            raise CleanupSafetyError("generation manifest belongs to a different source")
        if manifest.get("working_key") != store.identity.working_key:
            raise CleanupSafetyError("generation manifest has the wrong working key")
        assert_working_snapshot_readable(path)
    except CleanupSafetyError:
        raise
    except Exception as exc:
        raise CleanupSafetyError(f"generation cannot be verified for cleanup: {path}") from exc


def _read_store_receipts(
    store: RecoveryStore,
    *,
    without_digest_version: list[Path] | None = None,
) -> list[tuple[Path, AuthorityReceipt]]:
    """Read and store-validate every receipt in ``store.archive_root``, skipping
    :exc:`ReceiptWithoutDigestVersion` files (appending them to
    ``without_digest_version`` when provided) and raising :exc:`CleanupSafetyError`
    on unknown YAML records or unreadable receipts.
    """

    receipts: list[tuple[Path, AuthorityReceipt]] = []
    for path in sorted(store.archive_root.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name.startswith(_LEASE_RECORD_PREFIXES):
            continue
        if not path.name.startswith(_RECEIPT_PREFIXES):
            # A YAML record that is neither a lease nor a receipt of a kind
            # read here states a step on this store that cannot be accounted
            # for, so the store's authority is not decided without it.
            if path.suffix == ".yaml":
                raise CleanupSafetyError(f"unknown recovery archive record: {path}")
            continue
        try:
            receipt = read_authority_receipt(path)
            if receipt.header.source_fingerprint != store.identity.source_fingerprint:
                raise AuthorityReceiptError("authority receipt belongs to another source")
            _validate_receipt_store_references(store, receipt)
        except ReceiptWithoutDigestVersion:
            if without_digest_version is not None:
                without_digest_version.append(path)
            continue
        except Exception as exc:
            raise CleanupSafetyError(f"authority receipt is unreadable: {path}") from exc
        receipts.append((path, receipt))
    return receipts


def _finalized_package_stands(receipt: FinalizeReceipt) -> bool:
    """Whether the receipt's final package location holds the package it finalized."""

    location = Path(receipt.final_package_location)
    if not location.is_dir():
        return False
    return recovery_tree_matches(location, receipt.final_package_identity)


def _names_in_record(value: object) -> set[str]:
    """Collect every string key and value recursively from a parsed YAML object so
    cleanup conservatively protects all names in an unread receipt.
    """

    if isinstance(value, str):
        return {value}
    names: set[str] = set()
    if isinstance(value, dict):
        names.update(key for key in value if isinstance(key, str))
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            names |= _names_in_record(item)
    return names


def _cleanup_token(
    store: RecoveryStore,
    heads: RecoveryHeads,
    receipts: list[tuple[Path, AuthorityReceipt]],
    entries: list[CleanupEntry],
    without_digest_version: list[Path],
) -> str:
    paths: set[Path] = {store.store_root / "ownership.yaml"}
    if store.heads_path.is_file():
        paths.add(store.heads_path)
    paths.update(path for path, _receipt in receipts)
    paths.update(without_digest_version)
    paths.update(store.store_root.glob("heads.yaml.backup-*"))
    paths.update(store.store_root.glob("heads.yaml.retirement-*"))
    for entry in entries:
        if entry.kind == "generation":
            paths.add(entry.path / "ownership.yaml")
    records: list[dict[str, object]] = [
        {"heads": heads.to_payload()},
        {
            "entries": [
                {
                    "path": str(entry.path.relative_to(store.store_root)),
                    "kind": entry.kind,
                    "bytes": entry.bytes,
                }
                for entry in entries
            ]
        },
    ]
    for path in sorted(paths, key=lambda item: str(item)):
        _ensure_owned_path(store, path)
        if not path.is_file():
            raise CleanupSafetyError(f"cleanup token input is not a file: {path}")
        records.append(
            {
                "path": str(path.relative_to(store.store_root)),
                "sha256": sha256_of_file(path),
                "size": path.stat().st_size,
            }
        )
    encoded = yaml.safe_dump(records, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _receipt_generation_ids(receipt: AuthorityReceipt) -> set[str]:
    heads = [receipt.prior_heads, receipt.intended_heads]
    if isinstance(receipt, RestoreReceipt):
        heads.append(receipt.archived_post_restore_lineage)
    elif isinstance(receipt, StartFreshReceipt):
        heads.append(receipt.archived_post_fresh_lineage)
    generation_ids = {
        descriptor.generation_id
        for item in heads
        for descriptor in (item.autosave, item.previous_autosave, item.manual)
        if descriptor is not None
    }
    if isinstance(receipt, FinalizeReceipt):
        generation_ids.add(receipt.pre_finalize_generation.generation_id)
    elif isinstance(receipt, RelinkReceipt):
        generation_ids.update(receipt.generation_mapping.values())
    elif isinstance(receipt, UnfinalizeReceipt):
        generation_ids.update(receipt.generation_mapping.values())
        generation_ids.add(receipt.pre_finalize_generation.generation_id)
    return generation_ids


def _receipt_filename(receipt: AuthorityReceipt) -> str:
    prefix = {
        "restore": "pre-restore",
        "start_fresh": "start-fresh",
        "relink": "relink",
        "finalize": "finalized",
        "unfinalize": "unfinalize",
    }[receipt.kind]
    return f"{prefix}-{receipt.header.transaction_id}.yaml"


def _write_yaml_durably(
    path: Path,
    payload: Mapping[str, object],
    *,
    store: RecoveryStore,
) -> None:
    text = yaml.safe_dump(dict(payload), sort_keys=True, allow_unicode=True)
    write_file_durably(path, text.encode("utf-8"), backend=store.backend)


def _parse_header(payload: Mapping[str, object]) -> AuthorityReceiptHeader:
    header = AuthorityReceiptHeader(
        schema=_receipt_text(payload["schema"], "schema"),
        transaction_id=_safe_component(payload["transaction_id"], "transaction_id"),
        source_fingerprint=_receipt_sha256(
            payload["source_fingerprint"],
            "source_fingerprint",
        ),
        expected_prior_revision=_nonnegative_int(
            payload["expected_prior_revision"],
            "expected_prior_revision",
        ),
        intended_revision=_nonnegative_int(
            payload["intended_revision"],
            "intended_revision",
        ),
        recorded_at_utc=_aware_timestamp(
            payload["recorded_at_utc"],
            "recorded_at_utc",
        ),
        session_id=_receipt_text(payload["session_id"], "session_id"),
    )
    return header


def _require_exact_fields(
    payload: Mapping[str, object],
    expected: set[str],
    noun: str,
) -> None:
    actual = set(payload)
    if actual != expected:
        raise AuthorityReceiptError(
            f"{noun} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _receipt_text(value: object, field: str) -> str:
    """Authority-receipt text: the shared rule, reported as a receipt error."""

    try:
        return require_text(value, field)
    except (TypeError, ValueError) as exc:
        raise AuthorityReceiptError(str(exc)) from exc


def _receipt_optional_text(value: object, field: str) -> str | None:
    return None if value is None else _receipt_text(value, field)


def _safe_component(value: object, field: str) -> str:
    text = _receipt_text(value, field)
    if Path(text).name != text or text.startswith("."):
        raise AuthorityReceiptError(f"{field} must be one visible path component")
    return text


def _receipt_sha256(value: object, field: str) -> str:
    try:
        return require_sha256(value, field)
    except (TypeError, ValueError) as exc:
        raise AuthorityReceiptError(str(exc)) from exc


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AuthorityReceiptError(f"{field} must be a non-negative integer")
    return value


def _aware_timestamp(value: object, field: str) -> str:
    text = _receipt_text(value, field)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AuthorityReceiptError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise AuthorityReceiptError(f"{field} must be timezone-aware")
    return text


def _plain_mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise AuthorityReceiptError(f"{field} must be a string-keyed mapping")
    return dict(value)


def _string_mapping(value: object, field: str) -> dict[str, str]:
    mapping = _plain_mapping(value, field)
    if not all(isinstance(item, str) and item for item in mapping.values()):
        raise AuthorityReceiptError(f"{field} values must be non-empty text")
    return {key: str(item) for key, item in mapping.items()}


# The message of :class:`ReceiptWithoutDigestVersion`, which says which
# receipts carry no digest version.
_RECEIPT_WITHOUT_DIGEST_VERSION = (
    "This record of a finalize, or of the unfinalize of one, names its package by a "
    "tree identity without a digest version, as every finalize made by a CiliaSCOPE "
    "build older than 0.3.2 did; this version does not read it. A package finalized "
    "that way is left as it is, but it can no longer be unfinalized."
)


def _tree_digest_fields(mapping: Mapping[str, object], field: str) -> dict[str, object]:
    """The tree digest, byte count and digest version of one recorded identity."""

    if "tree_digest_version" not in mapping:
        raise ReceiptWithoutDigestVersion(_RECEIPT_WITHOUT_DIGEST_VERSION)
    version = mapping["tree_digest_version"]
    if isinstance(version, bool) or version != RECOVERY_TREE_DIGEST_VERSION:
        raise AuthorityReceiptError(
            f"{field}.tree_digest_version must be {RECOVERY_TREE_DIGEST_VERSION}, "
            f"not {version!r}"
        )
    return {
        "sha256": _receipt_sha256(mapping["sha256"], f"{field}.sha256"),
        "size_bytes": _nonnegative_int(
            mapping["size_bytes"],
            f"{field}.size_bytes",
        ),
        "tree_digest_version": RECOVERY_TREE_DIGEST_VERSION,
    }


def _artifact_identity(value: object, field: str) -> dict[str, object]:
    mapping = _plain_mapping(value, field)
    optional = {"tree_digest_version"} & set(mapping)
    _require_exact_fields(mapping, {"sha256", "size_bytes", *optional}, field)
    return _tree_digest_fields(mapping, field)


def _archive_identity(value: object, field: str) -> dict[str, object]:
    mapping = _plain_mapping(value, field)
    optional = {"tree_digest_version"} & set(mapping)
    _require_exact_fields(
        mapping,
        {"resolved_path", "sha256", "size_bytes", *optional},
        field,
    )
    return {
        "resolved_path": _receipt_text(
            mapping["resolved_path"],
            f"{field}.resolved_path",
        ),
        **_tree_digest_fields(mapping, field),
    }


def _validate_source_file_records(value: Mapping[str, object], field: str) -> None:
    mapping = _plain_mapping(value, field)
    if not mapping:
        raise AuthorityReceiptError(f"{field} cannot be empty")
    for role, record in mapping.items():
        item = _plain_mapping(record, f"{field}.{role}")
        _require_exact_fields(
            item,
            {"role", "resolved_path", "sha256", "size_bytes"},
            f"{field}.{role}",
        )
        if _receipt_text(item["role"], f"{field}.{role}.role") != role:
            raise AuthorityReceiptError(
                f"{field}.{role}.role must match its mapping key"
            )
        _receipt_text(
            item["resolved_path"],
            f"{field}.{role}.resolved_path",
        )
        _receipt_sha256(item["sha256"], f"{field}.{role}.sha256")
        _nonnegative_int(item["size_bytes"], f"{field}.{role}.size_bytes")


def _validate_generation_mapping(value: Mapping[str, str]) -> None:
    mapping = _string_mapping(value, "generation_mapping")
    for old, new in mapping.items():
        _safe_component(old, "generation_mapping key")
        _safe_component(new, "generation_mapping value")


def _ensure_owned_path(store: RecoveryStore, path: Path) -> None:
    try:
        ensure_path_not_reparse_point(path)
    except Exception as exc:
        raise CleanupSafetyError(f"cleanup path is a reparse point: {path}") from exc
    try:
        resolved = path.resolve()
        root = store.store_root.resolve()
    except OSError as exc:
        raise CleanupSafetyError(f"cleanup path cannot be resolved: {path}") from exc
    if resolved != root and root not in resolved.parents:
        raise CleanupSafetyError(f"cleanup path resolves outside the source store: {path}")


def _tree_size(path: Path, *, store: RecoveryStore) -> int:
    _ensure_owned_path(store, path)
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        raise CleanupSafetyError(f"storage path is neither file nor directory: {path}")
    total = 0
    for child in path.iterdir():
        total += _tree_size(child, store=store)
    return total


__all__ = [
    "AUTHORITY_RECEIPT_SCHEMA",
    "AuthorityReceipt",
    "AuthorityReceiptError",
    "AuthorityReceiptHeader",
    "CleanupChangedError",
    "CleanupEntry",
    "CleanupPreview",
    "CleanupSafetyError",
    "FinalizeReceipt",
    "ReceiptWithoutDigestVersion",
    "ReconciliationResult",
    "ROLLED_BACK_FINALIZE_PREFIX",
    "RelinkReceipt",
    "RestoreReceipt",
    "StartFreshReceipt",
    "UnfinalizeReceipt",
    "build_cleanup_preview",
    "confirm_cleanup",
    "read_authority_receipt",
    "reconcile_authority_receipt",
    "reconcile_authority_receipts",
    "restore_manual_checkpoint",
    "write_authority_receipt",
]
