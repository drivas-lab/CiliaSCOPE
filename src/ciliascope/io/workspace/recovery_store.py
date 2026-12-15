"""Keep immutable working copies per image. The autosave, previous autosave and manual
checkpoint point to saved generations. If heads.yaml is unreadable, try the newest
verified backup that has not been retired.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import numpy as np
import yaml

from ciliascope.contracts.serde import require_schema
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import require_sha256, require_text
from ciliascope.errors import InputRefusal
from ciliascope.io.workspace.ciliaml_workspace import CILIAML_RECORD_REFUSAL
from ciliascope.io.workspace.durable_fs import (
    DurabilityBackend,
    DurabilityCapabilityError,
    ensure_directory_durably,
    ensure_path_not_reparse_point,
    flush_directory_required,
    flush_tree_required,
    promote_tree_durably,
    write_file_durably,
)
from ciliascope.io.workspace.recovery_lock import (
    DifferentHostLeaseConfirmationRequired,
    SourceEditLock,
    SourceLockUnavailable,
)
from ciliascope.io.package.source_fingerprints import (
    RecoverySourceIdentity,
    SourceFileIdentity,
)
from ciliascope.io.workspace.persistence_identity import PersistenceKey
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationInventory,
    WorkingAnnotationSnapshot,
    read_working_annotation_snapshot,
    write_and_read_back_working_annotation_snapshot_directory,
)

_LOG = logging.getLogger(__name__)

_STORE_OWNERSHIP_SCHEMA = "ciliascope-recovery-store-ownership-v1"
_GENERATION_OWNERSHIP_SCHEMA = "ciliascope-recovery-generation-ownership-v1"
_HEADS_SCHEMA = "ciliascope-recovery-heads-v1"
_HEAD_RETIREMENT_SCHEMA = "ciliascope-head-backup-retirement-v1"
_STORE_OWNERSHIP_FIELDS = {
    "schema",
    "source_fingerprint",
    "store_key",
    "working_key",
    "fov_identity",
    "files",
}
_GENERATION_OWNERSHIP_FIELDS = _STORE_OWNERSHIP_FIELDS | {
    "generation_id",
    "fencing_token",
}
_FILE_IDENTITY_FIELDS = {"role", "resolved_path", "size_bytes", "sha256"}
_DESCRIPTOR_FIELDS = {
    "generation_id",
    "captured_at_utc",
    "manifest_sha256",
    "source_fingerprint",
    "inventory",
    "fencing_token",
}
_INVENTORY_FIELDS = {"cilia", "nuclei", "links", "cilium_is_semantic"}
_HEAD_FIELDS = {
    "schema",
    "source_fingerprint",
    "revision",
    "autosave",
    "previous_autosave",
    "manual",
    "authority_transaction_id",
    "authority_transaction_kind",
}
_MINIMUM_TRANSACTION_OVERHEAD_BYTES = 64 * 1024


class RecoveryStoreError(RuntimeError):
    """Base error for a recovery store that cannot be interpreted safely."""


class RecoveryOwnershipError(RecoveryStoreError):
    """A store or generation ownership manifest does not match its identity."""


class CiliaMLWorkingCopyRefused(RecoveryOwnershipError):
    """Refuse to open a CiliaML working copy and identify the affected folder."""

    headline = "CiliaML's saved annotations are not read"


class RecoveryGenerationError(RecoveryStoreError):
    """An immutable generation does not satisfy the recovery contract."""


class DamagedWorkingCopy(RecoveryGenerationError, InputRefusal):
    """Raised before overwriting when a generation referenced by current heads cannot be
    read whole. The message names the damaged draft, full store folder, and recovery
    steps.
    """

    @classmethod
    def of(
        cls, store_root: Path, kind: str, descriptor: GenerationDescriptor
    ) -> DamagedWorkingCopy:
        try:
            saved = datetime.fromisoformat(descriptor.captured_at_utc).astimezone(UTC)
            when = f" from {saved:%Y-%m-%d %H:%M} UTC"
        except (TypeError, ValueError):
            when = ""
        return cls(
            f"This image's draft cannot be saved because its {kind}{when} is "
            f"damaged, so nothing was saved over it; restore the folder {store_root} from "
            "a backup or, with CiliaSCOPE closed, move it out of the workspace so that "
            "the image opens from its own files."
        )


class RecoveryHeadError(RecoveryStoreError):
    """The recovery head index cannot be strictly parsed or verified."""


class RecoveryStoreLockedError(RecoveryStoreError):
    """A requested multi-store operation could not acquire every source lock."""


# What the person at the image reads when an autosave was passed over for a
# later state already written: a clause, without its full stop, for a caller
# that writes its own sentence around it.
AUTOSAVE_SUPERSEDED_REASON = (
    "a later state of this image was saved while this one was being written, "
    "so the earlier one was not kept"
)


class AutosaveSuperseded(RecoveryStoreError):
    """Raised by :meth:`RecoveryStore.write_autosave` when a snapshot's
    :class:`PersistenceKey` precedes an autosave already written by this store,
    leaving disk and heads unchanged. ``newest`` holds the newer key.
    """

    def __init__(self, newest: PersistenceKey) -> None:
        super().__init__(AUTOSAVE_SUPERSEDED_REASON)
        self.newest = newest


@dataclass(frozen=True)
class GenerationDescriptor:
    """How the heads name one generation: its id, save time, manifest SHA-256, counts and fence."""

    generation_id: str
    captured_at_utc: str
    manifest_sha256: str
    source_fingerprint: str
    inventory: WorkingAnnotationInventory
    fencing_token: str

    def to_payload(self) -> dict[str, object]:
        return {
            "generation_id": self.generation_id,
            "captured_at_utc": self.captured_at_utc,
            "manifest_sha256": self.manifest_sha256,
            "source_fingerprint": self.source_fingerprint,
            "inventory": _inventory_to_payload(self.inventory),
            "fencing_token": self.fencing_token,
        }

    @classmethod
    def from_payload(cls, payload: object) -> GenerationDescriptor:
        mapping = _strict_mapping(payload, _DESCRIPTOR_FIELDS, "generation descriptor")
        generation_id = _head_text(mapping["generation_id"], "generation_id")
        _validate_generation_id(generation_id)
        captured_at_utc = _aware_timestamp(mapping["captured_at_utc"], "captured_at_utc")
        manifest_sha256 = _head_sha256(mapping["manifest_sha256"], "manifest_sha256")
        source_fingerprint = _head_sha256(
            mapping["source_fingerprint"],
            "source_fingerprint",
        )
        return cls(
            generation_id=generation_id,
            captured_at_utc=captured_at_utc,
            manifest_sha256=manifest_sha256,
            source_fingerprint=source_fingerprint,
            inventory=_inventory_from_payload(mapping["inventory"]),
            fencing_token=_head_text(mapping["fencing_token"], "fencing_token"),
        )


@dataclass(frozen=True)
class RecoveryHeads:
    """Parsed ``heads.yaml`` record naming ``autosave``, ``previous_autosave``, and
    ``manual`` descriptors at ``revision``, plus paired ``authority_transaction_id``
    / ``authority_transaction_kind`` (both present or both absent).

    ``from_payload`` raises :class:`RecoveryHeadError` on schema, field-set, or value
    errors.
    """

    schema: str
    source_fingerprint: str
    revision: int
    autosave: GenerationDescriptor | None = None
    previous_autosave: GenerationDescriptor | None = None
    manual: GenerationDescriptor | None = None
    authority_transaction_id: str | None = None
    authority_transaction_kind: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "source_fingerprint": self.source_fingerprint,
            "revision": self.revision,
            "autosave": _optional_descriptor_payload(self.autosave),
            "previous_autosave": _optional_descriptor_payload(self.previous_autosave),
            "manual": _optional_descriptor_payload(self.manual),
            "authority_transaction_id": self.authority_transaction_id,
            "authority_transaction_kind": self.authority_transaction_kind,
        }

    @classmethod
    def empty(cls, source_fingerprint: str) -> RecoveryHeads:
        return cls(
            schema=_HEADS_SCHEMA,
            source_fingerprint=source_fingerprint,
            revision=0,
        )

    @classmethod
    def from_payload(cls, payload: object) -> RecoveryHeads:
        mapping = _strict_mapping(payload, _HEAD_FIELDS, "heads.yaml")
        try:
            require_schema(mapping, _HEADS_SCHEMA, source="heads.yaml")
        except ValueError as error:
            raise RecoveryHeadError(str(error)) from error
        revision = mapping["revision"]
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise RecoveryHeadError("head revision must be a non-negative integer")
        transaction_id = _head_optional_text(
            mapping["authority_transaction_id"],
            "authority_transaction_id",
        )
        transaction_kind = _head_optional_text(
            mapping["authority_transaction_kind"],
            "authority_transaction_kind",
        )
        if (transaction_id is None) != (transaction_kind is None):
            raise RecoveryHeadError(
                "authority transaction id and kind must both be present or absent"
            )
        return cls(
            schema=_HEADS_SCHEMA,
            source_fingerprint=_head_sha256(
                mapping["source_fingerprint"],
                "source_fingerprint",
            ),
            revision=revision,
            autosave=_optional_descriptor(mapping["autosave"]),
            previous_autosave=_optional_descriptor(mapping["previous_autosave"]),
            manual=_optional_descriptor(mapping["manual"]),
            authority_transaction_id=transaction_id,
            authority_transaction_kind=transaction_kind,
        )


@dataclass(frozen=True)
class RecoverySelection:
    """A generation read whole: which head it was (``kind``), its descriptor and snapshot.

    ``warning`` is set when an earlier head stood in for an unreadable later
    one.
    """

    kind: str
    descriptor: GenerationDescriptor
    snapshot: WorkingAnnotationSnapshot
    warning: str | None = None


_Transform = TypeVar("_Transform")


class HeadTransactionExecutor:
    """Serialize every head operation for one source store."""

    def __init__(self, store: RecoveryStore, transaction_lock: threading.RLock) -> None:
        self._store = store
        self._transaction_lock = transaction_lock

    def transform(
        self,
        operation: Callable[[RecoveryHeads], RecoveryHeads],
        *,
        _allow_invalid_references: bool = False,
    ) -> RecoveryHeads:
        """Serialize one head transition under the store's lock: verify lock ownership
        and current head generations (unless ``_allow_invalid_references``), apply
        ``operation``, require unchanged heads or ``revision + 1`` with valid
        references, write with backup and readback, and return the read-back heads.
        """
        with self._transaction_lock:
            self._store._assert_owned()
            current = self._store._read_heads_unlocked()
            if not _allow_invalid_references:
                self._store._refuse_damaged_current_heads(current)
            intended = operation(current)
            if not isinstance(intended, RecoveryHeads):
                raise TypeError("head transform must return RecoveryHeads")
            self._store._validate_heads_identity(intended)
            if intended == current:
                return current
            if intended.revision != current.revision + 1:
                raise RecoveryHeadError(
                    "head transform must advance the latest revision by exactly one"
                )
            self._store._validate_head_references(
                intended,
                context="intended heads",
            )
            self._store._assert_owned()
            self._store._write_heads_unlocked(current, intended)
            return self._store._read_heads_unlocked()


_EXECUTOR_REGISTRY_LOCK = threading.Lock()
_EXECUTOR_LOCKS: dict[str, threading.RLock] = {}


def _transaction_lock_for(path: Path) -> threading.RLock:
    key = os.path.normcase(str(path.resolve()))
    with _EXECUTOR_REGISTRY_LOCK:
        return _EXECUTOR_LOCKS.setdefault(key, threading.RLock())


class RecoveryStore:
    """Source-owned immutable generation store bound to a held :class:`SourceEditLock`.

    Verifies lock and ``ownership.yaml`` match ``identity`` (raising
    :class:`RecoveryOwnershipError` otherwise), creates ``generations/`` and
    ``archive/`` durably, and shares one process-wide lock per resolved store path.
    """

    def __init__(
        self,
        store_root: str | Path,
        identity: RecoverySourceIdentity,
        source_lock: SourceEditLock,
        *,
        backend: DurabilityBackend | None = None,
    ) -> None:
        self.store_root = Path(store_root)
        self.identity = identity
        self.source_lock = source_lock
        self.backend = backend
        self.store_key = self.store_root.name
        self.heads_path = self.store_root / "heads.yaml"
        self.generations_root = self.store_root / "generations"
        self.archive_root = self.store_root / "archive"
        self._unverified_retirement_markers: set[str] = set()
        # Generations this store has read whole, by id, with the descriptor
        # they were read against. See _confirm_generation_descriptor.
        self._generations_read_whole: dict[str, GenerationDescriptor] = {}
        self._durably_verified_retirement_markers: set[str] = set()
        # The latest state an autosave of this store was taken from, among
        # those it wrote. See write_autosave.
        self._newest_autosave_key: PersistenceKey | None = None
        if source_lock.store_root.resolve() != self.store_root.resolve():
            raise RecoveryOwnershipError("source lock belongs to a different recovery store")
        if source_lock.identity != identity:
            raise RecoveryOwnershipError("source lock identity does not match recovery store")
        _read_and_validate_store_ownership(self.store_root, identity)
        self._assert_owned()
        ensure_directory_durably(self.generations_root, backend=backend)
        ensure_directory_durably(self.archive_root, backend=backend)
        self._transaction_lock = _transaction_lock_for(self.store_root)
        self._executor = HeadTransactionExecutor(self, self._transaction_lock)

    @property
    def fencing_token(self) -> str:
        """The fencing token of the lease this store's edit lock wrote."""
        return self.source_lock.lease.fencing_token

    def available_bytes(self) -> int:
        """Free bytes on the drive holding the store."""
        return int(shutil.disk_usage(self.store_root).free)

    def read_heads(self) -> RecoveryHeads:
        """The current heads, read under the store's lock without verifying the generations they name."""
        return self._executor.transform(
            lambda heads: heads,
            _allow_invalid_references=True,
        )

    def write_autosave(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        key: PersistenceKey,
    ) -> RecoveryHeads:
        """Save an immutable generation and rotate the previous autosave. Reject older
        writes by epoch and generation. On promotion failure, roll back only when
        readable heads confirm the new generation is not the autosave.
        """

        if not isinstance(key, PersistenceKey):
            raise TypeError("autosave key must name the state the snapshot was taken from")
        order = (key.source_epoch, key.generation)
        written: list[str] = []

        def promote(current: RecoveryHeads) -> RecoveryHeads:
            newest = self._newest_autosave_key
            if newest is not None and order < (newest.source_epoch, newest.generation):
                raise AutosaveSuperseded(newest)
            descriptor = self._write_generation(snapshot, key=key)
            written.append(descriptor.generation_id)
            # Recorded before the heads are written, in the same step under
            # the store's lock, so that heads naming this state are never
            # found with an earlier state recorded as the newest. Taken back
            # below if the heads do not come to name it.
            self._newest_autosave_key = key
            return replace(
                current,
                revision=current.revision + 1,
                autosave=descriptor,
                previous_autosave=current.autosave,
            )

        # The comparison, the write and the record of the newest key are one
        # step under the store's lock, so no other write of this image can
        # come between them.
        with self._transaction_lock:
            newest_before = self._newest_autosave_key
            try:
                return self._executor.transform(promote)
            except AutosaveSuperseded:
                raise
            except BaseException:
                if written and not self._heads_name_as_autosave(written[0]):
                    # The heads were not written: this state was not saved,
                    # so the order is what it was. The generation written
                    # whole is removed, so no complete copy lies on disk
                    # that nothing names.
                    self._newest_autosave_key = newest_before
                    self._discard_unreferenced_generation(written[0])
                raise

    def _heads_name_as_autosave(self, generation_id: str) -> bool:
        """Return whether on-disk ``heads.yaml`` names ``generation_id`` as
        ``autosave``, returning ``True`` if heads cannot be read so a failed read
        never permits overwriting a newer state.
        """

        try:
            heads = self.read_heads()
        except Exception:
            return True
        return heads.autosave is not None and heads.autosave.generation_id == generation_id

    def _discard_unreferenced_generation(self, generation_id: str) -> None:
        """Delete an unreferenced ``generation_id`` folder when current heads are
        readable and do not name it. If deletion fails with ``OSError``, write an
        ``UNFINISHED_GENERATION_SUFFIX`` marker for launch-time cleanup (logging an
        error if marking also fails).
        """

        try:
            heads = self.read_heads()
        except Exception:
            return
        named = {
            descriptor.generation_id
            for descriptor in (heads.autosave, heads.previous_autosave, heads.manual)
            if descriptor is not None
        }
        if generation_id in named:
            return
        target = self.generations_root / generation_id
        try:
            if target.exists():
                shutil.rmtree(target)
        except OSError:
            try:
                unfinished_generation_marker(target).write_text(
                    "left by a save of this checkpoint that never finished\n",
                    encoding="utf-8",
                )
            except OSError:
                _LOG.error(
                    "the checkpoint generation %s, which no save names, could be "
                    "neither removed nor marked as unfinished; remove the folder by hand",
                    target,
                    exc_info=True,
                )

    def pin_manual(self, generation_id: str) -> RecoveryHeads:
        """Make the generation the heads already name as ``generation_id`` the manual checkpoint.

        Raises :class:`RecoveryGenerationError` when no head names it or it
        does not verify.
        """

        def pin(current: RecoveryHeads) -> RecoveryHeads:
            descriptor = self._descriptor_for_generation(current, generation_id)
            self._confirm_generation_descriptor(
                descriptor,
                context="manual checkpoint",
            )
            return replace(
                current,
                revision=current.revision + 1,
                manual=descriptor,
            )

        return self._executor.transform(pin)

    def write_unreferenced_generation(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        key: object,
    ) -> GenerationDescriptor:
        """Write and verify one generation without changing active heads.

        ``key`` names the step that imports the generation and is hashed into
        its id; ``None`` raises ``ValueError``.
        """

        if key is None:
            raise ValueError("generation key must name the importing transaction")
        descriptor: GenerationDescriptor | None = None

        def write(current: RecoveryHeads) -> RecoveryHeads:
            nonlocal descriptor
            descriptor = self._write_generation(snapshot, key=key)
            return current

        self._executor.transform(write)
        assert descriptor is not None
        return descriptor

    def replace_heads(
        self,
        transform: Callable[[RecoveryHeads], RecoveryHeads],
    ) -> RecoveryHeads:
        """Apply ``transform`` to the heads under the store's lock (:meth:`HeadTransactionExecutor.transform`)."""
        return self._executor.transform(transform)

    def read_manual_checkpoint(self) -> RecoverySelection:
        """Read the manual checkpoint whole; :class:`RecoveryGenerationError` when it is absent or invalid."""
        heads = self.read_heads()
        if heads.manual is None:
            raise RecoveryGenerationError("manual checkpoint does not exist")
        try:
            snapshot = self._validate_generation_descriptor(
                heads.manual,
                context="manual checkpoint",
            )
        except Exception as exc:
            if isinstance(exc, RecoveryGenerationError):
                raise
            raise RecoveryGenerationError(f"manual checkpoint is invalid: {exc}") from exc
        return RecoverySelection("manual", heads.manual, snapshot)

    def read_generation(
        self,
        descriptor: GenerationDescriptor,
        *,
        context: str = "receipt-bound generation",
    ) -> WorkingAnnotationSnapshot:
        """Read one exact immutable generation after full descriptor validation."""

        return self._validate_generation_descriptor(descriptor, context=context)

    def select_recovery_generation(self) -> RecoverySelection:
        """Try autosave, previous autosave, then the manual checkpoint, warning on
        fallback. Raise RecoveryGenerationError if none is usable.
        """
        heads = self.read_heads()
        if heads.autosave is not None:
            try:
                snapshot = self._validate_generation_descriptor(
                    heads.autosave,
                    context="autosave",
                )
            except RecoveryGenerationError:
                pass
            else:
                return RecoverySelection("autosave", heads.autosave, snapshot)
        if heads.previous_autosave is not None:
            try:
                snapshot = self._validate_generation_descriptor(
                    heads.previous_autosave,
                    context="previous autosave",
                )
            except RecoveryGenerationError:
                pass
            else:
                return RecoverySelection(
                    "previous_autosave",
                    heads.previous_autosave,
                    snapshot,
                    "Recovered previous save",
                )
        if heads.manual is not None:
            try:
                snapshot = self._validate_generation_descriptor(
                    heads.manual,
                    context="manual checkpoint",
                )
            except RecoveryGenerationError as exc:
                raise RecoveryGenerationError(
                    f"manual checkpoint is invalid: {exc}"
                ) from exc
            return RecoverySelection(
                "manual",
                heads.manual,
                snapshot,
                "Recovered saved draft",
            )
        raise RecoveryGenerationError("no valid recovery generation is available")

    def protected_generation_ids(self) -> frozenset[str]:
        """Generations named by the heads or by a heads backup that is not yet retired.

        Raises :class:`RecoveryHeadError` when an unretired backup cannot be
        read and verified, since what it names is then unknown.
        """
        protected: set[str] = set()

        def collect(heads: RecoveryHeads) -> RecoveryHeads:
            protected.update(head_generation_ids(heads))
            for backup in sorted(self.store_root.glob("heads.yaml.backup-*")):
                ensure_path_not_reparse_point(backup)
                try:
                    if self._has_verified_retirement_marker(backup):
                        continue
                    payload = read_yaml(backup)
                    backup_heads = RecoveryHeads.from_payload(payload)
                    self._validate_heads_identity(backup_heads)
                    self._validate_head_references(
                        backup_heads,
                        context="readable head backup",
                    )
                except Exception as exc:
                    raise RecoveryHeadError(
                        f"readable head backup cannot be interpreted: {backup}"
                    ) from exc
                protected.update(head_generation_ids(backup_heads))
            return heads

        self._executor.transform(collect, _allow_invalid_references=True)
        return frozenset(protected)

    def write_generation_ownership(self, path: Path, generation_id: str) -> None:
        """Durably write a generation's ``ownership.yaml``: the store's identity, the id and the current fence."""
        payload = _ownership_payload(
            self.identity,
            store_key=self.store_key,
            schema=_GENERATION_OWNERSHIP_SCHEMA,
            generation_id=generation_id,
            fencing_token=self.fencing_token,
        )
        _write_yaml_file(path, payload, backend=self.backend)

    def retire_head_backups(self) -> None:
        """Write durable retirement markers and unlink all ``heads.yaml.backup-*`` files
        after confirming ``heads.yaml`` reads cleanly and matches current heads.
        Raises :exc:`RecoveryHeadError` otherwise.
        """

        def retire(heads: RecoveryHeads) -> RecoveryHeads:
            try:
                main_heads = self._read_main_heads_unlocked()
            except Exception as exc:
                raise RecoveryHeadError(
                    "main heads must be readable before backup retirement"
                ) from exc
            if main_heads != heads:
                raise RecoveryHeadError(
                    "main heads do not match the verified recovery authority"
                )
            for backup in sorted(self.store_root.glob("heads.yaml.backup-*")):
                payload = read_yaml(backup)
                backup_heads = RecoveryHeads.from_payload(payload)
                self._validate_heads_identity(backup_heads)
                self._retire_head_backup_unlocked(
                    backup,
                    retired_revision=backup_heads.revision,
                )
            return heads

        self._executor.transform(retire)

    def _retire_head_backup_unlocked(
        self,
        path: Path,
        *,
        retired_revision: int,
    ) -> None:
        if path.parent.resolve() != self.store_root.resolve() or not path.name.startswith(
            "heads.yaml.backup-"
        ):
            raise RecoveryHeadError("head backup path is outside this recovery store")
        ensure_path_not_reparse_point(path)
        marker = self._retirement_marker_path(path)
        self._unverified_retirement_markers.add(marker.name)
        _write_yaml_file(
            marker,
            {
                "schema": _HEAD_RETIREMENT_SCHEMA,
                "backup_name": path.name,
                "backup_sha256": sha256_of_file(path),
                "retired_revision": retired_revision,
            },
            backend=self.backend,
        )
        self._unverified_retirement_markers.discard(marker.name)
        self._durably_verified_retirement_markers.add(marker.name)
        path.unlink()
        # The marker was flushed and its entry persisted when it was written,
        # so the one thing left to persist is the removal of the backup, an
        # entry of the store directory. The generations kept in the store are
        # each flushed when they are written and are not touched here. If the
        # removal is lost to a power failure the backup comes back, and the
        # marker written above is what lets a later open set it aside.
        flush_directory_required(self.store_root, backend=self.backend)

    def _retirement_marker_path(self, backup: Path) -> Path:
        suffix = backup.name.removeprefix("heads.yaml.backup-")
        return self.store_root / f"heads.yaml.retirement-{suffix}.yaml"

    def _has_verified_retirement_marker(self, backup: Path) -> bool:
        marker = self._retirement_marker_path(backup)
        if marker.name in self._unverified_retirement_markers or not marker.is_file():
            return False
        try:
            payload = read_yaml(marker)
            backup_heads = RecoveryHeads.from_payload(read_yaml(backup))
            self._validate_heads_identity(backup_heads)
            expected = {
                "schema": _HEAD_RETIREMENT_SCHEMA,
                "backup_name": backup.name,
                "backup_sha256": sha256_of_file(backup),
                "retired_revision": backup_heads.revision,
            }
            if payload != expected:
                return False
            if marker.name not in self._durably_verified_retirement_markers:
                flush_tree_required(self.store_root, backend=self.backend)
                self._durably_verified_retirement_markers.add(marker.name)
            return True
        except Exception:
            return False

    def _assert_owned(self) -> None:
        self.source_lock.assert_owned(self.fencing_token)

    def _read_heads_unlocked(self) -> RecoveryHeads:
        ensure_path_not_reparse_point(self.heads_path)
        main_error: Exception | None = None
        if self.heads_path.exists():
            try:
                return self._read_main_heads_unlocked()
            except Exception as exc:
                main_error = exc
        backup = self._latest_verified_head_backup_unlocked()
        if backup is not None:
            return backup
        if main_error is not None:
            if isinstance(main_error, RecoveryHeadError):
                raise main_error
            raise RecoveryHeadError(f"heads.yaml is unreadable: {main_error}") from main_error
        return RecoveryHeads.empty(self.identity.source_fingerprint)

    def _read_main_heads_unlocked(self) -> RecoveryHeads:
        ensure_path_not_reparse_point(self.heads_path)
        if not self.heads_path.is_file():
            raise RecoveryHeadError("main heads.yaml does not exist")
        try:
            heads = RecoveryHeads.from_payload(read_yaml(self.heads_path))
        except RecoveryHeadError:
            raise
        except Exception as exc:
            raise RecoveryHeadError(f"main heads.yaml is unreadable: {exc}") from exc
        self._validate_heads_identity(heads)
        return heads

    def _latest_verified_head_backup_unlocked(self) -> RecoveryHeads | None:
        readable: list[RecoveryHeads] = []
        for backup in sorted(self.store_root.glob("heads.yaml.backup-*")):
            ensure_path_not_reparse_point(backup)
            try:
                if self._has_verified_retirement_marker(backup):
                    continue
                payload = read_yaml(backup)
                heads = RecoveryHeads.from_payload(payload)
                self._validate_heads_identity(heads)
                self._validate_head_references(
                    heads,
                    context="head backup",
                )
            except Exception as exc:
                raise RecoveryHeadError(
                    f"head backup cannot be verified: {backup}"
                ) from exc
            readable.append(heads)
        if not readable:
            return None
        newest_revision = max(heads.revision for heads in readable)
        newest = [heads for heads in readable if heads.revision == newest_revision]
        if any(heads != newest[0] for heads in newest[1:]):
            raise RecoveryHeadError(
                "head backups disagree at the newest readable revision"
            )
        return newest[0]

    def _validate_heads_identity(self, heads: RecoveryHeads) -> None:
        try:
            require_schema({"schema": heads.schema}, _HEADS_SCHEMA, source="heads.yaml")
        except ValueError as error:
            raise RecoveryHeadError(str(error)) from error
        if heads.source_fingerprint != self.identity.source_fingerprint:
            raise RecoveryHeadError("heads source fingerprint does not match store ownership")
        for descriptor in (
            heads.autosave,
            heads.previous_autosave,
            heads.manual,
        ):
            if (
                descriptor is not None
                and descriptor.source_fingerprint != self.identity.source_fingerprint
            ):
                raise RecoveryHeadError(
                    "head descriptor source fingerprint does not match store ownership"
                )

    def _refuse_damaged_current_heads(self, heads: RecoveryHeads) -> None:
        """Verify every generation referenced by ``heads`` before replacement, wrapping
        non-ownership read failures in :exc:`DamagedWorkingCopy` while preserving
        :exc:`RecoveryOwnershipError`.
        """

        for kind, descriptor in (
            ("latest autosaved draft", heads.autosave),
            ("previous autosaved draft", heads.previous_autosave),
            ("last explicitly saved draft", heads.manual),
        ):
            if descriptor is None:
                continue
            try:
                self._confirm_generation_descriptor(descriptor, context="current heads")
            except RecoveryGenerationError as exc:
                if isinstance(exc.__cause__, RecoveryOwnershipError):
                    # A copy that belongs to another image or store is not
                    # damage the person can repair by restoring it; it is
                    # refused as the ownership mismatch it is.
                    raise
                raise DamagedWorkingCopy.of(self.store_root, kind, descriptor) from exc

    def _validate_head_references(
        self,
        heads: RecoveryHeads,
        *,
        context: str,
    ) -> None:
        for descriptor in (
            heads.autosave,
            heads.previous_autosave,
            heads.manual,
        ):
            if descriptor is not None:
                self._confirm_generation_descriptor(
                    descriptor,
                    context=context,
                )

    def _write_heads_unlocked(
        self,
        prior: RecoveryHeads,
        intended: RecoveryHeads,
    ) -> None:
        backup: Path | None = None
        if self.heads_path.exists():
            backup = self.store_root / (
                f"heads.yaml.backup-{prior.revision}-{uuid.uuid4().hex}"
            )
            _write_yaml_file(backup, prior.to_payload(), backend=self.backend)
        _write_yaml_file(self.heads_path, intended.to_payload(), backend=self.backend)
        readback: RecoveryHeads | None = None
        last_read_error: Exception | None = None
        for _attempt in range(3):
            try:
                readback = self._read_main_heads_unlocked()
            except Exception as exc:
                last_read_error = exc
                continue
            break
        if readback is None:
            self._restore_prior_heads_unlocked(prior)
            raise RecoveryHeadError(
                "heads.yaml readback failed after durable replacement; prior "
                f"authority was durably rolled back: {last_read_error}"
            ) from last_read_error
        if readback != intended:
            self._restore_prior_heads_unlocked(prior)
            raise RecoveryHeadError(
                "heads.yaml readback did not match intended heads; prior authority "
                "was durably rolled back"
            )
        try:
            for descriptor in (
                readback.autosave,
                readback.previous_autosave,
                readback.manual,
            ):
                if descriptor is not None:
                    self._confirm_generation_descriptor(
                        descriptor,
                        context="promoted head",
                    )
        except Exception as verification_error:
            self._restore_prior_heads_unlocked(prior)
            raise RecoveryHeadError(
                "promoted head generation verification failed; prior authority "
                "was durably rolled back"
            ) from verification_error
        if backup is not None:
            try:
                self._retire_head_backup_unlocked(
                    backup,
                    retired_revision=prior.revision,
                )
            except (OSError, DurabilityCapabilityError):
                # The new head is already durably verified. A readable backup
                # remains a protected reference until a later retirement pass.
                pass

    def _restore_prior_heads_unlocked(self, prior: RecoveryHeads) -> None:
        try:
            self._assert_owned()
            _write_yaml_file(
                self.heads_path,
                prior.to_payload(),
                backend=self.backend,
            )
            self._assert_owned()
            restored = self._read_main_heads_unlocked()
            if restored != prior:
                raise RecoveryHeadError(
                    "restored heads.yaml did not match the prior authority"
                )
            self._validate_head_references(
                restored,
                context="restored prior heads",
            )
            self._assert_owned()
        except Exception as rollback_error:
            raise RecoveryHeadError(
                "prior heads could not be durably restored; recovery authority may "
                f"be indeterminate: {rollback_error}"
            ) from rollback_error

    def _write_generation(
        self,
        snapshot: WorkingAnnotationSnapshot,
        *,
        key: object,
    ) -> GenerationDescriptor:
        self._validate_snapshot_identity(snapshot)
        required_bytes = _required_generation_bytes(snapshot)
        if self.available_bytes() < required_bytes:
            raise OSError(
                "insufficient free space for a complete recovery generation "
                f"(required={required_bytes})"
            )
        generation_id = _new_generation_id(key)
        temporary = self.generations_root / (
            f".{generation_id}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        )
        target = self.generations_root / generation_id
        promoted = False
        try:
            ensure_directory_durably(temporary, backend=self.backend)
            written = write_and_read_back_working_annotation_snapshot_directory(
                temporary, snapshot
            )
            self.write_generation_ownership(
                temporary / "ownership.yaml",
                generation_id,
            )
            # ``written`` is the one whole read of the new copy: every array
            # was decoded, checked against the manifest just written and
            # compared with ``snapshot``.
            descriptor = self._descriptor_from_generation(
                temporary,
                written,
                generation_id=generation_id,
                captured_at_utc=snapshot.saved_at.isoformat(),
            )
            self._validate_snapshot_identity(written)
            if datetime.fromisoformat(descriptor.captured_at_utc) != written.saved_at:
                raise RecoveryGenerationError(
                    "temporary generation captured timestamp does not match the saved generation"
                )
            self._confirm_generation_records_at(
                temporary,
                descriptor,
                context="temporary generation ownership",
            )
            flush_tree_required(temporary, backend=self.backend)
            promote_tree_durably(temporary, target, backend=self.backend)
            promoted = True
            self._confirm_generation_records_at(
                target,
                descriptor,
                context="promoted generation",
            )
            self._generations_read_whole[generation_id] = descriptor
            return descriptor
        except Exception:
            if not promoted and temporary.exists():
                shutil.rmtree(temporary)
            raise

    def _descriptor_from_generation(
        self,
        path: Path,
        snapshot: WorkingAnnotationSnapshot,
        *,
        generation_id: str,
        captured_at_utc: str,
    ) -> GenerationDescriptor:
        ownership = _read_generation_ownership(path / "ownership.yaml")
        return GenerationDescriptor(
            generation_id=generation_id,
            captured_at_utc=_aware_timestamp(captured_at_utc, "captured_at_utc"),
            manifest_sha256=sha256_of_file(path / "working.yaml"),
            source_fingerprint=self.identity.source_fingerprint,
            inventory=snapshot.instance_inventory(),
            fencing_token=_head_text(
                ownership["fencing_token"],
                "generation fencing_token",
            ),
        )

    def _descriptor_for_generation(
        self,
        heads: RecoveryHeads,
        generation_id: str,
    ) -> GenerationDescriptor:
        for descriptor in (
            heads.autosave,
            heads.previous_autosave,
            heads.manual,
        ):
            if descriptor is not None and descriptor.generation_id == generation_id:
                return descriptor
        raise RecoveryGenerationError(
            f"generation {generation_id!r} is not referenced by current heads"
        )

    def _validate_snapshot_identity(self, snapshot: WorkingAnnotationSnapshot) -> None:
        if snapshot.source_fingerprint != self.identity.source_fingerprint:
            raise RecoveryOwnershipError(
                "snapshot source fingerprint does not match recovery store"
            )
        if snapshot.working_key != self.identity.working_key:
            raise RecoveryOwnershipError("snapshot working key does not match recovery store")
        expected_paths = {
            role: file_identity.resolved_path
            for role, file_identity in self.identity.files.items()
        }
        if dict(snapshot.source_paths) != expected_paths:
            raise RecoveryOwnershipError(
                "snapshot source paths do not match recovery source identity"
            )

    def _validate_generation_descriptor(
        self,
        descriptor: GenerationDescriptor,
        *,
        context: str,
    ) -> WorkingAnnotationSnapshot:
        path = self.generations_root / descriptor.generation_id
        self._generations_read_whole.pop(descriptor.generation_id, None)
        snapshot = self._validate_generation_descriptor_at(
            path,
            descriptor,
            context=context,
        )
        self._generations_read_whole[descriptor.generation_id] = descriptor
        return snapshot

    def _confirm_generation_descriptor(
        self,
        descriptor: GenerationDescriptor,
        *,
        context: str,
    ) -> None:
        """Verify ``descriptor``'s generation, re-reading arrays only if not already
        read whole against the same descriptor by this store. Otherwise, re-checks
        ownership and ``working.yaml`` SHA-256.
        """

        if self._generations_read_whole.get(descriptor.generation_id) != descriptor:
            self._validate_generation_descriptor(descriptor, context=context)
            return
        try:
            self._confirm_generation_records_at(
                self.generations_root / descriptor.generation_id,
                descriptor,
                context=context,
            )
        except RecoveryGenerationError:
            self._generations_read_whole.pop(descriptor.generation_id, None)
            raise

    def _confirm_generation_records_at(
        self,
        path: Path,
        descriptor: GenerationDescriptor,
        *,
        context: str,
    ) -> None:
        """Check a copy's folder, ownership record and manifest digest, not its arrays."""

        try:
            ensure_path_not_reparse_point(path)
            if not path.is_dir():
                raise RecoveryGenerationError(f"{context} directory does not exist: {path}")
            _validate_ownership_payload(
                _read_generation_ownership(path / "ownership.yaml"),
                self.identity,
                store_key=self.store_key,
                generation_id=descriptor.generation_id,
                fencing_token=descriptor.fencing_token,
            )
            if sha256_of_file(path / "working.yaml") != descriptor.manifest_sha256:
                raise RecoveryGenerationError(
                    f"{context} working manifest digest does not match its descriptor"
                )
            if descriptor.source_fingerprint != self.identity.source_fingerprint:
                raise RecoveryGenerationError(
                    f"{context} descriptor source fingerprint does not match ownership"
                )
        except RecoveryGenerationError:
            raise
        except Exception as exc:
            raise RecoveryGenerationError(f"{context} is invalid: {exc}") from exc

    def _validate_generation_descriptor_at(
        self,
        path: Path,
        descriptor: GenerationDescriptor,
        *,
        context: str,
    ) -> WorkingAnnotationSnapshot:
        try:
            ensure_path_not_reparse_point(path)
            if not path.is_dir():
                raise RecoveryGenerationError(f"{context} directory does not exist: {path}")
            ownership = _read_generation_ownership(path / "ownership.yaml")
            _validate_ownership_payload(
                ownership,
                self.identity,
                store_key=self.store_key,
                generation_id=descriptor.generation_id,
                fencing_token=descriptor.fencing_token,
            )
            snapshot = read_working_annotation_snapshot(path)
            self._validate_snapshot_identity(snapshot)
            manifest_sha256 = sha256_of_file(path / "working.yaml")
            if manifest_sha256 != descriptor.manifest_sha256:
                raise RecoveryGenerationError(
                    f"{context} working manifest digest does not match its descriptor"
                )
            if not _inventory_is_that_of(descriptor.inventory, snapshot):
                raise RecoveryGenerationError(
                    f"{context} annotation inventory does not match its descriptor"
                )
            if descriptor.source_fingerprint != self.identity.source_fingerprint:
                raise RecoveryGenerationError(
                    f"{context} descriptor source fingerprint does not match ownership"
                )
            if datetime.fromisoformat(descriptor.captured_at_utc) != snapshot.saved_at:
                raise RecoveryGenerationError(
                    f"{context} captured timestamp does not match the saved generation"
                )
            return snapshot
        except RecoveryGenerationError:
            raise
        except Exception as exc:
            raise RecoveryGenerationError(f"{context} is invalid: {exc}") from exc


UNFINISHED_GENERATION_SUFFIX = ".unfinished"
"""Beside a generation folder ``<id>``, a file ``.<id>.unfinished`` marks it as
left by a working-copy save whose heads were never written. Only the store's
own write path makes this marker, and only for a generation the heads do not
name, so the start-up repair can remove the generation without the store's
lock."""


def unfinished_generation_marker(generation_dir: Path) -> Path:
    """The marker file that says ``generation_dir`` was left by a save that never finished."""

    return generation_dir.parent / f".{generation_dir.name}{UNFINISHED_GENERATION_SUFFIX}"


def allocate_recovery_store(
    workspace_root: str | Path,
    identity: RecoverySourceIdentity,
    *,
    backend: DurabilityBackend | None = None,
) -> Path:
    """Allocate and durably initialize a recovery store directory for ``identity`` under
    ``workspace_root/working-annotations/``.

    Uses ``identity.working_key`` if free or already owned by ``identity``, falling
    back to ``source-<source_fingerprint>`` on key collision. Raises
    :exc:`RecoveryOwnershipError` if both candidates belong to other sources or
    ``identity`` is invalid, :exc:`RecoveryHeadError` on malformed identity fields,
    and :exc:`DurabilityCapabilityError` on durable creation failure.
    """

    _validate_identity(identity)
    parent = Path(workspace_root) / "working-annotations"
    ensure_directory_durably(parent, backend=backend)
    candidates = (
        parent / identity.working_key,
        parent / f"source-{identity.source_fingerprint}",
    )
    for candidate in candidates:
        ensure_path_not_reparse_point(candidate)
        if candidate.exists():
            try:
                _read_and_validate_store_ownership(candidate, identity)
            except RecoveryOwnershipError:
                continue
            return candidate
        temporary = parent / f".{candidate.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        try:
            ensure_directory_durably(temporary, backend=backend)
            _write_yaml_file(
                temporary / "ownership.yaml",
                _ownership_payload(
                    identity,
                    store_key=candidate.name,
                    schema=_STORE_OWNERSHIP_SCHEMA,
                ),
                backend=backend,
            )
            flush_tree_required(temporary, backend=backend)
            promote_tree_durably(temporary, candidate, backend=backend)
            return candidate
        except DurabilityCapabilityError:
            if temporary.exists() and candidate.exists():
                shutil.rmtree(temporary)
                try:
                    _read_and_validate_store_ownership(candidate, identity)
                except RecoveryOwnershipError:
                    continue
                return candidate
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
    raise RecoveryOwnershipError(
        "short and full recovery store keys are owned by different fingerprints"
    )


@contextmanager
def acquire_recovery_stores(
    workspace_root: str | Path,
    identities: Sequence[RecoverySourceIdentity],
    *,
    backend: DurabilityBackend | None = None,
) -> Iterator[tuple[RecoveryStore, ...]]:
    """Allocate and acquire edit locks and head locks for ``identities`` in sorted
    store-folder order to prevent deadlocks, yielding open :class:`RecoveryStore`
    instances and releasing all locks on exit.

    Raises :exc:`RecoveryStoreLockedError` if any lock is contended or requires
    different-host lease confirmation.
    """

    allocated = [
        (allocate_recovery_store(workspace_root, identity, backend=backend), identity)
        for identity in identities
    ]
    allocated.sort(key=lambda item: item[0].name)
    with ExitStack() as stack:
        stores: list[RecoveryStore] = []
        for store_root, identity in allocated:
            acquired = SourceEditLock.try_acquire(store_root, identity)
            if isinstance(acquired, SourceLockUnavailable):
                raise RecoveryStoreLockedError(acquired.reason)
            if isinstance(acquired, DifferentHostLeaseConfirmationRequired):
                acquired.cancel()
                raise RecoveryStoreLockedError(
                    "different-host recovery lease requires explicit confirmation"
                )
            source_lock = stack.enter_context(acquired)
            stores.append(
                RecoveryStore(
                    store_root,
                    identity,
                    source_lock,
                    backend=backend,
                )
            )
        for store in stores:
            stack.enter_context(store._executor._transaction_lock)
        yield tuple(stores)


def _ownership_payload(
    identity: RecoverySourceIdentity,
    *,
    store_key: str,
    schema: str,
    generation_id: str | None = None,
    fencing_token: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": schema,
        "source_fingerprint": identity.source_fingerprint,
        "store_key": store_key,
        "working_key": identity.working_key,
        "fov_identity": identity.fov_identity,
        "files": {
            role: {
                "role": file_identity.role,
                "resolved_path": file_identity.resolved_path,
                "size_bytes": file_identity.size_bytes,
                "sha256": file_identity.sha256,
            }
            for role, file_identity in sorted(identity.files.items())
        },
    }
    if generation_id is not None:
        payload["generation_id"] = generation_id
    if fencing_token is not None:
        payload["fencing_token"] = fencing_token
    return payload


def _read_and_validate_store_ownership(
    store_root: Path,
    identity: RecoverySourceIdentity,
) -> Mapping[str, object]:
    ownership_path = store_root / "ownership.yaml"
    ensure_path_not_reparse_point(ownership_path)
    try:
        payload = _strict_mapping(
            read_yaml(ownership_path),
            _STORE_OWNERSHIP_FIELDS,
            "store ownership",
        )
        try:
            require_schema(payload, _STORE_OWNERSHIP_SCHEMA, source=ownership_path)
        except ValueError as error:
            raise RecoveryOwnershipError(str(error)) from error
        _validate_ownership_payload(
            payload,
            identity,
            store_key=store_root.name,
        )
        return payload
    except RecoveryOwnershipError:
        raise
    except Exception as exc:
        raise RecoveryOwnershipError(
            f"store ownership is unreadable: {ownership_path}"
        ) from exc


def _unreadable_matching_ownership_error(
    store_root: Path,
    ownership_path: Path,
    payload: Mapping[str, object] | None,
) -> RecoveryOwnershipError:
    """Build the ownership refusal for an unreadable matching store:
    :exc:`CiliaMLWorkingCopyRefused` (naming the store folder) when ``schema`` starts
    with ``ciliaml-``, else :exc:`RecoveryOwnershipError`.
    """
    schema = payload.get("schema") if payload is not None else None
    if not (isinstance(schema, str) and schema.startswith("ciliaml-")):
        return RecoveryOwnershipError(
            f"matching recovery ownership is unreadable: {ownership_path}"
        )
    return CiliaMLWorkingCopyRefused(
        f"CiliaML's saved copy of this image's annotations is not opened, because "
        f"{CILIAML_RECORD_REFUSAL}; to open the image from its own files, close "
        f"CiliaSCOPE and move the folder {store_root} out of the workspace, which leaves "
        "CiliaML's files untouched."
    )


def find_recovery_store_identity(
    workspace_root: str | Path,
    source_fingerprint: str,
) -> tuple[Path, RecoverySourceIdentity] | None:
    """Locate the unique non-hidden store under ``workspace_root/working-annotations/``
    owning ``source_fingerprint``, returning ``(store_root, identity)`` or ``None``.

    Raises :exc:`CiliaMLWorkingCopyRefused` for a CiliaML store,
    :exc:`RecoveryOwnershipError` if ownership is unreadable/invalid or multiple
    stores match, and ``TypeError`` / ``ValueError`` for an invalid SHA-256
    fingerprint.
    """

    require_sha256(source_fingerprint, "source_fingerprint")
    parent = Path(workspace_root) / "working-annotations"
    if not parent.is_dir():
        return None
    matches: list[tuple[Path, RecoverySourceIdentity]] = []
    for store_root in sorted(parent.iterdir(), key=lambda path: path.name):
        if store_root.name.startswith("."):
            # A store is written under a hidden temporary name and renamed
            # once it is whole. One still under that name was cut off by a
            # power loss; its ownership record names the store it was to
            # become, and it holds no working copy.
            continue
        ownership_path = store_root / "ownership.yaml"
        if not store_root.is_dir() or not ownership_path.is_file():
            continue
        payload: Mapping[str, object] | None = None
        try:
            payload = _strict_mapping(
                read_yaml(ownership_path),
                _STORE_OWNERSHIP_FIELDS,
                "store ownership",
            )
            if payload["source_fingerprint"] != source_fingerprint:
                continue
            raw_files = payload["files"]
            if not isinstance(raw_files, Mapping) or not raw_files:
                raise RecoveryOwnershipError("store ownership files are missing")
            files: dict[str, SourceFileIdentity] = {}
            for role, raw_file in raw_files.items():
                if not isinstance(role, str):
                    raise RecoveryOwnershipError("store ownership file role is invalid")
                record = _strict_mapping(
                    raw_file,
                    _FILE_IDENTITY_FIELDS,
                    "store ownership file",
                )
                files[role] = SourceFileIdentity(
                    role=_head_text(record["role"], "role"),
                    resolved_path=_head_text(
                        record["resolved_path"],
                        "resolved_path",
                    ),
                    size_bytes=int(record["size_bytes"]),
                    sha256=_head_sha256(record["sha256"], "sha256"),
                )
            identity = RecoverySourceIdentity(
                source_fingerprint=source_fingerprint,
                working_key=_head_text(payload["working_key"], "working_key"),
                fov_identity=(
                    None
                    if payload["fov_identity"] is None
                    else _head_text(payload["fov_identity"], "fov_identity")
                ),
                files=files,
            )
            _read_and_validate_store_ownership(store_root, identity)
        except Exception as exc:
            raise _unreadable_matching_ownership_error(
                store_root, ownership_path, payload,
            ) from exc
        matches.append((store_root, identity))
    if len(matches) > 1:
        raise RecoveryOwnershipError(
            "multiple recovery stores claim the same full source fingerprint"
        )
    return matches[0] if matches else None


def recovery_fingerprint_for_package_manifest(
    workspace_root: str | Path,
    manifest_path: str | Path,
) -> str | None:
    """Find the unique ``source_fingerprint`` among non-hidden stores whose
    ``ownership.yaml`` records ``manifest_path`` under
    ``files.package_manifest.resolved_path`` (case-normalized), or ``None`` if none
    or multiple fingerprints match.

    Matches by path only (since package manifests rewrite in place) and skips
    unreadable ownership records.
    """

    parent = Path(workspace_root) / "working-annotations"
    if not parent.is_dir():
        return None
    wanted = os.path.normcase(str(Path(manifest_path).resolve()))
    fingerprints: set[str] = set()
    for store_root in sorted(parent.iterdir(), key=lambda path: path.name):
        ownership_path = store_root / "ownership.yaml"
        if store_root.name.startswith(".") or not ownership_path.is_file():
            continue
        try:
            payload = read_yaml(ownership_path)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not isinstance(payload, Mapping):
            continue
        files = payload.get("files")
        manifest = files.get("package_manifest") if isinstance(files, Mapping) else None
        recorded = manifest.get("resolved_path") if isinstance(manifest, Mapping) else None
        fingerprint = payload.get("source_fingerprint")
        if (
            isinstance(recorded, str)
            and isinstance(fingerprint, str)
            and os.path.normcase(recorded) == wanted
        ):
            fingerprints.add(fingerprint)
    return fingerprints.pop() if len(fingerprints) == 1 else None


def _read_generation_ownership(path: Path) -> Mapping[str, object]:
    ensure_path_not_reparse_point(path)
    payload = _strict_mapping(
        read_yaml(path),
        _GENERATION_OWNERSHIP_FIELDS,
        "generation ownership",
    )
    try:
        require_schema(payload, _GENERATION_OWNERSHIP_SCHEMA, source=path)
    except ValueError as error:
        raise RecoveryOwnershipError(str(error)) from error
    return payload


def _validate_ownership_payload(
    payload: Mapping[str, object],
    identity: RecoverySourceIdentity,
    *,
    store_key: str,
    generation_id: str | None = None,
    fencing_token: str | None = None,
) -> None:
    expected = _ownership_payload(
        identity,
        store_key=store_key,
        schema=(
            _GENERATION_OWNERSHIP_SCHEMA
            if generation_id is not None
            else _STORE_OWNERSHIP_SCHEMA
        ),
        generation_id=generation_id,
        fencing_token=fencing_token,
    )
    if dict(payload) != expected:
        raise RecoveryOwnershipError("ownership manifest does not match source identity")


def _write_yaml_file(
    path: Path,
    payload: Mapping[str, object],
    *,
    backend: DurabilityBackend | None,
) -> None:
    ensure_path_not_reparse_point(path)
    ensure_directory_durably(path.parent, backend=backend)
    text = yaml.safe_dump(dict(payload), sort_keys=True, allow_unicode=True)
    write_file_durably(path, text.encode("utf-8"), backend=backend)


def _strict_mapping(
    payload: object,
    expected_fields: set[str],
    noun: str,
) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise RecoveryHeadError(f"{noun} must contain a mapping")
    actual = set(payload)
    if actual != expected_fields:
        missing = sorted(expected_fields - actual)
        extra = sorted(actual - expected_fields)
        raise RecoveryHeadError(
            f"{noun} fields mismatch: missing={missing}, extra={extra}"
        )
    return payload


def _validate_identity(identity: RecoverySourceIdentity) -> None:
    _head_sha256(identity.source_fingerprint, "source_fingerprint")
    _head_text(identity.working_key, "working_key")
    if Path(identity.working_key).name != identity.working_key:
        raise RecoveryOwnershipError("working_key must be one safe path component")
    if not identity.files:
        raise RecoveryOwnershipError("recovery source identity must contain source files")
    for role, file_identity in identity.files.items():
        if role != file_identity.role:
            raise RecoveryOwnershipError("source file role key does not match its record")
        _source_file_identity_payload(file_identity)


def _source_file_identity_payload(identity: SourceFileIdentity) -> dict[str, object]:
    _head_text(identity.role, "source file role")
    _head_text(identity.resolved_path, "source resolved path")
    if identity.size_bytes < 0:
        raise RecoveryOwnershipError("source byte size must be non-negative")
    _head_sha256(identity.sha256, "source file sha256")
    return {
        "role": identity.role,
        "resolved_path": identity.resolved_path,
        "size_bytes": identity.size_bytes,
        "sha256": identity.sha256,
    }


def _inventory_to_payload(inventory: WorkingAnnotationInventory) -> dict[str, object]:
    return {
        "cilia": inventory.cilia,
        "nuclei": inventory.nuclei,
        "links": inventory.links,
        "cilium_is_semantic": inventory.cilium_is_semantic,
    }


def _inventory_is_that_of(
    recorded: WorkingAnnotationInventory, snapshot: WorkingAnnotationSnapshot
) -> bool:
    """Return whether ``recorded`` matches ``snapshot.instance_inventory()``, accepting
    ``recorded.links`` equal to either linked-parent count or total
    ``len(snapshot.parent_links)``.
    """

    counted = snapshot.instance_inventory()
    return (
        recorded.cilia == counted.cilia
        and recorded.nuclei == counted.nuclei
        and recorded.cilium_is_semantic == counted.cilium_is_semantic
        and recorded.links in (counted.links, len(snapshot.parent_links))
    )


def _inventory_from_payload(payload: object) -> WorkingAnnotationInventory:
    mapping = _strict_mapping(payload, _INVENTORY_FIELDS, "generation inventory")
    counts: dict[str, int] = {}
    for name in ("cilia", "nuclei", "links"):
        value = mapping[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RecoveryHeadError(f"inventory {name} must be a non-negative integer")
        counts[name] = value
    semantic = mapping["cilium_is_semantic"]
    if not isinstance(semantic, bool):
        raise RecoveryHeadError("inventory cilium_is_semantic must be boolean")
    return WorkingAnnotationInventory(
        cilia=counts["cilia"],
        nuclei=counts["nuclei"],
        links=counts["links"],
        cilium_is_semantic=semantic,
    )


def _optional_descriptor_payload(
    descriptor: GenerationDescriptor | None,
) -> dict[str, object] | None:
    return None if descriptor is None else descriptor.to_payload()


def _optional_descriptor(payload: object) -> GenerationDescriptor | None:
    return None if payload is None else GenerationDescriptor.from_payload(payload)


def _head_text(value: object, field: str) -> str:
    """Recovery-head text: the shared rule, reported as a recovery error."""

    try:
        return require_text(value, field)
    except (TypeError, ValueError) as exc:
        raise RecoveryHeadError(str(exc)) from exc


def _head_optional_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _head_text(value, field)


def _head_sha256(value: object, field: str) -> str:
    try:
        return require_sha256(value, field)
    except (TypeError, ValueError) as exc:
        raise RecoveryHeadError(str(exc)) from exc


def _aware_timestamp(value: object, field: str) -> str:
    text = _head_text(value, field)
    try:
        timestamp = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RecoveryHeadError(f"{field} must be an ISO-8601 timestamp") from exc
    if timestamp.tzinfo is None:
        raise RecoveryHeadError(f"{field} must be timezone-aware")
    return text


def _validate_generation_id(generation_id: str) -> None:
    if Path(generation_id).name != generation_id or generation_id.startswith("."):
        raise RecoveryHeadError("generation_id must be one visible path component")


def _new_generation_id(key: object) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    key_digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:8]
    return f"{timestamp}-{key_digest}-{uuid.uuid4().hex}"


def _required_generation_bytes(snapshot: WorkingAnnotationSnapshot) -> int:
    seen: set[int] = set()

    def size(value: object) -> int:
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        if isinstance(value, np.ndarray):
            return int(value.nbytes) + 4096
        if isinstance(value, np.generic):
            return int(value.nbytes)
        if isinstance(value, str):
            return len(
                yaml.safe_dump(value, allow_unicode=True).encode("utf-8")
            ) + 16
        if isinstance(value, (bytes, bytearray, memoryview)):
            return len(
                yaml.safe_dump(bytes(value), allow_unicode=True).encode("utf-8")
            ) + 16
        if value is None or isinstance(value, (bool, int, float, datetime, Path)):
            return 32
        if isinstance(value, Mapping):
            return 64 + sum(size(key) + size(item) + 32 for key, item in value.items())
        if isinstance(value, (tuple, list, set, frozenset)):
            return 64 + sum(size(item) + 16 for item in value)
        if is_dataclass(value):
            return 64 + sum(
                size(descriptor.name) + size(getattr(value, descriptor.name))
                for descriptor in fields(value)
            )
        return len(repr(value).encode("utf-8")) + 32

    payload_bytes = size(snapshot)
    return payload_bytes * 2 + _MINIMUM_TRANSACTION_OVERHEAD_BYTES


def head_generation_ids(heads: RecoveryHeads) -> set[str]:
    """Generation ids the autosave, previous-autosave and manual heads name."""
    return {
        descriptor.generation_id
        for descriptor in (heads.autosave, heads.previous_autosave, heads.manual)
        if descriptor is not None
    }


__all__ = [
    "AUTOSAVE_SUPERSEDED_REASON",
    "AutosaveSuperseded",
    "CiliaMLWorkingCopyRefused",
    "GenerationDescriptor",
    "HeadTransactionExecutor",
    "RecoveryGenerationError",
    "RecoveryHeadError",
    "RecoveryHeads",
    "RecoveryOwnershipError",
    "RecoverySelection",
    "RecoveryStore",
    "RecoveryStoreError",
    "RecoveryStoreLockedError",
    "acquire_recovery_stores",
    "allocate_recovery_store",
    "find_recovery_store_identity",
    "recovery_fingerprint_for_package_manifest",
    "head_generation_ids",
]
