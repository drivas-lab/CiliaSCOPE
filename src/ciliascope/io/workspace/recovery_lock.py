"""Per-store exclusive OS edit locks (``edit.lock`` via ``msvcrt.locking`` on Windows or
``flock`` on POSIX), diagnostic ``lease.yaml`` records, and fencing-token validation.

Takeover of a lease left by another host requires explicit consent
(:class:`DifferentHostLeaseConfirmationRequired`) and archives the superseded lease
under ``archive/``.
"""

from __future__ import annotations

import errno
import os
import socket
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import psutil
import yaml

from ciliascope.contracts.serde import require_schema
from ciliascope.io.yaml_files import read_yaml, read_yaml_bytes
from ciliascope.contracts.validators import require_sha256, require_text
from ciliascope.io.workspace.durable_fs import (
    DurabilityCapabilityError,
    ensure_directory_durably,
    ensure_path_not_reparse_point,
    write_file_durably,
)
from ciliascope.io.package.source_fingerprints import RecoverySourceIdentity

_LEASE_SCHEMA = "ciliascope-recovery-source-lease-v1"
_LEASE_FIELDS = {
    "schema",
    "source_fingerprint",
    "host_id",
    "process_id",
    "process_create_time",
    "session_id",
    "acquired_at_utc",
    "fencing_token",
}
# Name prefixes of the lease records kept in a store's ``archive/`` when its
# edit lock is taken over an earlier lease: a readable lease as it was, or the
# verbatim bytes of one that could not be read. Both are files.
STALE_LEASE_PREFIX = "stale-lease-"
UNREADABLE_LEASE_PREFIX = "unreadable-lease-"


class SourceLockOwnershipError(RuntimeError):
    """The caller no longer owns the edit lock or supplied a stale fence."""


class SourceLeaseMetadataError(ValueError):
    """A diagnostic lease cannot be parsed without guessing."""


@dataclass(frozen=True)
class SourceLease:
    """Diagnostic record of the current edit-lock holder stored in ``lease.yaml``.

    ``from_payload`` requires the exact lease field set, schema, SHA-256
    ``source_fingerprint``, non-empty text fields, timezone-aware ISO-8601
    ``acquired_at_utc``, integer ``process_id``, and numeric ``process_create_time``.
    Raises :exc:`SourceLeaseMetadataError` (or ``ValueError`` for invalid ISO-8601)
    otherwise.
    """

    source_fingerprint: str
    host_id: str
    process_id: int
    process_create_time: float
    session_id: str
    acquired_at_utc: str
    fencing_token: str

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": _LEASE_SCHEMA,
            "source_fingerprint": self.source_fingerprint,
            "host_id": self.host_id,
            "process_id": self.process_id,
            "process_create_time": self.process_create_time,
            "session_id": self.session_id,
            "acquired_at_utc": self.acquired_at_utc,
            "fencing_token": self.fencing_token,
        }

    @classmethod
    def from_payload(cls, payload: object) -> SourceLease:
        if not isinstance(payload, dict):
            raise SourceLeaseMetadataError("lease.yaml must contain a mapping")
        actual_fields = set(payload)
        if actual_fields != _LEASE_FIELDS:
            missing = sorted(_LEASE_FIELDS - actual_fields)
            extra = sorted(actual_fields - _LEASE_FIELDS)
            raise SourceLeaseMetadataError(
                f"lease.yaml fields mismatch: missing={missing}, extra={extra}"
            )
        try:
            require_schema(payload, _LEASE_SCHEMA, source="lease.yaml")
        except ValueError as error:
            raise SourceLeaseMetadataError(str(error)) from error
        fingerprint = _lease_sha256(payload["source_fingerprint"], "source_fingerprint")
        host_id = _lease_text(payload["host_id"], "host_id")
        session_id = _lease_text(payload["session_id"], "session_id")
        acquired_at_utc = _lease_text(payload["acquired_at_utc"], "acquired_at_utc")
        acquired_at = datetime.fromisoformat(acquired_at_utc)
        if acquired_at.tzinfo is None:
            raise SourceLeaseMetadataError("acquired_at_utc must be timezone-aware")
        fencing_token = _lease_text(payload["fencing_token"], "fencing_token")
        process_id = payload["process_id"]
        if isinstance(process_id, bool) or not isinstance(process_id, int):
            raise SourceLeaseMetadataError("process_id must be an integer")
        process_create_time = payload["process_create_time"]
        if isinstance(process_create_time, bool) or not isinstance(
            process_create_time, (int, float)
        ):
            raise SourceLeaseMetadataError("process_create_time must be numeric")
        return cls(
            source_fingerprint=fingerprint,
            host_id=host_id,
            process_id=process_id,
            process_create_time=float(process_create_time),
            session_id=session_id,
            acquired_at_utc=acquired_at_utc,
            fencing_token=fencing_token,
        )


@dataclass(frozen=True)
class SourceLockUnavailable:
    """Another process holds the edit lock; ``lease`` names it when its lease could be read."""

    lease: SourceLease | None
    reason: str = "FOV open in another CiliaSCOPE session"


class _HeldFileLock:
    def __init__(self, path: Path, handle: BinaryIO) -> None:
        self.path = path
        self._handle = handle
        self._released = False

    @classmethod
    def try_acquire(cls, path: Path) -> _HeldFileLock | None:
        ensure_path_not_reparse_point(path, capability="exclusive_lock")
        handle: BinaryIO | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+b", buffering=0)
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
                os.fsync(handle.fileno())
            handle.seek(0)
        except DurabilityCapabilityError:
            raise
        except OSError as exc:
            if handle is not None:
                handle.close()
            raise _exclusive_lock_capability_error(path, exc) from exc
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            if _is_lock_contention(exc):
                return None
            raise _exclusive_lock_capability_error(path, exc) from exc
        return cls(path, handle)

    def assert_open(self) -> None:
        if self._released or self._handle.closed:
            raise SourceLockOwnershipError("source edit lock has been released")

    def release(self) -> None:
        if self._released:
            return
        try:
            self._handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._released = True
            self._handle.close()


class SourceEditLock:
    """One held OS lock paired with the current diagnostic lease and fence."""

    def __init__(
        self,
        store_root: Path,
        identity: RecoverySourceIdentity,
        lease: SourceLease,
        held_lock: _HeldFileLock,
    ) -> None:
        self.store_root = store_root
        self.identity = identity
        self.lease = lease
        self._held_lock = held_lock

    @classmethod
    def try_acquire(
        cls,
        store_root: Path,
        identity: RecoverySourceIdentity,
    ) -> SourceLockAcquisition:
        """Try to lock a store without waiting. Report contention or a prior lease from
        another host for confirmation. Archive a superseded lease before recording
        ownership. Refuse a lease for a different source.
        """
        root = Path(store_root)
        ensure_path_not_reparse_point(root, capability="exclusive_lock")
        ensure_directory_durably(root)
        held_lock = _HeldFileLock.try_acquire(root / "edit.lock")
        if held_lock is None:
            return SourceLockUnavailable(lease=_read_lease_if_valid(root / "lease.yaml"))
        try:
            lease_path = root / "lease.yaml"
            prior_lease, unreadable_bytes = _read_existing_lease(lease_path)
            if (
                prior_lease is not None
                and prior_lease.source_fingerprint != identity.source_fingerprint
            ):
                raise SourceLeaseMetadataError(
                    "lease source fingerprint does not match the allocated store"
                )
            pending_lease = _new_lease(identity)
            if unreadable_bytes is not None:
                _archive_unreadable_lease_durably(root, unreadable_bytes)
            if prior_lease is not None and prior_lease.host_id != _host_id():
                return DifferentHostLeaseConfirmationRequired(
                    store_root=root,
                    identity=identity,
                    prior_lease=prior_lease,
                    pending_lease=pending_lease,
                    held_lock=held_lock,
                )
            if prior_lease is not None:
                _archive_lease_durably(root, prior_lease)
            _write_lease_durably(root / "lease.yaml", pending_lease)
            return cls(root, identity, pending_lease, held_lock)
        except Exception:
            held_lock.release()
            raise

    def assert_owned(self, fencing_token: str) -> None:
        """Verify the lock is still open, ``fencing_token`` matches, and on-disk
        ``lease.yaml`` still equals this lock's lease. Raises
        :exc:`SourceLockOwnershipError` otherwise.
        """
        self._held_lock.assert_open()
        if fencing_token != self.lease.fencing_token:
            raise SourceLockOwnershipError("fencing token does not own this source lock")
        persisted = _read_lease(self.store_root / "lease.yaml")
        if persisted != self.lease:
            raise SourceLockOwnershipError(
                "diagnostic lease no longer matches the held source lock"
            )

    def release(self) -> None:
        self._held_lock.release()

    def __enter__(self) -> SourceEditLock:
        self.assert_owned(self.lease.fencing_token)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class DifferentHostLeaseConfirmationRequired:
    """A provisional OS lock awaiting explicit stale-host takeover consent."""

    def __init__(
        self,
        *,
        store_root: Path,
        identity: RecoverySourceIdentity,
        prior_lease: SourceLease,
        pending_lease: SourceLease,
        held_lock: _HeldFileLock,
    ) -> None:
        self.store_root = store_root
        self.identity = identity
        self.prior_lease = prior_lease
        self.pending_lease = pending_lease
        self._held_lock = held_lock
        self._resolved = False

    def confirm_takeover(self) -> SourceEditLock:
        """Archive the other host's lease, write this process's, and return the held lock.

        Raises :class:`SourceLockOwnershipError` when already confirmed or
        cancelled, or when the provisional lock was released.
        """
        self._assert_pending()
        _archive_lease_durably(self.store_root, self.prior_lease)
        _write_lease_durably(self.store_root / "lease.yaml", self.pending_lease)
        self._resolved = True
        return SourceEditLock(
            self.store_root,
            self.identity,
            self.pending_lease,
            self._held_lock,
        )

    def cancel(self) -> None:
        """Release the provisional lock and leave the other host's lease in place.

        Raises :class:`SourceLockOwnershipError` when already confirmed or
        cancelled, or when the provisional lock was released.
        """
        self._assert_pending()
        self._resolved = True
        self._held_lock.release()

    def _assert_pending(self) -> None:
        if self._resolved:
            raise SourceLockOwnershipError("different-host lease confirmation is already resolved")
        self._held_lock.assert_open()


SourceLockAcquisition = (
    SourceEditLock | DifferentHostLeaseConfirmationRequired | SourceLockUnavailable
)


def _lease_text(value: object, field_name: str) -> str:
    """Shared non-empty text, reported as lease metadata by this reader."""

    try:
        return require_text(value, field_name)
    except (TypeError, ValueError) as exc:
        raise SourceLeaseMetadataError(f"{field_name} must be text") from exc


def _lease_sha256(value: object, field_name: str) -> str:
    try:
        return require_sha256(value, field_name)
    except (TypeError, ValueError) as exc:
        raise SourceLeaseMetadataError(f"{field_name} must be a sha256 digest") from exc


def _new_lease(identity: RecoverySourceIdentity) -> SourceLease:
    return SourceLease(
        source_fingerprint=identity.source_fingerprint,
        host_id=_host_id(),
        process_id=os.getpid(),
        process_create_time=float(psutil.Process().create_time()),
        session_id=uuid.uuid4().hex,
        acquired_at_utc=datetime.now(UTC).isoformat(),
        fencing_token=uuid.uuid4().hex,
    )


def _host_id() -> str:
    return socket.gethostname()


def _read_lease(path: Path) -> SourceLease | None:
    ensure_path_not_reparse_point(path, capability="exclusive_lock")
    if not path.exists():
        return None
    return SourceLease.from_payload(read_yaml(path))


def _read_lease_if_valid(path: Path) -> SourceLease | None:
    try:
        return _read_lease(path)
    except DurabilityCapabilityError:
        raise
    except (OSError, UnicodeError, TypeError, ValueError, yaml.YAMLError):
        return None


def _read_existing_lease(path: Path) -> tuple[SourceLease | None, bytes | None]:
    ensure_path_not_reparse_point(path, capability="exclusive_lock")
    if not path.exists():
        return None, None
    raw = path.read_bytes()
    try:
        return SourceLease.from_payload(read_yaml_bytes(raw, source=path)), None
    except (UnicodeError, TypeError, ValueError, yaml.YAMLError):
        return None, raw


def _archive_lease_durably(store_root: Path, lease: SourceLease) -> Path:
    archive = store_root / "archive"
    ensure_path_not_reparse_point(archive, capability="durable_directory_promotion")
    ensure_directory_durably(archive)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    target = archive / f"{STALE_LEASE_PREFIX}{timestamp}-{uuid.uuid4().hex}.yaml"
    _write_lease_durably(target, lease)
    return target


def _archive_unreadable_lease_durably(store_root: Path, raw: bytes) -> Path:
    archive = store_root / "archive"
    ensure_path_not_reparse_point(archive, capability="durable_directory_promotion")
    ensure_directory_durably(archive)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    target = archive / f"{UNREADABLE_LEASE_PREFIX}{timestamp}-{uuid.uuid4().hex}.yaml"
    write_file_durably(target, raw)
    return target


def _write_lease_durably(path: Path, lease: SourceLease) -> None:
    ensure_path_not_reparse_point(path, capability="exclusive_lock")
    if not path.parent.is_dir():
        raise DurabilityCapabilityError(
            "durable_directory_promotion",
            path.parent,
            detail="lease parent directory does not exist",
        )
    text = yaml.safe_dump(
        lease.to_payload(),
        sort_keys=True,
        allow_unicode=True,
    )
    write_file_durably(path, text.encode("utf-8"))


def _is_lock_contention(exc: OSError) -> bool:
    if sys.platform == "win32":
        return (
            getattr(exc, "winerror", None) == 33
            or exc.errno in {errno.EACCES, errno.EAGAIN}
        )
    return exc.errno in {errno.EACCES, errno.EAGAIN}


def _exclusive_lock_capability_error(
    path: Path,
    exc: OSError,
) -> DurabilityCapabilityError:
    return DurabilityCapabilityError(
        "exclusive_lock",
        path,
        native_error_code=getattr(exc, "winerror", None) or exc.errno,
        detail=str(exc),
    )


__all__ = [
    "STALE_LEASE_PREFIX",
    "UNREADABLE_LEASE_PREFIX",
    "DifferentHostLeaseConfirmationRequired",
    "SourceEditLock",
    "SourceLease",
    "SourceLockAcquisition",
    "SourceLockOwnershipError",
    "SourceLockUnavailable",
]
