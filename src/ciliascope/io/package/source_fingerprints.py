"""SHA-256 derivations of source identity for sample packages.

The package manifest carries a top-level ``source_fingerprint`` that
identifies the source a package was derived from by its content, role,
resolved path, and optional FOV identity. These helpers are the only
sanctioned producers of that value; the writer accepts any 64-hex
sha256 but runtime callers must derive it from real source data so a
reopened package matches whatever was saved against the same source.

The path identity excludes the file modification time: a byte-identical
re-copy of a source gets a fresh mtime and must still resolve to the
same fingerprint, so an in-progress autosave keyed on the source is not
orphaned when the source is re-copied in place. The fingerprint does
move with the resolved path, so relocating a whole workspace re-keys it.

Two domain-separated derivations exist so a bytes-derived fingerprint
can never accidentally collide with a paths-derived fingerprint over
the same conceptual file:

* :func:`source_fingerprint_for_paths`: source files on disk.
* :func:`source_fingerprint_for_bytes`: source bytes already in
  memory (e.g. archive members read from a ZIP).

A stored fingerprint matches a source only when the source produces
exactly that digest (:func:`source_paths_match_fingerprint`).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

# The domain tags are inputs to every stored fingerprint; changing one re-keys
# every package and working copy.
_PATHS_DIGEST_PREFIX = b"ciliaml-working-source-v2\0"
_BYTES_DIGEST_PREFIX = b"ciliaml-working-source-bytes-v1\0"


# A cloud-synced file can move once while it is first read: iCloud Drive keeps
# a modification time as a 64-bit float of seconds and writes that rounded value
# back when the read downloads an evicted file, so the timestamp shifts by up to
# about 119 ns over identical bytes. A second read sees a settled file. The third
# is the margin; a file still moving then is being written.
_SOURCE_READ_ATTEMPTS = 3


class SourceChangedDuringRead(ValueError):
    """A source stopped being a steady file: it kept moving, or is no longer a file."""


@dataclass(frozen=True)
class SourceFileIdentity:
    """One source file as it was hashed.

    Attributes
    ----------
    role : str
        The file's role in the source (for example ``"cilia_channel"``).
    resolved_path : str
        The file's resolved absolute path.
    size_bytes : int
        Its size in bytes.
    sha256 : str
        Hex SHA-256 of its bytes.
    """

    role: str
    resolved_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class RecoverySourceIdentity:
    """A source's fingerprint with the per-file identities it was derived from.

    Attributes
    ----------
    source_fingerprint : str
        The source fingerprint.
    working_key : str
        ``"source-"`` followed by the fingerprint's first 24 hex characters.
    fov_identity : str | None
        The FOV identity hashed with the files.
    files : Mapping[str, SourceFileIdentity]
        The hashed files, by role.
    """

    source_fingerprint: str
    working_key: str
    fov_identity: str | None
    files: Mapping[str, SourceFileIdentity]


@dataclass(frozen=True)
class _SourcePathRecord:
    identity: SourceFileIdentity
    aggregate_file_sha256: str


def _hash_open_file_once(handle: BinaryIO) -> tuple[str, str]:
    raw_digest = hashlib.sha256()
    aggregate_digest = hashlib.sha256()
    aggregate_digest.update(b"ciliaml-working-source-file-v1\0")
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        raw_digest.update(chunk)
        aggregate_digest.update(chunk)
    return raw_digest.hexdigest(), aggregate_digest.hexdigest()


def _stable_stat_identity(metadata: os.stat_result) -> tuple[int, int, int, int]:
    return (
        int(metadata.st_dev),
        int(metadata.st_ino),
        int(metadata.st_size),
        int(metadata.st_mtime_ns),
    )


def _hash_settled_file(path: Path) -> tuple[str, str, os.stat_result]:
    """Hash ``path``, reading it again if its identity moved during the read."""

    for _attempt in range(_SOURCE_READ_ATTEMPTS):
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            raw_sha256, aggregate_sha256 = _hash_open_file_once(handle)
            after = os.fstat(handle.fileno())
        current = path.stat()
        if (
            _stable_stat_identity(before)
            == _stable_stat_identity(after)
            == _stable_stat_identity(current)
        ):
            return raw_sha256, aggregate_sha256, after
    raise SourceChangedDuringRead(f"source path changed while identity was computed: {path}")


def _source_path_records(
    source_paths: Mapping[str, str | Path],
) -> tuple[_SourcePathRecord, ...]:
    if not source_paths:
        raise ValueError("source_paths must contain at least one path")
    records: list[_SourcePathRecord] = []
    for role, raw_path in sorted(source_paths.items()):
        path = Path(raw_path).resolve(strict=True)
        if not path.is_file():
            raise SourceChangedDuringRead(f"source path for {role!r} is not a file: {path}")
        raw_sha256, aggregate_sha256, after = _hash_settled_file(path)
        records.append(
            _SourcePathRecord(
                identity=SourceFileIdentity(
                    role=str(role),
                    resolved_path=str(path),
                    size_bytes=int(after.st_size),
                    sha256=raw_sha256,
                ),
                aggregate_file_sha256=aggregate_sha256,
            )
        )
    return tuple(records)


def _digest_source_path_records(
    records: tuple[_SourcePathRecord, ...],
    fov_identity: str | None,
) -> str:
    """Hash the FOV identity, then role, resolved path, size and content per file."""

    digest = hashlib.sha256()
    digest.update(_PATHS_DIGEST_PREFIX)
    digest.update((fov_identity or "").encode("utf-8"))
    digest.update(b"\0")
    for record in records:
        identity = record.identity
        for chunk in (
            identity.role.encode("utf-8"),
            identity.resolved_path.encode("utf-8"),
            str(identity.size_bytes).encode("ascii"),
            record.aggregate_file_sha256.encode("ascii"),
        ):
            digest.update(chunk)
            digest.update(b"\0")
    return digest.hexdigest()


def source_identity_for_paths(
    source_paths: Mapping[str, str | Path],
    *,
    fov_identity: str | None = None,
) -> RecoverySourceIdentity:
    """Hash each source once and return reusable recovery ownership identity.

    Parameters
    ----------
    source_paths : Mapping[str, str | Path]
        Source files by role.
    fov_identity : str | None
        FOV identity hashed with the files.

    Returns
    -------
    RecoverySourceIdentity
        The fingerprint :func:`source_fingerprint_for_paths` gives, with the
        files' identities.

    Raises
    ------
    ValueError
        If ``source_paths`` is empty.
    SourceChangedDuringRead
        If a path is not a file, or its device, inode, size or
        modification time changed during each of three reads.
    FileNotFoundError
        If a path does not exist.
    """

    records = _source_path_records(source_paths)
    current = _digest_source_path_records(records, fov_identity)
    return RecoverySourceIdentity(
        source_fingerprint=current,
        working_key=f"source-{current[:24]}",
        fov_identity=fov_identity,
        files={record.identity.role: record.identity for record in records},
    )


def recovery_identity_for_package(
    package_root: str | Path,
    *,
    source_fingerprint: str,
) -> RecoverySourceIdentity:
    """Bind a portable package representation to its canonical source identity.

    Parameters
    ----------
    package_root : str | Path
        The package directory; its ``sample.yaml`` is hashed.
    source_fingerprint : str
        The package's recorded source fingerprint.

    Returns
    -------
    RecoverySourceIdentity
        The given fingerprint and its working key, with the FOV identity
        ``"portable-package:<manifest fingerprint>"`` and the manifest as
        the one hashed file (role ``"package_manifest"``).

    Raises
    ------
    ValueError
        If ``source_fingerprint`` is not a 64-character lowercase hex digest.
    FileNotFoundError
        If the package directory does not exist.
    """

    if (
        not isinstance(source_fingerprint, str)
        or len(source_fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in source_fingerprint)
    ):
        raise ValueError("source_fingerprint must be a lowercase SHA-256 digest")
    manifest = Path(package_root).resolve(strict=True) / "sample.yaml"
    manifest_identity = source_identity_for_paths(
        {"package_manifest": manifest},
        fov_identity="portable-package",
    )
    return RecoverySourceIdentity(
        source_fingerprint=source_fingerprint,
        working_key=f"source-{source_fingerprint[:24]}",
        fov_identity=(
            f"portable-package:{manifest_identity.source_fingerprint}"
        ),
        files=manifest_identity.files,
    )


def source_fingerprint_for_paths(
    source_paths: Mapping[str, str | Path],
    *,
    fov_identity: str | None = None,
) -> str:
    """Return the source fingerprint over source paths, file bytes, and FOV identity.

    The modification time is excluded so a byte-identical re-copy of the source
    resolves to the same fingerprint.

    Parameters
    ----------
    source_paths : Mapping[str, str | Path]
        Source files by role; hashed in sorted role order.
    fov_identity : str | None
        FOV identity hashed with the files.

    Returns
    -------
    str
        Hex SHA-256 over the FOV identity, then each file's role, resolved
        path, size and content digest.

    Raises
    ------
    ValueError
        If ``source_paths`` is empty.
    SourceChangedDuringRead
        If a path is not a file, or kept changing across three reads.
    FileNotFoundError
        If a path does not exist.
    """

    return _digest_source_path_records(_source_path_records(source_paths), fov_identity)


def source_paths_match_fingerprint(
    stored_fingerprint: str,
    source_paths: Mapping[str, str | Path],
    *,
    fov_identity: str | None = None,
) -> bool:
    """Return whether the live source produces ``stored_fingerprint``.

    Parameters
    ----------
    stored_fingerprint : str
        Fingerprint recorded in a package manifest or working copy.
    source_paths : Mapping[str, str or Path]
        Source files by role, as passed to :func:`source_fingerprint_for_paths`.
    fov_identity : str or None, optional
        FOV identity hashed with the files.

    Returns
    -------
    bool
        True only when the source hashes to exactly ``stored_fingerprint``.
    """

    return stored_fingerprint == source_fingerprint_for_paths(
        source_paths, fov_identity=fov_identity
    )


def source_fingerprint_for_bytes(
    source_bytes: Mapping[str, bytes],
    *,
    fov_identity: str | None = None,
) -> str:
    """Return a source fingerprint over in-memory source bytes and FOV identity.

    Use this for writers whose inputs are byte buffers rather than files on
    disk, such as archive members read out of a ZIP, so the fingerprint
    records identity over the source bytes the writer received rather than a
    placeholder. It is domain-separated from
    :func:`source_fingerprint_for_paths`.

    Parameters
    ----------
    source_bytes : Mapping[str, bytes]
        Source bytes by role; hashed in sorted role order.
    fov_identity : str | None
        FOV identity hashed with the bytes.

    Returns
    -------
    str
        Hex SHA-256 over the FOV identity, then each role, length and
        content digest.

    Raises
    ------
    ValueError
        If ``source_bytes`` is empty.
    TypeError
        If a value is not ``bytes``, ``bytearray`` or ``memoryview``.
    """

    if not source_bytes:
        raise ValueError("source_bytes must contain at least one entry")
    digest = hashlib.sha256()
    digest.update(_BYTES_DIGEST_PREFIX)
    digest.update((fov_identity or "").encode("utf-8"))
    digest.update(b"\0")
    for role, data in sorted(source_bytes.items()):
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"source_bytes[{role!r}] must be bytes, got {type(data).__name__}")
        digest.update(str(role).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(bytes(data)).hexdigest().encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()
