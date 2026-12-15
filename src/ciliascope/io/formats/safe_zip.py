"""Portable, bounded inspection and no-replace extraction for ZIP archives."""

from __future__ import annotations

import hashlib
import math
import os
import stat
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass
from numbers import Real
from pathlib import Path, PurePosixPath

from ciliascope.hashing import sha256_of_file
from ciliascope.io.workspace.durable_fs import is_link_or_reparse_point

_NESTED_ARCHIVE_SUFFIXES = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz",
    ".tbz2",
    ".tar.xz",
    ".txz",
    ".7z",
    ".rar",
)
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_COPY_CHUNK_BYTES = 1024 * 1024
_INCOMPLETE_MARKER_NAME = ".ciliascope-safe-zip-incomplete"


@dataclass(frozen=True)
class SafeZipLimits:
    """Limits on member count, decoded bytes per member and in total, and compression
    ratio. Counts and sizes must be nonnegative integers and the ratio finite and
    positive.
    """

    max_members: int = 100_000
    max_member_bytes: int = 5 * 1024 * 1024 * 1024
    max_total_bytes: int = 20 * 1024 * 1024 * 1024
    max_compression_ratio: float = 10_000.0

    def __post_init__(self) -> None:
        for name in ("max_members", "max_member_bytes", "max_total_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        ratio = self.max_compression_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, Real)
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            raise ValueError("max_compression_ratio must be a finite positive number")


@dataclass(frozen=True)
class SafeZipMember:
    """Validated ZIP member metadata: ``name`` (``ZipInfo.filename``), ``is_directory``,
    decoded ``byte_length`` (0 for directories), and hex ``sha256`` (``None`` for
    directories).
    """

    name: str
    is_directory: bool
    byte_length: int
    sha256: str | None


@dataclass(frozen=True)
class ZipInspection:
    """Complete pre-extraction inspection of ``archive_path``: ``archive_size`` in bytes
    (re-checked on extraction), ``member_count``, ``total_uncompressed_bytes``, and
    archive-ordered ``members``.
    """

    archive_path: Path
    archive_size: int
    member_count: int
    total_uncompressed_bytes: int
    members: tuple[SafeZipMember, ...]


def inspect_zip_archive(
    archive_path: Path,
    *,
    limits: SafeZipLimits | None = None,
) -> ZipInspection:
    """Check paths, resource limits, CRCs and sizes and hash each member before
    extraction. Reject nonportable or colliding names, nested archives, links and
    encrypted members.
    """

    path = Path(archive_path)
    active_limits = SafeZipLimits() if limits is None else limits
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            _validate_member_metadata(infos, limits=active_limits)
            members = tuple(_inspect_member_bytes(archive, info) for info in infos)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"ZIP CRC or structure check failed for {path}: {exc}") from exc
    except RuntimeError as exc:
        raise ValueError(f"ZIP member could not be read from {path}: {exc}") from exc
    return ZipInspection(
        archive_path=path,
        archive_size=path.stat().st_size,
        member_count=len(members),
        total_uncompressed_bytes=sum(member.byte_length for member in members),
        members=members,
    )


def extract_zip_archive(
    archive_path: Path,
    destination_root: Path,
    *,
    inspection: ZipInspection | None = None,
    limits: SafeZipLimits | None = None,
    allow_verified_resume: bool = False,
    retain_incomplete_marker: bool = False,
) -> ZipInspection:
    """Extract without overwriting files. A supplied inspection takes precedence over
    limits. Recheck archive size and verify each file by size and SHA-256. Reject
    links in the destination path.

    Resume requires a matching archive marker and exact matches for every existing
    member. Set retain_incomplete_marker to keep the marker after success.
    """

    archive_path = Path(archive_path)
    destination_root = Path(destination_root)
    checked = inspect_zip_archive(archive_path, limits=limits) if inspection is None else inspection
    if checked.archive_path.resolve() != archive_path.resolve():
        raise ValueError("ZIP inspection belongs to a different archive")
    if checked.archive_size != archive_path.stat().st_size:
        raise ValueError("ZIP archive size changed after inspection")

    _require_plain_directory_chain(destination_root)
    destination_root.mkdir(parents=True, exist_ok=True)
    _require_plain_directory(destination_root)
    existing_paths = tuple(destination_root.iterdir())
    if existing_paths and not allow_verified_resume:
        raise ValueError(f"ZIP extraction destination must be empty: {destination_root}")

    members_by_name = {member.name: member for member in checked.members}
    marker = destination_root / _INCOMPLETE_MARKER_NAME
    marker_token = _inspection_token(checked)
    if allow_verified_resume:
        if existing_paths:
            _require_incomplete_marker(marker, expected_token=marker_token)
        else:
            _write_incomplete_marker(marker, token=marker_token)
        _verify_resume_tree(
            destination_root,
            members_by_name=members_by_name,
            marker=marker,
        )

    with zipfile.ZipFile(archive_path) as archive:
        infos_by_name = {info.filename: info for info in archive.infolist()}
        for member in checked.members:
            relative = PurePosixPath(member.name)
            destination = destination_root.joinpath(*relative.parts)
            _require_within_root(destination, root=destination_root)
            if member.is_directory:
                _ensure_plain_directory(destination, root=destination_root)
                continue
            _ensure_plain_directory(destination.parent, root=destination_root)
            if destination.exists():
                _require_matching_file(destination, member=member)
                continue
            info = infos_by_name[member.name]
            _write_member_without_replace(
                archive,
                info,
                destination,
                expected=member,
            )
    if allow_verified_resume and not retain_incomplete_marker:
        marker.unlink()
    return checked


def _validate_member_metadata(
    infos: list[zipfile.ZipInfo],
    *,
    limits: SafeZipLimits,
) -> None:
    if len(infos) > limits.max_members:
        raise ValueError(
            f"annotator export ZIP has {len(infos)} members; limit is {limits.max_members}"
        )

    exact_names: set[str] = set()
    portable_names: dict[str, str] = {}
    file_names: set[str] = set()
    directory_names: set[str] = set()
    total_size = 0
    for info in infos:
        # On Windows ``zipfile`` normalizes backslashes in ``filename`` to
        # forward slashes. ``orig_filename`` preserves the archive spelling,
        # which must be validated before that platform-dependent cleanup.
        original_name = info.orig_filename
        _validate_member_name(original_name)
        name = info.filename
        if name in exact_names:
            raise ValueError(f"duplicate ZIP member name: {name}")
        exact_names.add(name)

        portable_name = _portable_name(name)
        prior = portable_names.get(portable_name)
        if prior is not None:
            raise ValueError(f"ZIP members collide on portable filesystems: {prior!r} and {name!r}")
        portable_names[portable_name] = name

        normalized = name.rstrip("/")
        if info.is_dir():
            directory_names.add(normalized)
        else:
            file_names.add(normalized)
            if name.casefold().endswith(_NESTED_ARCHIVE_SUFFIXES):
                raise ValueError(f"nested archive ZIP member is not allowed: {name}")
        if _is_symbolic_link(info):
            raise ValueError(f"symbolic link ZIP member is not allowed: {name}")
        if info.flag_bits & 0x1:
            raise ValueError(f"encrypted ZIP member is not allowed: {name}")

        total_size += int(info.file_size)
        if info.file_size > limits.max_member_bytes:
            raise ValueError(
                f"ZIP member {name!r} is {info.file_size} bytes; limit is {limits.max_member_bytes}"
            )
        if total_size > limits.max_total_bytes:
            raise ValueError(
                f"annotator export ZIP expands to {total_size} bytes; "
                f"limit is {limits.max_total_bytes}"
            )
        if (
            info.compress_size > 0
            and info.file_size / info.compress_size > limits.max_compression_ratio
        ):
            raise ValueError(f"ZIP member {name!r} compression ratio is too high")

    portable_files = {_portable_name(name): name for name in file_names}
    portable_directories = {_portable_name(name): name for name in directory_names}
    all_portable_names = portable_files.keys() | portable_directories.keys()
    for portable_file, original_file in portable_files.items():
        parts = PurePosixPath(portable_file).parts
        for index in range(1, len(parts)):
            prefix = "/".join(parts[:index])
            if prefix in portable_files:
                raise ValueError(
                    "ZIP file/directory prefix conflict: "
                    f"{portable_files[prefix]!r} and {original_file!r}"
                )
        if portable_file in portable_directories:
            raise ValueError(f"ZIP file/directory prefix conflict at {original_file!r}")
    for portable_name in all_portable_names:
        parts = PurePosixPath(portable_name).parts
        for index in range(1, len(parts)):
            prefix = "/".join(parts[:index])
            if prefix in portable_files:
                original = portable_files.get(portable_name) or portable_directories[portable_name]
                raise ValueError(
                    "ZIP file/directory prefix conflict: "
                    f"{portable_files[prefix]!r} and {original!r}"
                )


def _validate_member_name(name: str) -> None:
    if not name or "\\" in name or "\x00" in name:
        raise ValueError(f"unsafe ZIP member path: {name}")
    normalized_name = name[:-1] if name.endswith("/") else name
    raw_parts = normalized_name.split("/")
    if (
        not normalized_name
        or any(part in {"", ".", ".."} for part in raw_parts)
        or _portable_name(name) == _INCOMPLETE_MARKER_NAME.casefold()
    ):
        raise ValueError(f"unsafe ZIP member path: {name}")
    path = PurePosixPath(name)
    parts = path.parts
    if (
        not parts
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in parts)
        or (len(parts[0]) >= 2 and parts[0][1] == ":")
    ):
        raise ValueError(f"unsafe ZIP member path: {name}")
    for component in parts:
        if ":" in component or component.endswith((".", " ")):
            raise ValueError(f"unsafe ZIP member path: {name}")
        base = component.split(".", maxsplit=1)[0].upper()
        if base in _WINDOWS_RESERVED_NAMES:
            raise ValueError(f"ZIP member uses reserved Windows device component: {name}")


def _portable_name(name: str) -> str:
    components = name.rstrip("/").split("/")
    return "/".join(
        unicodedata.normalize("NFC", component).rstrip(". ").casefold() for component in components
    )


def _is_symbolic_link(info: zipfile.ZipInfo) -> bool:
    return info.create_system == 3 and stat.S_ISLNK(info.external_attr >> 16)


def _inspect_member_bytes(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> SafeZipMember:
    if info.is_dir():
        return SafeZipMember(
            name=info.filename,
            is_directory=True,
            byte_length=0,
            sha256=None,
        )
    digest = hashlib.sha256()
    byte_length = 0
    try:
        with archive.open(info, "r") as source:
            for chunk in iter(lambda: source.read(_COPY_CHUNK_BYTES), b""):
                digest.update(chunk)
                byte_length += len(chunk)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"ZIP CRC check failed for member {info.filename!r}: {exc}") from exc
    if byte_length != info.file_size:
        raise ValueError(
            f"ZIP member {info.filename!r} produced {byte_length} bytes; expected {info.file_size}"
        )
    return SafeZipMember(
        name=info.filename,
        is_directory=False,
        byte_length=byte_length,
        sha256=digest.hexdigest(),
    )


def _require_within_root(path: Path, *, root: Path) -> None:
    try:
        path.resolve(strict=False).relative_to(root.resolve())
    except ValueError:
        raise ValueError(f"unsafe ZIP extraction destination: {path}") from None


def _require_plain_directory(path: Path) -> None:
    if is_link_or_reparse_point(path) or not path.is_dir():
        raise ValueError(f"ZIP extraction directory must not be a link or reparse point: {path}")


def _require_plain_directory_chain(path: Path) -> None:
    absolute = path.absolute()
    for candidate in reversed((absolute, *absolute.parents)):
        if candidate.exists() or candidate.is_symlink():
            if is_link_or_reparse_point(candidate):
                raise ValueError(
                    "ZIP extraction directory must not traverse a link or reparse point: "
                    f"{candidate}"
                )
            if not candidate.is_dir():
                raise ValueError(f"ZIP extraction ancestor is not a directory: {candidate}")


def _ensure_plain_directory(path: Path, *, root: Path) -> None:
    _require_within_root(path, root=root)
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    _require_plain_directory(current)
    for directory in reversed(missing):
        directory.mkdir()
        _require_plain_directory(directory)
    if path.exists():
        _require_plain_directory(path)


def _verify_resume_tree(
    root: Path,
    *,
    members_by_name: dict[str, SafeZipMember],
    marker: Path,
) -> None:
    for existing in root.rglob("*"):
        if is_link_or_reparse_point(existing):
            raise ValueError(f"resume tree contains a link or reparse point: {existing}")
        if existing == marker:
            continue
        relative = existing.relative_to(root).as_posix()
        expected = members_by_name.get(relative)
        if existing.is_dir():
            if expected is not None and not expected.is_directory:
                raise ValueError(f"resume path type differs from ZIP member: {relative}")
            continue
        if expected is None or expected.is_directory:
            raise ValueError(f"resume tree contains unrelated file: {relative}")
        _require_matching_file(existing, member=expected)


def _inspection_token(inspection: ZipInspection) -> str:
    digest = hashlib.sha256()
    digest.update(b"ciliaml-safe-zip-incomplete-v1\0")
    for member in inspection.members:
        digest.update(member.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(member.byte_length).encode("ascii"))
        digest.update(b"\0")
        digest.update((member.sha256 or "directory").encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _write_incomplete_marker(path: Path, *, token: str) -> None:
    with path.open("x", encoding="ascii", newline="\n") as handle:
        handle.write(f"ciliascope-safe-zip-incomplete-v1 {token}\n")
        handle.flush()
        os.fsync(handle.fileno())


def _require_incomplete_marker(path: Path, *, expected_token: str) -> None:
    if is_link_or_reparse_point(path) or not path.is_file():
        raise ValueError("verified resume requires a tool-owned incomplete directory")
    expected = f"ciliascope-safe-zip-incomplete-v1 {expected_token}\n"
    try:
        actual = path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise ValueError("incomplete-directory ownership marker is unreadable") from exc
    if actual != expected:
        raise ValueError("incomplete-directory ownership marker does not match the ZIP")


def _require_matching_file(path: Path, *, member: SafeZipMember) -> None:
    if is_link_or_reparse_point(path) or not path.is_file():
        raise ValueError(f"existing ZIP member is not a plain file: {path}")
    if path.stat().st_size != member.byte_length:
        raise ValueError(f"existing ZIP member length differs: {path}")
    if sha256_of_file(path) != member.sha256:
        raise ValueError(f"existing ZIP member bytes differ: {path}")


def _write_member_without_replace(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
    *,
    expected: SafeZipMember,
) -> None:
    temporary = destination.parent / f".{destination.name}.partial-{uuid.uuid4().hex}"
    digest = hashlib.sha256()
    byte_length = 0
    try:
        with archive.open(info, "r") as source, temporary.open("xb") as sink:
            for chunk in iter(lambda: source.read(_COPY_CHUNK_BYTES), b""):
                sink.write(chunk)
                digest.update(chunk)
                byte_length += len(chunk)
            sink.flush()
            os.fsync(sink.fileno())
        if byte_length != expected.byte_length or digest.hexdigest() != expected.sha256:
            raise ValueError(f"extracted ZIP member bytes differ from inspection: {info.filename}")
        try:
            os.link(temporary, destination)
        except FileExistsError:
            _require_matching_file(destination, member=expected)
        temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "SafeZipLimits",
    "SafeZipMember",
    "ZipInspection",
    "extract_zip_archive",
    "inspect_zip_archive",
]
