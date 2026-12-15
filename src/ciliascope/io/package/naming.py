"""Filesystem-safe names for package directories."""

from __future__ import annotations

from datetime import UTC, datetime

from ciliascope.errors import InputRefusal

_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_WINDOWS_INVALID_FILENAME_CHARS = set('<>:"|?*')

# Length of the source-fingerprint prefix used as a package directory
# bucket when a sample carries no slide identity. 16 hex chars of the
# SHA-256 digest is 64 bits, whose birthday-bound collision probability
# stays below 1e-7 for a million slide-less packages, so same-named
# images from different folders do not share a bucket.
_FALLBACK_BUCKET_HEX_LEN = 16


def safe_package_dir_name(name: str, *, kind: str = "package directory name") -> str:
    """Return ``name`` if it can be used as one directory component.

    Parameters
    ----------
    name : str
        The candidate folder name.
    kind : str
        What the value is (``"sample id"``, ``"slide id"``,
        ``"fallback package bucket"``), so the rejection message points at
        the offending field.

    Returns
    -------
    str
        ``name`` unchanged.

    Raises
    ------
    InputRefusal
        If the name would not survive as a single, cross-platform-safe path
        segment: it is empty, has leading or trailing whitespace, is ``.``
        or ``..``, contains ``/``, ``\\``, ``:``, any of ``<>"|?*`` or an
        ASCII control character, ends in a dot or space, or its part before
        the first dot is a reserved Windows device name (``CON``, ``PRN``,
        ``AUX``, ``NUL``, ``COM1``-``COM9``, ``LPT1``-``LPT9``, compared
        case-insensitively).
    """

    if name == "":
        _raise_unsafe(name, kind, "value is empty")
    if name.strip() != name:
        _raise_unsafe(
            name,
            kind,
            "leading or trailing whitespace would change the folder name",
        )
    if name in {".", ".."}:
        _raise_unsafe(name, kind, "relative path components are not allowed")
    if "/" in name or "\\" in name:
        _raise_unsafe(name, kind, "path separators are not allowed")
    if ":" in name:
        _raise_unsafe(name, kind, "drive/path separators are not allowed")
    invalid = sorted(set(name) & _WINDOWS_INVALID_FILENAME_CHARS)
    if invalid:
        _raise_unsafe(
            name,
            kind,
            "Windows-invalid filename character(s): " + "".join(invalid),
        )
    if any(ord(char) < 32 for char in name):
        _raise_unsafe(name, kind, "ASCII control characters are not allowed")
    if name.endswith(".") or name.endswith(" "):
        _raise_unsafe(name, kind, "folder names may not end with a dot or space")
    reserved_candidate = name.split(".", 1)[0].upper()
    if reserved_candidate in _WINDOWS_RESERVED_NAMES:
        _raise_unsafe(name, kind, "Windows reserved device names are not allowed")
    return name


def safe_sample_dir_name(sample_id: str) -> str:
    """Return ``sample_id`` if it can be used as one directory component."""

    return safe_package_dir_name(sample_id, kind="sample id")


def utc_timestamp_token(moment: datetime) -> str:
    """UTC timestamp to the microsecond, safe as a Windows directory name."""

    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def fallback_package_bucket(source_fingerprint: str) -> str:
    """Return the directory bucket for a package that carries no slide id.

    Because the fingerprint is per-source distinct, two slide-less packages
    derived from different sources land in different buckets even when
    their sample ids collide.

    Parameters
    ----------
    source_fingerprint : str
        The package's source fingerprint (a SHA-256 hex digest over the
        source bytes and paths); stripped and lower-cased before use.

    Returns
    -------
    str
        Its first 16 hex characters.

    Raises
    ------
    ValueError
        If the fingerprint is shorter than 16 characters or not hex.
    """

    cleaned = (source_fingerprint or "").strip().lower()
    if len(cleaned) < _FALLBACK_BUCKET_HEX_LEN or any(
        char not in "0123456789abcdef" for char in cleaned
    ):
        raise ValueError(
            "source_fingerprint must be a hex digest of at least "
            f"{_FALLBACK_BUCKET_HEX_LEN} characters to derive a package "
            f"bucket, got {source_fingerprint!r}"
        )
    return safe_package_dir_name(
        cleaned[:_FALLBACK_BUCKET_HEX_LEN], kind="fallback package bucket"
    )


def package_bucket_dir_name(slide_id: str | None, source_fingerprint: str) -> str:
    """Return the directory bucket grouping one package on disk.

    A real slide identity names the bucket directly; an absent slide
    falls back to :func:`fallback_package_bucket`, so a package can always
    be placed without a slide and finalize never depends on the field.

    Parameters
    ----------
    slide_id : str | None
        The slide identity; ``None`` or blank uses the fallback bucket.
    source_fingerprint : str
        The package's source fingerprint, used for the fallback bucket.

    Returns
    -------
    str
        The stripped slide id, or the fallback bucket.

    Raises
    ------
    InputRefusal
        If the slide id is not a safe folder name
        (:func:`safe_package_dir_name`).
    ValueError
        If the fallback is needed and the fingerprint is not a hex digest
        of at least 16 characters.
    """

    cleaned = (slide_id or "").strip()
    if cleaned:
        return safe_package_dir_name(cleaned, kind="slide id")
    return fallback_package_bucket(source_fingerprint)


def _raise_unsafe(name: str, kind: str, reason: str) -> None:
    raise InputRefusal(
        f"{kind} {name!r} cannot be used as a package folder name: {reason}"
    )
