"""Read a wheel's declared identity from its own dist-info metadata.

A wheel names its distribution and version in ``*.dist-info/METADATA`` and its
compatibility tags in ``*.dist-info/WHEEL``. The filename can disagree with
both, so every check that decides what a bundled wheel *is* reads these two
files. A well-formed wheel carries exactly one of each; an archive with two
dist-info directories is ambiguous about which identity it declares and is
refused rather than resolved by whichever entry the archive lists first.
"""

from __future__ import annotations

from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True)
class WheelIdentity:
    """Distribution name, version and tags exactly as the wheel declares them."""

    distribution: str
    version: str
    tags: tuple[str, ...]


def read_wheel_identity(path: Path) -> WheelIdentity:
    """Return the identity declared in the wheel's METADATA and WHEEL files.

    Raises ``ValueError`` when the file is not a readable wheel archive, does
    not contain exactly one METADATA and one WHEEL file, or declares no name,
    no version or no tag.
    """

    path = Path(path)
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
            wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
            if len(metadata_names) != 1 or len(wheel_names) != 1:
                raise ValueError(
                    f"wheel {path.name} must contain exactly one METADATA and one WHEEL file"
                )
            metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))
            wheel_metadata = Parser().parsestr(archive.read(wheel_names[0]).decode("utf-8"))
    except (BadZipFile, OSError, UnicodeDecodeError, KeyError) as err:
        raise ValueError(f"invalid wheel archive {path.name}: {err}") from err
    distribution = (metadata.get("Name") or "").strip()
    version = (metadata.get("Version") or "").strip()
    tags = tuple(tag.strip() for tag in wheel_metadata.get_all("Tag", ()) if tag.strip())
    if not distribution or not version or not tags:
        raise ValueError(f"wheel identity is incomplete: {path.name}")
    return WheelIdentity(distribution=distribution, version=version, tags=tags)


__all__ = ["WheelIdentity", "read_wheel_identity"]
