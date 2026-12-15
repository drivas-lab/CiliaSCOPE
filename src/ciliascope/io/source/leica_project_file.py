"""Minimal reader for Leica LAS-X ``.xlef`` project sidecars.

Extracts only the project name and optional ``UniqueID`` from the root's first
``Element`` child (UTF-8 with or without BOM) to disambiguate colliding per-image
stems across slide exports.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LeicaProject:
    """Leica project identity from one ``.xlef`` sidecar: trimmed ``name`` (without
    ``.xlef``), optional ``uuid``, and ``path``.
    """

    name: str
    uuid: str | None
    path: Path


def read_xlef_project(path: str | Path) -> LeicaProject | None:
    """Parse project identity from an ``.xlef`` XML sidecar, returning ``None`` on
    malformed XML, unexpected root (not ``LMSDataContainerHeader``), or missing name.

    Raises ``FileNotFoundError`` if ``path`` is not a file.
    """

    sidecar = Path(path)
    if not sidecar.is_file():
        raise FileNotFoundError(f"xlef sidecar not found: {sidecar}")
    try:
        tree = ET.parse(sidecar)
    except ET.ParseError:
        return None
    root = tree.getroot()
    if root is None or not root.tag.endswith("LMSDataContainerHeader"):
        return None
    element = next(
        (child for child in root if child.tag.endswith("Element")), None
    )
    if element is None:
        return None
    raw_name = element.get("Name")
    if not raw_name:
        return None
    name = raw_name[:-5] if raw_name.lower().endswith(".xlef") else raw_name
    name = name.strip()
    if not name:
        return None
    uuid = element.get("UniqueID")
    if uuid is not None:
        uuid = uuid.strip() or None
    return LeicaProject(name=name, uuid=uuid, path=sidecar)


__all__ = ("LeicaProject", "read_xlef_project")
