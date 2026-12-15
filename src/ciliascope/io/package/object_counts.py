"""How many cilia and nuclei a field holds, counted one way by every writer and reader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.io.package.reader import load_sample_payload


def object_count(mask: np.ndarray | None, objects) -> int:
    """Return the number of distinct objects present in either ``mask`` (non-zero
    labels) or ``objects`` (``cilium_id`` / ``nucleus_id`` records), treating
    ``None`` on either side as empty.

    Takes the union so occluded objects with records and drawn objects without
    records are both counted.
    """

    ids: set[int] = set()
    for record in objects or ():
        for key in ("cilium_id", "nucleus_id"):
            value = (
                record.get(key) if isinstance(record, Mapping) else getattr(record, key, None)
            )
            if value is not None:
                ids.add(int(value))
    if mask is not None:
        ids.update(int(label) for label in np.unique(np.asarray(mask)) if label)
    return len(ids)


@dataclass(frozen=True)
class PackageObjectCounts:
    """What a stored package holds, counted as the editor counts it when it writes one."""

    cilium_count: int
    nucleus_count: int
    parent_link_count: int
    """Parent-link records the package stores, whoever made them."""
    unresolved_parent_count: int
    """Cilia whose parent search by proximity found no nucleus and that nobody has reviewed."""


def package_object_counts(package_dir: str | Path) -> PackageObjectCounts:
    """Load ``package_dir`` read-only with load-time policies applied and return its
    :class:`PackageObjectCounts` using :func:`object_count` for cilia and nuclei.

    Propagates any error from
    :func:`~ciliascope.io.package.reader.load_sample_payload`.
    """

    payload = load_sample_payload(Path(package_dir), lift_projection_object_masks=False)
    package = payload.package
    links = tuple(package.parent_links)
    return PackageObjectCounts(
        cilium_count=object_count(payload.mask, package.cilium_objects),
        nucleus_count=object_count(
            payload.companion_masks.get("nucleus"), package.nucleus_objects
        ),
        parent_link_count=len(links),
        unresolved_parent_count=sum(
            1
            for link in links
            if link.assignment_source == "proximity_predicted"
            and link.parent_nucleus_id is None
        ),
    )


__all__ = ["PackageObjectCounts", "object_count", "package_object_counts"]
