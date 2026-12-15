"""Zarr-backed storage helpers for package cilium polylines."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import zarr

from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_package
from ciliascope.io.atomic import atomic_write_bytes
from ciliascope.io.package.inventory import manifest_carries_finalization_record
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.sample_package import CiliumPolyline

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ciliascope.contracts.sample_payload import SamplePayload


def polyline_points_array(polyline: CiliumPolyline) -> np.ndarray:
    """Return a polyline's points as the ``float64`` array the payload stores.

    Parameters
    ----------
    polyline : CiliumPolyline
        The centerline.

    Returns
    -------
    np.ndarray
        ``polyline.points`` as ``float64``.
    """
    return np.asarray(polyline.points, dtype=np.float64)


def write_cilium_polyline_group(
    root: zarr.Group,
    polylines: Iterable[CiliumPolyline],
) -> None:
    """Write one ``cilium_polylines/<cilium_id>/points`` array per polyline.

    No group is created when ``polylines`` is empty, so a package without
    centerlines has no empty group in its payload.

    Parameters
    ----------
    root : zarr.Group
        The payload's root group; must not already hold a
        ``cilium_polylines`` group.
    polylines : Iterable[CiliumPolyline]
        The centerlines to store.
    """
    polylines = tuple(polylines)
    if not polylines:
        return
    polylines_group = root.create_group("cilium_polylines")
    for polyline in polylines:
        polyline_group = polylines_group.create_group(str(polyline.cilium_id))
        polyline_group.create_array("points", data=polyline_points_array(polyline))


def set_cilium_polyline_points(
    payload_dir: Path,
    polylines: tuple[CiliumPolyline, ...],
) -> None:
    """Replace the cilium-polyline point arrays in a payload Zarr store.

    Parameters
    ----------
    payload_dir : Path
        The payload Zarr store.
    polylines : tuple[CiliumPolyline, ...]
        The new centerlines. Any existing ``cilium_polylines`` group is
        removed and, when this is non-empty, one ``<cilium_id>/points``
        array per polyline is written.
    """

    root = zarr.open_group(str(payload_dir), mode="a")
    if "cilium_polylines" in root:
        del root["cilium_polylines"]
    write_cilium_polyline_group(root, polylines)


def replace_cilium_polylines_in_place(
    payload: "SamplePayload",
    new_polylines: tuple[CiliumPolyline, ...],
) -> tuple["SamplePayload", Callable[[], None]]:
    """Rewrite a loaded package's stored cilium centerlines, with rollback.

    Writes ``new_polylines`` into the existing payload Zarr store, rewrites
    ``sample.yaml``, then reloads and fully re-validates the package. Any
    ``finalization`` block is preserved and its fingerprint recomputed
    against the new payload so a finalized package stays finalized.

    Parameters
    ----------
    payload : SamplePayload
        The package as loaded from disk (``package.root_dir`` set).
    new_polylines : tuple[CiliumPolyline, ...]
        One centerline per cilium-instance mask label, with matching
        ``cilium_id`` values; otherwise the reload's annotation-status
        cross-check fails, the reload raises, and the change is rolled
        back.

    Returns
    -------
    tuple[SamplePayload, Callable[[], None]]
        The reloaded payload, and a rollback callable that restores the
        original manifest bytes and Zarr polyline group, for undoing the
        writeback when a later step in the same run fails.

    Raises
    ------
    ValueError
        If the package has no ``root_dir``.
    ciliascope.io.workspace.ciliaml_workspace.CiliaMLWriteRefused
        If the package was written by CiliaML; nothing is changed.
    Exception
        Whatever the write or the reload raises, after rolling back.

    Notes
    -----
    Only the centerlines change. Annotation status and every annotation
    record are written back as the package on disk holds them, not as the
    working copy this load produced, so measuring a package never shortens
    its records.

    Crash durability is bounded by the Zarr-store write model: the polyline
    group is deleted and rewritten before the manifest's atomic rename, so
    a process kill between the two leaves a store the in-process rollback
    cannot repair.
    """

    from ciliascope.io.package.verification import payload_dir_for_loaded_package
    from ciliascope.io.package.reader import load_sample_payload

    package = payload.package
    if package.root_dir is None:
        raise ValueError("sample package must have root_dir when loaded from disk")
    # Before the array store is touched: a package CiliaML wrote is not changed.
    refuse_writing_into_ciliaml_package(package.root_dir)
    # Rewrite the manifest from the package as read off disk, not from the
    # working copy. A load prunes records its policies invalidate (a parent
    # link whose cilium a mask split renumbered); that pruning is a view, not
    # a correction. Writing it back would overwrite the annotator's record
    # while leaving the manifest's annotation status describing the original,
    # and the reload below would refuse the package it just wrote.
    stored_package = payload.stored_package if payload.stored_package is not None else package
    package_dir = package.root_dir
    payload_dir = payload_dir_for_loaded_package(package)
    manifest_path = package_dir / "sample.yaml"

    original_manifest_bytes = manifest_path.read_bytes()
    original_polylines = stored_package.cilium_polylines
    existing_manifest = read_yaml(manifest_path)
    finalization_block = existing_manifest.get("finalization")
    is_finalized = manifest_carries_finalization_record(existing_manifest)

    updated_package = replace(stored_package, cilium_polylines=tuple(new_polylines))

    def _rollback() -> None:
        atomic_write_bytes(manifest_path, original_manifest_bytes)
        set_cilium_polyline_points(payload_dir, original_polylines)

    try:
        set_cilium_polyline_points(payload_dir, updated_package.cilium_polylines)
        write_yaml(manifest_path, updated_package.to_manifest_dict())
        if is_finalized:
            # Re-stamp the finalization block against the new payload so the
            # package stays finalized. Only the centerlines change, not the
            # cilium mask, so the full finalize gate's centerline-extractability
            # probe cannot change verdict and the record writer suffices.
            from ciliascope.io.package.finalization_records import write_finalization_block_records

            write_finalization_block_records(
                package_dir,
                finalized_by=str(finalization_block["finalized_by"]),
                source_fingerprint=str(finalization_block["source_fingerprint"]),
                working_key=str(finalization_block["working_key"]),
                finalized_at=str(finalization_block["finalized_at"]),
            )
        updated_payload = load_sample_payload(package_dir)
    except Exception:
        with suppress(Exception):
            _rollback()
        raise
    return updated_payload, _rollback


__all__ = (
    "polyline_points_array",
    "replace_cilium_polylines_in_place",
    "set_cilium_polyline_points",
    "write_cilium_polyline_group",
)
