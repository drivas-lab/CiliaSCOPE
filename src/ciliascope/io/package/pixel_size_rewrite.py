"""Rewrite a sample package's pixel size across ``sample.yaml`` and ``sample.zarr`` root
attributes while leaving image and mask arrays unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import zarr

from ciliascope.contracts.sample_package import NucleusInstanceProvenance, SamplePackage
from ciliascope.io.atomic import atomic_write_bytes
from ciliascope.io.package.cilium_polyline_store import set_cilium_polyline_points
from ciliascope.io.package.manifest_rewrite import rewrite_package_manifest
from ciliascope.io.package.payload import set_payload_pixel_size
from ciliascope.io.package.verification import payload_dir_for_loaded_package
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_package


@dataclass(frozen=True)
class PackagePixelSize:
    """Target pixel-size calibration (``pixel_size_um`` in µm/px) and its provenance:
    ``source``, ``cross_checked_sources``, ``drift_um_per_px``, ``stated_um_per_px``,
    and ``stated_by_channel``.
    """

    pixel_size_um: float
    source: str
    cross_checked_sources: tuple[str, ...] = ()
    drift_um_per_px: float | None = None
    stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    stated_by_channel: Mapping[int, Mapping[str, float]] = field(default_factory=dict)

    def recorded_by(self, package: SamplePackage) -> bool:
        """Whether ``package`` records exactly this pixel size, source and statement."""

        return (
            float(package.pixel_size_um) == float(self.pixel_size_um)
            and package.pixel_size_um_source == self.source
            and tuple(package.pixel_size_um_cross_checked_sources)
            == tuple(self.cross_checked_sources)
            and dict(package.pixel_size_um_cross_checked_stated_um_per_px)
            == dict(self.stated_um_per_px)
            and _by_channel(package.pixel_size_um_stated_by_channel)
            == _by_channel(self.stated_by_channel)
        )


def _by_channel(stated_by_channel: Mapping[int, Mapping[str, float]]) -> dict[int, dict[str, float]]:
    return {int(channel): dict(stated) for channel, stated in stated_by_channel.items()}


def nucleus_diameters_at_pixel_size(
    records: tuple[NucleusInstanceProvenance, ...],
    old_pixel_size_um: float,
    new_pixel_size_um: float,
) -> tuple[NucleusInstanceProvenance, ...]:
    """Rescale arc-fit ``fitted_diameter_um`` on each nucleus provenance record by
    ``new_pixel_size_um / old_pixel_size_um`` (both in µm/px). Raises ``ValueError``
    if either pixel size is not positive.
    """

    old = float(old_pixel_size_um)
    new = float(new_pixel_size_um)
    if not old > 0 or not new > 0:
        raise ValueError(f"pixel sizes must be positive, got {old!r} and {new!r}")
    return tuple(
        replace(record, fitted_diameter_um=float(record.fitted_diameter_um) / old * new)
        for record in records
    )


def package_at_pixel_size(package: SamplePackage, target: PackagePixelSize) -> SamplePackage:
    """Return a copy of ``package`` with ``target``'s pixel size and provenance,
    rescaled fitted nucleus diameters, and cleared ``cilium_polylines`` (re-traced on
    next measurement because unresolved-hole thresholds change with pixel size).

    Leaves masks and human-reviewed threshold decisions unchanged.
    """

    return replace(
        package,
        pixel_size_um=float(target.pixel_size_um),
        pixel_size_um_source=target.source,
        pixel_size_um_cross_checked_sources=tuple(target.cross_checked_sources),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=target.drift_um_per_px,
        pixel_size_um_cross_checked_stated_um_per_px=dict(target.stated_um_per_px),
        pixel_size_um_stated_by_channel=_by_channel(target.stated_by_channel),
        nucleus_instance_provenance=nucleus_diameters_at_pixel_size(
            package.nucleus_instance_provenance,
            float(package.pixel_size_um),
            float(target.pixel_size_um),
        ),
        cilium_polylines=(),
    )


def rewrite_package_pixel_size(
    package: SamplePackage, package_dir: str | Path, target: PackagePixelSize
) -> None:
    """Update ``package_dir`` to ``target``'s pixel size across stored polylines, Zarr
    root attributes, and ``sample.yaml``, rolling back all three on any failure.

    Refuses CiliaML-written packages (:exc:`CiliaMLWriteRefused`) before writing.
    """

    package_dir = Path(package_dir)
    refuse_writing_into_ciliaml_package(package_dir)
    payload_dir = payload_dir_for_loaded_package(package)
    manifest_path = package_dir / "sample.yaml"
    manifest_before = manifest_path.read_bytes()
    attributes_before = dict(zarr.open_group(str(payload_dir), mode="r").attrs)
    updated = package_at_pixel_size(package, target)
    try:
        set_cilium_polyline_points(payload_dir, updated.cilium_polylines)
        set_payload_pixel_size(payload_dir, float(target.pixel_size_um))
        rewrite_package_manifest(updated, package_dir)
    except BaseException:
        # The payload is put back first: a manifest that could not be
        # written usually cannot be written back either, and is unchanged.
        set_cilium_polyline_points(payload_dir, package.cilium_polylines)
        zarr.open_group(str(payload_dir), mode="a").attrs.update(attributes_before)
        if manifest_path.read_bytes() != manifest_before:
            atomic_write_bytes(manifest_path, manifest_before)
        raise


__all__ = [
    "PackagePixelSize",
    "nucleus_diameters_at_pixel_size",
    "package_at_pixel_size",
    "rewrite_package_pixel_size",
]
