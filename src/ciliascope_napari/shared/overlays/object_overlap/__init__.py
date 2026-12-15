"""Target-generic passive draw-time overlap annotation subsystem.

One controller and one overlay drive both nucleus and cilium overlap; the two
targets are :class:`TargetSpec` configurations rather than parallel codebases.
"""

from ciliascope_napari.shared.overlays.object_overlap.banner import OverlapBannerManager
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    TargetSpec,
    cilium_target_spec,
    nucleus_target_spec,
)

__all__ = [
    "ObjectOverlapController",
    "OverlapBannerManager",
    "TargetSpec",
    "cilium_target_spec",
    "nucleus_target_spec",
]
