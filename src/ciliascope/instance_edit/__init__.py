"""Pure-Python instance-mask editing: merge, split, delete, fill, brush fill,
livewire outline tracing and closed-contour fitting.

These functions take a label array and a small parameter record and
return a new array; writing the result back is the caller's
responsibility, which keeps every edit undoable. Import the array helpers
from ``ciliascope.instance_edit`` rather than from the submodules.

Two submodules are imported directly instead. ``relationship_records``
decides which parent links and basal-body records a merge, split or delete
clears, and which the surviving cilium of a merge keeps. ``closed_contour``
fits a closed spline through hand-placed nucleus handles; it imports the
numba-compiled spline kernels, so it is kept out of this package's
namespace and only its importers pay that import.
"""

from ciliascope.instance_edit.boundary_handles import order_boundary_handles_convex
from ciliascope.instance_edit.brush_fill import (
    CILIUM_BRUSH_DEFAULT_PX,
    CILIUM_BRUSH_DEFAULT_UM,
    NUCLEUS_BRUSH_DEFAULT_PX,
    NUCLEUS_BRUSH_DEFAULT_UM,
    apply_nucleus_brush_fill,
    brush_size_px,
    close_kernel_radius_px,
    default_brush_size_px,
    default_brush_size_um,
    stroke_size_px,
)
from ciliascope.instance_edit.delete import delete_instances
from ciliascope.instance_edit.fill import (
    fill_binary_holes,
    fill_label_interior_holes,
    polygon_fill_instance,
)
from ciliascope.instance_edit.merge import (
    MergeDistanceCheck,
    check_merge_distance,
    hull_merge_nucleus_instances,
    merge_instances,
    merge_instances_filled,
    wrap_merge_multicomponent_nucleus,
    wrap_merge_nucleus_instances,
)
from ciliascope.instance_edit.normalize import (
    SplitRecord,
    count_connected_components,
    split_multicomponent_ids,
)
from ciliascope.instance_edit.prediction_import import (
    PredictionImportResult,
    align_imported_prediction_mask,
    import_prediction_component,
)
from ciliascope.instance_edit.split import line_split_instance

_LIVEWIRE_EXPORTS = frozenset(
    {
        "LivewireOutlineResult",
        "compute_livewire_path",
        "snap_anchor_to_gradient",
        "trace_nucleus_outline",
    }
)

__all__ = [
    "CILIUM_BRUSH_DEFAULT_PX",
    "CILIUM_BRUSH_DEFAULT_UM",
    "LivewireOutlineResult",
    "MergeDistanceCheck",
    "NUCLEUS_BRUSH_DEFAULT_PX",
    "NUCLEUS_BRUSH_DEFAULT_UM",
    "PredictionImportResult",
    "SplitRecord",
    "align_imported_prediction_mask",
    "apply_nucleus_brush_fill",
    "brush_size_px",
    "check_merge_distance",
    "close_kernel_radius_px",
    "compute_livewire_path",
    "count_connected_components",
    "default_brush_size_px",
    "default_brush_size_um",
    "delete_instances",
    "fill_binary_holes",
    "fill_label_interior_holes",
    "hull_merge_nucleus_instances",
    "import_prediction_component",
    "line_split_instance",
    "merge_instances",
    "merge_instances_filled",
    "order_boundary_handles_convex",
    "polygon_fill_instance",
    "snap_anchor_to_gradient",
    "split_multicomponent_ids",
    "stroke_size_px",
    "trace_nucleus_outline",
    "wrap_merge_multicomponent_nucleus",
    "wrap_merge_nucleus_instances",
]


def __getattr__(name: str):
    if name in _LIVEWIRE_EXPORTS:
        from ciliascope.instance_edit import livewire_outline

        value = getattr(livewire_outline, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
