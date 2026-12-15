"""Per-stroke fill for nucleus brush edits.

On stroke release the stamp is morphologically closed, the closed
components that touch the original stamp are unioned into the active
nucleus, enclosed background holes are filled, and only the 8-connected
active-label component overlapping the pre-stroke nucleus body survives
(the largest component when the stroke creates a new nucleus). Growth is
confined to pixels that were background before the stroke, so neither the
close nor the hole fill can overwrite a neighbouring label.

The close kernel radius is pinned at a physical 0.25 micrometres, an
interaction-time smoothing radius rather than a measurement constant: it
bridges the sub-pixel gaps between samples of a hand-drawn drag so the
stroke reads as one filled region instead of a dotted trail. The pixel
radius is ``round(0.25 / pixel_size_um)``; below one pixel the close is
skipped and only the connected-component step runs.
"""

from __future__ import annotations

import numpy as np
from ciliascope.contracts.validators import require_positive_float
from scipy import ndimage

from ciliascope.instance_edit.fill import fill_binary_holes
from ciliascope.numerics.mask.connected_components import label
from ciliascope.numerics.mask.morphology import disk_structuring_element as _disk_structuring_element

_CLOSE_KERNEL_PHYSICAL_RADIUS_UM = 0.25
# Default authoring widths for the two annotation targets, expressed as
# physical widths in micrometres so they survive a pixel-size change.
#
# A primary cilium is 0.2-0.3 micrometres wide (one or two microtubule
# doublets), so 0.25 sits at the centre of that band; at the typical
# Leica pixel size of 0.09 micrometres/px it rounds to a 3-px brush.
CILIUM_BRUSH_DEFAULT_UM = 0.25

# An ergonomic brush width (8 px at 0.09 micrometres/px), not a physical
# nucleus dimension; a nucleus is several micrometres across.
NUCLEUS_BRUSH_DEFAULT_UM = 0.72

# Fallback stroke widths for an uncalibrated field, where the micron
# defaults cannot be converted: the pixel widths they reach at the typical
# Leica pixel size of 0.09 micrometres/px. They size the interaction
# stroke only; the painted mask is the ground truth regardless of stroke
# width, so an uncalibrated default introduces no measurement error.
CILIUM_BRUSH_DEFAULT_PX = 3
NUCLEUS_BRUSH_DEFAULT_PX = 8


def brush_size_px(brush_size_um: float, pixel_size_um: float | None) -> int:
    """Return the paint brush diameter in pixels for a physical width.

    ``brush_size_um`` is the authored brush width in micrometres and
    ``pixel_size_um`` is the field's calibration. The pixel size must be
    a positive number; when it is missing or non-positive the physical
    width cannot be expressed in pixels, so this raises ``ValueError``
    and the shell renders a "set pixel size" hint rather than
    fabricating a pixel value.

    The result is floored at one pixel so a small physical width never
    collapses to a 0-px brush the layer cannot paint with.
    """

    if pixel_size_um is None:
        raise ValueError(
            "pixel_size_um is required to convert a brush width in "
            "micrometres to pixels; set the pixel size first"
        )
    require_positive_float(pixel_size_um, "pixel_size_um")
    p = float(pixel_size_um)
    width_um = float(brush_size_um)
    if width_um <= 0:
        return 1
    return max(1, int(round(width_um / p)))


def default_brush_size_um(target: str) -> float:
    """Return the default authoring width in micrometres for a target.

    Recognises ``"cilium"`` and ``"nucleus"``; any other target falls
    back to the cilium default, which is the narrower, diffraction-led
    width and the safer default for an unknown thin structure.
    """

    if target == "nucleus":
        return NUCLEUS_BRUSH_DEFAULT_UM
    return CILIUM_BRUSH_DEFAULT_UM


def default_brush_size_px(target: str) -> int:
    """Return the uncalibrated fallback stroke diameter in pixels.

    Recognises ``"cilium"`` and ``"nucleus"``; any other target falls
    back to the narrower cilium stroke, the safer default for an unknown
    thin structure.
    """

    if target == "nucleus":
        return NUCLEUS_BRUSH_DEFAULT_PX
    return CILIUM_BRUSH_DEFAULT_PX


def stroke_size_px(
    *,
    target: str,
    brush_size_um: float,
    pixel_size_um: float | None,
) -> int:
    """Return the interaction stroke diameter in pixels for a target.

    When a pixel size is available the authored micron width is converted
    through :func:`brush_size_px`. When it is missing or non-positive the
    micron width cannot be expressed in pixels, so the stroke falls back
    to the target's fixed pixel default rather than blocking annotation on
    calibration. The painted mask is the ground truth regardless of stroke
    width, so the uncalibrated fallback never introduces measurement error.
    """

    try:
        return brush_size_px(brush_size_um, pixel_size_um)
    except ValueError:
        return default_brush_size_px(target)


def close_kernel_radius_px(pixel_size_um: float | None) -> int:
    """Return the close kernel radius in pixels for ``pixel_size_um``.

    Returns ``0`` (skip the close) when ``pixel_size_um`` is missing
    or non-positive, or when the rounded physical-to-pixel conversion
    falls below one pixel.
    """
    if pixel_size_um is None:
        return 0
    p = float(pixel_size_um)
    if p <= 0:
        return 0
    return max(0, int(round(_CLOSE_KERNEL_PHYSICAL_RADIUS_UM / p)))


def _largest_component_id(labeled: np.ndarray, count: int) -> int:
    sizes = np.bincount(labeled.ravel(), minlength=count + 1)
    sizes[0] = 0
    return int(np.argmax(sizes))


def _retain_active_nucleus_component(
    *,
    result: np.ndarray,
    pre: np.ndarray,
    label_id: int,
) -> np.ndarray:
    active = result == label_id
    if not np.any(active):
        return result

    labeled, count = label(
        np.ascontiguousarray(active, dtype=bool), 8
    )
    if count <= 1:
        return result

    pre_active = (pre == label_id) & active
    if np.any(pre_active):
        keep_ids = np.unique(labeled[pre_active])
        keep_ids = keep_ids[keep_ids != 0]
    else:
        keep_ids = np.asarray([_largest_component_id(labeled, count)])
    if keep_ids.size == 0:
        keep_ids = np.asarray([_largest_component_id(labeled, count)])

    keep = np.isin(labeled, keep_ids)
    cleaned = result.copy()
    cleaned[active & ~keep] = 0
    return cleaned


def apply_nucleus_brush_fill(
    *,
    pre_stroke_mask: np.ndarray,
    post_stroke_mask: np.ndarray,
    active_label_id: int,
    pixel_size_um: float | None,
) -> np.ndarray:
    """Return ``post_stroke_mask`` with close + CC applied to the stroke.

    The stamp is the pixels that changed from background to
    ``active_label_id`` between ``pre_stroke_mask`` and
    ``post_stroke_mask``. ``binary_closing`` runs on the stamp at the
    kernel radius from ``close_kernel_radius_px``, then the connected
    components of the closed stamp that touch the original stamp are
    kept. Growth is constrained to pixels that were background before
    the stroke so neighbor labels survive.

    After the close, the active nucleus is kept connected by retaining
    active-label components that overlap the pre-stroke active label.
    If the stroke is creating a new nucleus and no pre-stroke active
    label exists, only the largest active-label component is retained.

    The returned array has the same dtype as ``post_stroke_mask``.
    """
    pre = np.asarray(pre_stroke_mask)
    post = np.asarray(post_stroke_mask)
    if pre.shape != post.shape:
        raise ValueError(
            f"pre_stroke_mask shape {pre.shape} does not match "
            f"post_stroke_mask shape {post.shape}"
        )
    label_id = int(active_label_id)
    if label_id == 0:
        raise ValueError("active_label_id must be a positive label id")

    stamp = (pre == 0) & (post == label_id)
    if not np.any(stamp):
        return post.copy()

    radius = close_kernel_radius_px(pixel_size_um)
    if radius >= 1:
        structure = _disk_structuring_element(radius)
        closed = ndimage.binary_closing(stamp, structure=structure)
    else:
        closed = stamp.copy()

    # Constrain growth to background pixels so the close cannot reach
    # through a neighbor label. The final union with ``post`` also retains
    # stamp pixels lost to closing at the image border.
    allowed = pre == 0
    region = closed & allowed

    # Keep only the connected components of ``region`` that touch the
    # original stamp. 4-connectivity matches napari's brush flood semantics.
    labeled, _ = label(
        np.ascontiguousarray(region, dtype=bool), 4
    )
    stamp_component_ids = np.unique(labeled[stamp])
    keep_ids = stamp_component_ids[stamp_component_ids != 0]
    if keep_ids.size == 0:
        return post.copy()
    kept = np.isin(labeled, keep_ids)

    result = post.copy()
    result[kept] = label_id
    filled_active = fill_binary_holes(result == label_id)
    background_holes = filled_active & (result == 0)
    result[background_holes] = label_id
    result = _retain_active_nucleus_component(
        result=result,
        pre=pre,
        label_id=label_id,
    )
    return result
