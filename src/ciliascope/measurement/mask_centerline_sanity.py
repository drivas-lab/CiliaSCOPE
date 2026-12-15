"""Per-cilium preflight verifying each mask yields a traceable centerline.

Traces each label's bounding-box crop with :func:`trace_skeletonize_path`
(unresolved-hole fill at ``pixel_size_um``, Guo-Hall thinning, BFS diameter
traversal), matching full-canvas results because out-of-bounds pixels are background.
Maps extraction failures to typed :class:`CenterlineSanityFinding` records.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask, label_bbox_masks
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.measurement.estimators.centerline import (
    CenterlineExtractionError,
    trace_skeletonize_path,
)

_REASON_TO_MESSAGE_FRAGMENT = {
    "empty_skeleton": "skeletonization produced no pixels",
    "single_pixel": (
        "mask is too round or too short to have a centerline "
        "(it thins to a single point)"
    ),
    "closed_loop": "skeleton forms a closed loop",
    "disconnected": "skeleton has multiple disconnected pieces",
    "insufficient_endpoints": "skeleton has fewer than two endpoints",
    "degenerate_diameter": "skeleton diameter is too short to form a polyline",
}


@dataclass(frozen=True)
class CenterlineSanityFinding:
    """One cilium whose mask yields no centre line.

    ``reason`` is one of ``empty_skeleton``, ``single_pixel``,
    ``closed_loop``, ``disconnected``, ``insufficient_endpoints`` or
    ``degenerate_diameter``; ``message`` says the same in words and asks
    for the mask to be edited.
    """

    label_id: int
    reason: str
    message: str


def centerline_sanity_findings(
    mask: np.ndarray,
    *,
    pixel_size_um: float,
) -> tuple[CenterlineSanityFinding, ...]:
    """Return per-cilium mask centerline-sanity findings at ``pixel_size_um``."""

    return tuple(_iter_mask_findings(label_bbox_masks(np.asarray(mask)), pixel_size_um))


def centerline_sanity_findings_for_payload(
    payload: SamplePayload,
) -> tuple[CenterlineSanityFinding, ...]:
    """Return centerline-sanity findings from a payload's effective per-cilium masks.

    A package without cilium object masks is checked label by label on its
    instance mask; one with object masks is checked on each effective
    cilium mask.
    """

    pixel_size_um = float(payload.package.pixel_size_um)
    if not payload.package.cilium_objects:
        return centerline_sanity_findings(payload.mask, pixel_size_um=pixel_size_um)
    from ciliascope.data.cilium_object_projection import effective_cilium_masks

    return tuple(_iter_mask_findings(effective_cilium_masks(payload), pixel_size_um))


def centerline_sanity_findings_for_object_masks(
    masks: Mapping[int, np.ndarray | BBoxMask],
    *,
    pixel_size_um: float,
) -> tuple[CenterlineSanityFinding, ...]:
    """Return centerline-sanity findings from object-local cilium masks."""

    return tuple(_iter_mask_findings(masks, pixel_size_um))


def _iter_mask_findings(
    masks: Mapping[int, np.ndarray | BBoxMask],
    pixel_size_um: float,
) -> Iterator[CenterlineSanityFinding]:
    for label_id, object_mask in sorted(masks.items()):
        foreground = (
            object_mask.dense
            if isinstance(object_mask, BBoxMask)
            else object_mask
        )
        try:
            trace_skeletonize_path(
                np.asarray(foreground, dtype=bool), pixel_size_um=pixel_size_um
            )
        except CenterlineExtractionError as exc:
            reason = _classify_centerline_error(exc)
            yield CenterlineSanityFinding(
                label_id=int(label_id),
                reason=reason,
                message=(
                    f"cilium {int(label_id)}: "
                    f"{_REASON_TO_MESSAGE_FRAGMENT[reason]}. "
                    "Re-edit the mask in Masks."
                ),
            )


def _classify_centerline_error(exc: BaseException) -> str:
    text = str(exc).lower()
    # Match the ValueError messages ciliascope.numerics.centerline
    # .trace_skeleton_path and the thinning tracer in measurement.estimators
    # .centerline raise, which CenterlineExtractionError wraps.
    # The substrings below are stable fragments of those messages.
    if "no foreground pixels" in text or "empty" in text:
        return "empty_skeleton"
    if "one pixel" in text or "single pixel" in text:
        return "single_pixel"
    if "closed loop" in text or "no endpoints" in text:
        return "closed_loop"
    if "multiple connected components" in text or "disconnected" in text:
        return "disconnected"
    if "diameter" in text:
        return "degenerate_diameter"
    if "endpoint" in text:
        return "insufficient_endpoints"
    raise RuntimeError(f"unrecognized centerline error: {exc!r}") from exc
