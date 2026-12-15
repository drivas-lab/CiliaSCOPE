"""Spatial-envelope math for an edit session, as pure array logic.

When an annotator edits one existing instance, brush writes that land
far from that instance's footprint should not be allowed to corrupt
distant regions. The envelope is a dilated bounding box of the
instance; a write outside it is reverted to the session-start snapshot,
unless it lands on a same-target instance the active stroke overlapped
(a deliberate passive overlap, which is preserved).

The functions here take label arrays and bounding boxes and return label
arrays and bounding boxes; the caller decides when to run the check and
applies the returned correction.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.data.labels import foreground_labels

Bbox = tuple[slice, slice]

# How far beyond an instance's bounding box an edit may reach, as a physical
# length so the allowed region does not change with the acquisition's
# magnification. A primary cilium is typically 1-5 µm long (up to ~10 µm in
# some cell types) and the typical pixel size is ~0.09 µm/px, so 4.5 µm is
# near the top of the typical length range: enough to extend a cilium by about
# one typical length, and still small against a field of view of ~90 µm or
# more, so a stroke on a neighbouring object is still reverted. At 0.09 µm/px
# it is 50 px.
EDIT_ENVELOPE_MARGIN_UM = 4.5

# The typical pixel size of a cilium image: the 0.09 µm/px entry of the
# pixel-size catalog (ciliascope/knowledge/data/pixel_size_catalog.yaml), the
# Nyquist pixel size 488 nm / (4 * 1.4 NA) of a 60x / 1.4 NA confocal. It is
# written here rather than read at import so editing does not depend on the
# knowledge pack loading; a test reads the catalog file and holds this value,
# through the uncalibrated margin, to that entry.
_TYPICAL_PIXEL_SIZE_UM = 0.09


def envelope_margin_px(pixel_size_um: float) -> int:
    """Return ``EDIT_ENVELOPE_MARGIN_UM`` as a whole number of pixels.

    The margin is rounded up so the allowed region is never narrower than the
    physical margin, and is at least one pixel. The quotient is rounded to
    nine decimals before the ceiling so a ratio that is an exact integer in
    decimal (4.5 / 0.09 = 50) is not pushed up a pixel by float error.
    ``pixel_size_um`` must be a positive finite length; there is no default,
    because a guessed pixel size would silently change the physical margin.
    """

    if not math.isfinite(pixel_size_um) or pixel_size_um <= 0:
        raise ValueError(
            "pixel_size_um must be a positive finite pixel size in µm/px, "
            f"got {pixel_size_um!r}"
        )
    return max(1, math.ceil(round(EDIT_ENVELOPE_MARGIN_UM / pixel_size_um, 9)))


# The margin for an image whose pixel size has not been set. Such an image has
# no physical scale, so the margin cannot be a length; it is the pixel count
# the physical margin gives at the typical pixel size (50 px). Annotation stays
# possible on an uncalibrated image, and the margin becomes physical as soon
# as the pixel size is set.
UNCALIBRATED_EDIT_ENVELOPE_MARGIN_PX = envelope_margin_px(_TYPICAL_PIXEL_SIZE_UM)


def edit_envelope_margin_px(pixel_size_um: float | None) -> int:
    """The margin, in pixels, for an edit on an image with this pixel size.

    A pixel size that is not a positive finite length (unset, zero or not a
    number) gives no physical scale, so the image gets the uncalibrated pixel
    margin and the edit proceeds; a valid one gives
    :func:`envelope_margin_px`.
    """

    if (
        pixel_size_um is None
        or not math.isfinite(float(pixel_size_um))
        or float(pixel_size_um) <= 0
    ):
        return UNCALIBRATED_EDIT_ENVELOPE_MARGIN_PX
    return envelope_margin_px(float(pixel_size_um))


def compute_envelope_bbox(
    mask: np.ndarray, instance_id: int, margin_px: int
) -> Bbox | None:
    """Return the instance's bounding box dilated by ``margin_px`` and
    clamped to the image, or ``None`` when the instance is absent."""

    binary = np.asarray(mask) == int(instance_id)
    if not np.any(binary):
        return None
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    row_indices = np.where(rows)[0]
    col_indices = np.where(cols)[0]
    h, w = binary.shape
    r_start = max(0, int(row_indices[0]) - margin_px)
    r_stop = min(h, int(row_indices[-1]) + 1 + margin_px)
    c_start = max(0, int(col_indices[0]) - margin_px)
    c_stop = min(w, int(col_indices[-1]) + 1 + margin_px)
    return (slice(r_start, r_stop), slice(c_start, c_stop))


def union_bbox(a: Bbox | None, b: Bbox | None) -> Bbox | None:
    """Return the smallest bounding box covering both inputs.

    Used to grow the envelope monotonically as the instance grows: an
    envelope only ever expands across a session, so a region the
    annotator legitimately extended into stays editable even after a
    later erase shrinks the footprint again.
    """

    if a is None:
        return b
    if b is None:
        return a
    return (
        slice(min(a[0].start, b[0].start), max(a[0].stop, b[0].stop)),
        slice(min(a[1].start, b[1].start), max(a[1].stop, b[1].stop)),
    )


def _touched_instance_bboxes(
    data: np.ndarray,
    snapshot: np.ndarray,
    instance_id: int,
    margin_px: int,
) -> list[Bbox]:
    """Dilated bounding boxes of same-target instances the active stroke
    hit. A pixel the active instance now owns that belonged to another
    non-zero instance in the snapshot marks a same-target collision; each
    such instance's pre-stroke footprint joins the protected region so the
    overlap is preserved rather than reverted."""

    took = (
        (data == int(instance_id))
        & (snapshot != int(instance_id))
        & (snapshot != 0)
    )
    if not np.any(took):
        return []
    displaced = foreground_labels(snapshot[took])
    bboxes: list[Bbox] = []
    for other_id in displaced:
        bbox = compute_envelope_bbox(snapshot, other_id, margin_px)
        if bbox is not None:
            bboxes.append(bbox)
    return bboxes


def revert_outside_envelope(
    *,
    data: np.ndarray,
    snapshot: np.ndarray,
    instance_id: int,
    envelope_bbox: Bbox,
    margin_px: int,
) -> tuple[np.ndarray, int]:
    """Revert out-of-envelope changes back to the snapshot.

    Returns ``(corrected, num_reverted)``. Every pixel that lies outside
    ``envelope_bbox`` (and outside any same-target instance the active
    stroke overlapped) and differs from ``snapshot`` is restored to its
    snapshot value. The input arrays are never mutated; when nothing is
    reverted the input ``data`` is returned unchanged with a count of 0.
    """

    data = np.asarray(data)
    snapshot = np.asarray(snapshot)

    outside = np.ones(data.shape, dtype=bool)
    outside[envelope_bbox[0], envelope_bbox[1]] = False
    for bbox in _touched_instance_bboxes(data, snapshot, instance_id, margin_px):
        outside[bbox[0], bbox[1]] = False

    violations = outside & (data != snapshot)
    count = int(np.count_nonzero(violations))
    if count == 0:
        return data, 0

    corrected = data.copy()
    corrected[violations] = snapshot[violations]
    return corrected, count
