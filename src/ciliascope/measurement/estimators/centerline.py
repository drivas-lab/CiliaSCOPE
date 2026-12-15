"""Classical centerline extraction from a cilium-instance binary mask, and the cilium shape gate.

Two extractors each return an ``(N, 2)`` ``float64`` polyline of
``(row, col)`` coordinates running from one end of the cilium to the other:
:func:`trace_skeletonize_path` thins the mask and traces the skeleton, and
:func:`trace_medial_axis_path` traces the medial axis. Both work on the
cilium's :func:`centerline_mask`. The extractors answer only whether a
centerline exists; :func:`admit_filament` separately decides whether the
traced object is shaped like a cilium.

Notes
-----
**Extractors.** Every packaged profile that traces paths from masks selects
``skeletonize``, the extractor's stable name, not the scikit-image function
of that name. ``medial_axis`` takes the EDT ridge from
:func:`skimage.morphology.medial_axis` (seeded, so repeat calls agree) and
thins any residual lateral artifacts with the same thinning before tracing.

**Thinning.** The thinning is Guo and Hall's two-subiteration parallel
thinning as :func:`skimage.morphology.thin` implements it (scikit-image cites
Z. Guo and R. W. Hall, "Parallel thinning with two-subiteration algorithms",
Comm. ACM 32(3):359-373, 1989, and L. Lam, S.-W. Lee and C. Y. Suen,
"Thinning methodologies - a comprehensive survey", IEEE Trans. PAMI 14(9),
p. 879, 1992). Each iteration runs two subiterations. In each, every
foreground pixel's eight neighbours are read at once, and the pixel is
deleted when the subiteration's lookup table marks that neighbourhood: when
it holds exactly one 8-connected run of foreground (condition G1, so a
deletion keeps the object connected), when the lesser of its two counts of
occupied neighbour pairs, Guo and Hall's ``N(p)``, is 2 or 3 (condition G2,
so the end of a one-pixel line, whose count is 1, stays), and when the pixel
lies on the subiteration's side of the object (condition G3 in the first,
G3' in the second). Iterations repeat until one deletes nothing.

The Zhang-Suen lookup table of :func:`skimage.morphology.skeletonize`
deletes a straight run two pixels thick along a diagonal from one end
inwards: on it a 0.3 um wide cilium at 45 degrees and 0.189 um/px keeps a
centre line spanning half its extent, and transposing a straight cilium's
mask moves its centre-line length by up to 6.3 px. Under Guo-Hall thinning
every straight cilium of 0.2-0.6 um mask width at 0.09 and 0.189 um/px, at
every orientation and in either transpose, traces a centre line ending within
one diagonal pixel step of its medial axis's ends. An axis-aligned square is
symmetric under the two subiterations and thins to a single pixel, so it has
no centre line.

**Centre-line mask.** Both extractors thin the mask with the interior holes
filled that the optics cannot resolve
(:func:`ciliascope.numerics.mask.morphology.fill_unresolved_interior_holes`
states the bound and why), so the tracers take ``pixel_size_um``. An
unfilled hole makes the skeleton loop round it, and the widths sampled
beside it are too small. A resolved opening (a lasso, or a hairpin whose tip
touches its shaft) stays open and the skeleton keeps its cycle:
:func:`trace_skeletonize_path` refuses the cilium as a closed loop, while
:func:`trace_medial_axis_path` can return a path through the cycle, because
the medial axis of a wide wall keeps short spurs, so its skeleton has
endpoints as well as the cycle and the diameter traversal runs between them.
:func:`trace_skeletonize_centerline_mask` and
:func:`trace_medial_axis_centerline_mask` trace a centre-line mask a caller
has already formed, so a caller that reads the same mask again (the shape
check, the widths, the endpoint pixels, whether a path stays on its object)
fills it once. Quantities of the mask itself, such as its area, are not
measured here and stay on the mask as drawn.

**Tracing.** :func:`ciliascope.numerics.centerline.trace_skeleton_path`
returns the BFS-diameter path between skeleton endpoints: on the
tree-shaped skeleton of a single cilium that is the longest simple path, so
end-spurs and side branches fall away; on a skeleton with cycles it is a
deterministic endpoint-to-endpoint path but not necessarily the longest.
Traversal is 8-connected, an endpoint is a pixel whose skeleton neighbours
form one unbroken run around it (one neighbour, or the corner of a
three-pixel triangle at a tip, where Guo-Hall thinning of an end wider than
the shaft leaves a short bar across the stem), and ties break by
``(row, col)`` order. An empty, single-pixel, single-endpoint or
disconnected skeleton raises :class:`CenterlineExtractionError`, which the
measurement run records as a ``failed_input`` row rather than a malformed
polyline. So does a closed loop: :func:`trace_skeletonize_centerline_mask`
refuses any skeleton that encloses background, before tracing, because a
loop whose ends are pointed keeps a short spur into each point and would
otherwise be traced down one side, a path through half the cilium.

**Calibration.** Compare length, width, curvature and Hausdorff error
at each mask width with the installed version of scikit-image. Its
behavior on two-pixel-wide masks can vary between versions.
"""

from __future__ import annotations

import numpy as np
from skimage.morphology import medial_axis, thin

from ciliascope.numerics.centerline import trace_skeleton_path
from ciliascope.numerics.geometry.path import cumulative_chord_length
from ciliascope.numerics.mask.morphology import (
    binary_fill_holes,
    fill_unresolved_interior_holes,
)
from ciliascope.numerics.mask.shape_descriptors import compute_shape_axis_ratio
from ciliascope.numerics.width import width_path_edt


class CenterlineExtractionError(ValueError):
    """The centerline extractor cannot produce a valid polyline for this mask.

    Distinct from a malformed-mask error because the mask itself may be
    well-formed (single connected component, binary) and yet not admit a
    1-pixel-thin endpoint-to-endpoint skeleton, as in an annulus (a cilium
    curled into a closed loop whose opening the optics resolve), whose
    skeleton is a closed loop. The measurement run records this as
    ``failed_input`` for the affected cilium without aborting the rest of the
    per-cilium loop.
    """


class NonFilamentousObjectError(CenterlineExtractionError):
    """The mask admits a centerline but is not shaped like a cilium.

    A square, and a small filled disc, both thin to a short chain with two
    ends. The arclength of that chain is reported in micrometres exactly as a
    filament's is, and nothing downstream can tell them apart, so a blobby
    false positive would contribute a meaningless length to whatever
    distribution it lands in.

    Raised by :func:`admit_filament` (whose Notes say why the extractors do
    not raise it). A subclass of :class:`CenterlineExtractionError`, so a
    caller that treats any unmeasurable object as ``failed_input`` handles
    it, while a caller that wants to tell the two apart can catch this
    instead.
    """


# The cilium shape gate (`admit_filament`): an object is refused when its
# centre-line mask has fewer than `CILIUM_SHAPE_PIXEL_FLOOR` pixels, or when its
# axis ratio is under `CILIUM_AXIS_RATIO_FLOOR` and its `skeletonize` elongation
# is under `ISOTROPIC_PATH_ELONGATION_CEILING`. The three thresholds
# describe the limits observed for isotropic calibration shapes across
# random and lattice poses. These shapes include squares, filled discs
# and regular polygons with five, six or eight sides. The thresholds
# exclude every calibration shape while limiting the rejection of true
# cilia, since rejecting short cilia biases the measured length distribution.
# A blob's pixel pattern depends on its size in pixels and its pose, not on the
# pixel size, so past the pixel floor the separation holds at every pixel size,
# whether or not the instance filter's 0.80 um^2 area floor ran first.

# Separates cilia from isotropic blobs by second-moment axis ratio, which is
# exactly 1 for a continuum shape with three-fold or higher symmetry and departs
# from 1 in a blob only by pixelation. Rule: the greatest ratio of calibration
# blobs of at least 22 px (the instance filter's count at the coarsest
# calibration acquisition, 0.189 um/px), 1.3628, times 1.01. The
# held-out blobs reach the same 1.3628. Margin: straight tubes 1-10 um long at
# mask widths 0.2-1.0 um measure at least 1.6859, 0.31 above the floor.
CILIUM_AXIS_RATIO_FLOOR = 1.3763979906158788

# Lets a long cilium bent nearly into a circle, whose moments are close to
# round, keep its length: no blob's centre line is this many times its width.
# Rule: the greatest `skeletonize` elongation of the same calibration blobs,
# 3.4689, times 1.01; the held-out blobs reach 3.3547. Derived under
# scikit-image 0.26.0 and SciPy 1.18.1 (a Zhang-Suen thinning gives the same
# blobs 3.2172). The `skeletonize` line is read whichever extractor traced the
# path, so every profile admits the same objects; the `medial_axis` elongation
# of a rotated square keeps rising with more poses and has no envelope. Of the
# simulated bent tubes, the only ones refused are 41 of the 48 draws of
# 3 um cilia 0.8-1.0 um wide bent 270 degrees, whose bend closes them into a
# blob.
ISOTROPIC_PATH_ELONGATION_CEILING = 3.5036182299199243

# The fewest pixels whose moments can tell a blob from an elongated object (two
# pixels have no minor axis). Rule: one more than the largest calibration blob
# the two thresholds above admit (a 20 px hexagon at 1.4639); no held-out blob
# of at least that many pixels is admitted. It is at most the instance filter's
# 22 px at 0.189 um/px by construction, and above its 20 px at 0.20 um/px,
# where it refuses the filter's smallest blobs itself. The calibration
# showed no loss at 0.05 and 0.09 um/px. At 0.189 and 0.20 um/px it
# refuses most 1 um cilia with masks up to 0.5 um wide, some 1.5-2 um ones, and
# some up to 5 um whose mask is narrower than two pixels, but no
# cilium longer than 2 um with a resolved mask width; at 1.00 um/px, which does
# not resolve a cilium, it refuses every one.
CILIUM_SHAPE_PIXEL_FLOOR = 21


def trace_medial_axis_path(mask: np.ndarray, *, pixel_size_um: float) -> np.ndarray:
    """Return the medial-axis-derived endpoint-to-endpoint centerline polyline.

    Parameters
    ----------
    mask : np.ndarray
        One cilium's 2-D foreground.
    pixel_size_um : float
        Pixel size in micrometres; sets the hole-fill bound of
        :func:`centerline_mask`.

    Returns
    -------
    np.ndarray
        ``(N, 2)`` ``float64`` ``(row, col)`` polyline traced by
        :func:`trace_medial_axis_centerline_mask` on the centre-line mask.

    Raises
    ------
    TypeError
        If ``mask`` is not a NumPy array.
    ValueError
        If ``mask`` is not 2-D.
    CenterlineExtractionError
        If the mask is empty or its skeleton is degenerate.
    """

    return trace_medial_axis_centerline_mask(
        centerline_mask(_validate_mask(mask), pixel_size_um=pixel_size_um)
    )


def trace_skeletonize_path(mask: np.ndarray, *, pixel_size_um: float) -> np.ndarray:
    """Return the skeletonize-derived endpoint-to-endpoint centerline polyline.

    Parameters
    ----------
    mask : np.ndarray
        One cilium's 2-D foreground.
    pixel_size_um : float
        Pixel size in micrometres; sets the hole-fill bound of
        :func:`centerline_mask`.

    Returns
    -------
    np.ndarray
        ``(N, 2)`` ``float64`` ``(row, col)`` polyline traced by
        :func:`trace_skeletonize_centerline_mask` on the centre-line mask.

    Raises
    ------
    TypeError
        If ``mask`` is not a NumPy array.
    ValueError
        If ``mask`` is not 2-D.
    CenterlineExtractionError
        If the mask is empty, its skeleton is degenerate, or it is a closed
        loop.
    """

    return trace_skeletonize_centerline_mask(
        centerline_mask(_validate_mask(mask), pixel_size_um=pixel_size_um)
    )


def trace_medial_axis_centerline_mask(centerline: np.ndarray) -> np.ndarray:
    """Trace the medial-axis centerline of a mask that is already a centre-line mask.

    At a two-pixel width the medial axis can keep small lateral artifacts; a
    pass of :func:`thin_centerline_mask` thins them and leaves a one-pixel
    chain unchanged.

    Parameters
    ----------
    centerline : np.ndarray
        :func:`centerline_mask` of one cilium's foreground, used as given.

    Returns
    -------
    np.ndarray
        ``(N, 2)`` ``float64`` ``(row, col)`` endpoint-to-endpoint polyline.

    Raises
    ------
    TypeError
        If ``centerline`` is not a NumPy array.
    ValueError
        If ``centerline`` is not 2-D.
    CenterlineExtractionError
        If the mask is empty or its skeleton is degenerate.
    """

    binary = _validate_mask(centerline)
    # medial_axis breaks ties in processing order pseudo-randomly; any fixed
    # seed makes repeat calls on one mask agree.
    skeleton = medial_axis(binary, rng=0)
    return _trace_skeleton(thin_centerline_mask(skeleton))


def trace_skeletonize_centerline_mask(centerline: np.ndarray) -> np.ndarray:
    """Trace the skeletonize centerline of a mask that is already a centre-line mask.

    Parameters
    ----------
    centerline : np.ndarray
        :func:`centerline_mask` of one cilium's foreground, thinned as given.

    Returns
    -------
    np.ndarray
        ``(N, 2)`` ``float64`` ``(row, col)`` endpoint-to-endpoint polyline.

    Raises
    ------
    TypeError
        If ``centerline`` is not a NumPy array.
    ValueError
        If ``centerline`` is not 2-D.
    CenterlineExtractionError
        If the mask is empty, its skeleton is degenerate, or the skeleton
        encloses background (a closed loop).
    """

    binary = _validate_mask(centerline)
    skeleton = thin_centerline_mask(binary)
    if np.any(binary_fill_holes(skeleton) & ~skeleton):
        # Thinning keeps the mask's holes, so a skeleton enclosing background
        # comes from an opening the hole fill left as resolved: the cilium is
        # a closed loop. A spur at each end of the loop, where the mask has a
        # pointed end, would otherwise give the tracer two endpoints and a
        # path round one side of the loop, a short cut through the cilium.
        raise CenterlineExtractionError(
            "skeleton encloses background; the centerline is a closed loop "
            "with no endpoint-to-endpoint centerline"
        )
    return _trace_skeleton(skeleton)


def thin_centerline_mask(mask: np.ndarray) -> np.ndarray:
    """Thin a centre-line mask to the one-pixel skeleton a centre line is traced on.

    Guo and Hall's parallel thinning as :func:`skimage.morphology.thin`
    implements it, run until an iteration deletes nothing (the module Notes
    give the deletion conditions). Every centre-line skeleton in measurement
    is made here.

    Parameters
    ----------
    mask : np.ndarray
        2-D mask, read as boolean.

    Returns
    -------
    np.ndarray
        Boolean one-pixel skeleton of the same shape.
    """

    return thin(np.asarray(mask, dtype=bool))


def centerline_mask(mask: np.ndarray, *, pixel_size_um: float) -> np.ndarray:
    """The mask a cilium's centre line, and everything read along it, comes from.

    The tracers thin it, and what is read along or checked against a traced
    path (the shape check, the widths, the endpoint pixels, whether the path
    stays on its object) reads it too, so a path through a filled hole is
    judged against the object it was traced from.

    Parameters
    ----------
    mask : np.ndarray
        One cilium's 2-D foreground.
    pixel_size_um : float
        Pixel size in micrometres, which sets the largest hole filled.

    Returns
    -------
    np.ndarray
        A new boolean array: ``mask`` with the interior holes filled that the
        optics cannot resolve
        (:func:`ciliascope.numerics.mask.morphology.fill_unresolved_interior_holes`),
        equal to ``mask`` when it has none.
    """

    return fill_unresolved_interior_holes(
        np.asarray(mask, dtype=bool), pixel_size_um=pixel_size_um
    )


def centerline_endpoint_pixels(
    cilium_mask: np.ndarray,
    *,
    pixel_size_um: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return the two centerline endpoint pixels for one object mask.

    A cilium's centerline is derived from its mask, never drawn by hand,
    so this is the only source of the two ends anything can call a base
    side. The mask is traced through its :func:`centerline_mask` with
    :func:`trace_skeletonize_centerline_mask`.

    Parameters
    ----------
    cilium_mask : np.ndarray
        One object's 2-D foreground.
    pixel_size_um : float
        Pixel size in micrometres.

    Returns
    -------
    tuple of two (int, int) or None
        The ``(row, col)`` pixels of the path's first and last points, or
        ``None`` when no usable centerline exists: an empty or single-pixel
        mask, a closed loop, or a traced path whose ends do not land on
        integer pixels inside the centre-line mask.
    """

    centerline = centerline_mask(cilium_mask, pixel_size_um=pixel_size_um)
    try:
        path = trace_skeletonize_centerline_mask(centerline)
    except CenterlineExtractionError:
        return None
    return endpoint_pixels_from_path(path, centerline)


def endpoint_pixels_from_path(
    path: np.ndarray,
    centerline: np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return the traced path's two ends as integer pixels inside ``centerline``.

    Parameters
    ----------
    path : np.ndarray
        ``(N, 2)`` ``(row, col)`` traced polyline.
    centerline : np.ndarray
        The :func:`centerline_mask` the path was traced from. An end can sit
        on a filled hole pixel, which belongs to that mask but not to the
        cilium mask as drawn.

    Returns
    -------
    tuple of two (int, int) or None
        The first and last points as ``(row, col)`` pixels, or ``None`` when
        the path has fewer than two points or is not ``(N, 2)``, or an end
        is non-finite, more than 1e-6 px from an integer pixel, outside the
        array or outside ``centerline``.
    """
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 2:
        return None
    endpoints: list[tuple[int, int]] = []
    height, width = centerline.shape
    for point in (path[0], path[-1]):
        if not np.isfinite(point).all():
            return None
        rounded = np.rint(point).astype(np.int64)
        if not np.allclose(point, rounded.astype(np.float64), rtol=0.0, atol=1e-6):
            return None
        row, col = int(rounded[0]), int(rounded[1])
        if row < 0 or row >= height or col < 0 or col >= width:
            return None
        if not bool(centerline[row, col]):
            return None
        endpoints.append((row, col))
    return endpoints[0], endpoints[1]


def measured_elongation(path: np.ndarray, centerline: np.ndarray) -> float:
    """How many times longer than it is wide a traced object is.

    Parameters
    ----------
    path : np.ndarray
        ``(N, 2)`` ``(row, col)`` traced polyline.
    centerline : np.ndarray
        The :func:`centerline_mask` the path was traced from, so a filled
        hole beside the path does not narrow the widths.

    Returns
    -------
    float
        Dimensionless ratio of traced arclength (the cumulative chord length)
        to the unweighted mean of the full widths the EDT width estimator
        samples at each path point, both at a pixel size of one.

    Raises
    ------
    CenterlineExtractionError
        If the mean width is not positive.

    Notes
    -----
    The mean is a plain per-sample mean, not the arclength-weighted mean
    reported as ``mean_width_um``: the two differ when samples are unevenly
    spaced, and ``ISOTROPIC_PATH_ELONGATION_CEILING`` was derived with this
    unweighted form, so changing it would need a new ceiling. The
    derivation's fixtures have no holes, so for them the centre-line mask is
    the mask as drawn.
    """

    path = np.asarray(path, dtype=np.float64)
    binary = np.asarray(centerline, dtype=bool)
    arclength_px = float(cumulative_chord_length(path)[-1])
    widths_px = np.asarray(
        width_path_edt(path, binary, 1.0), dtype=np.float64
    )
    mean_width_px = float(np.mean(widths_px))
    if not mean_width_px > 0.0:
        raise CenterlineExtractionError(
            "traced centerline has no measurable width; the mask cannot be a cilium"
        )
    return arclength_px / mean_width_px


def measured_axis_ratio(centerline: np.ndarray) -> float:
    """Major over minor axis of the ellipse with the object's second moments.

    Parameters
    ----------
    centerline : np.ndarray
        The :func:`centerline_mask` a path was traced from.

    Returns
    -------
    float
        :func:`ciliascope.numerics.mask.shape_descriptors.compute_shape_axis_ratio`
        of ``centerline``; orientation-invariant and dimensionless, 1 for an
        isotropic moment tensor.

    Notes
    -----
    For a mask without an interior hole the optics cannot resolve, which is
    nearly every mask, the centre-line mask is the mask as drawn, and the
    ratio equals the ``axis_major_length_um`` over ``axis_minor_length_um``
    the per-cilium table reports. For a mask with such a hole the gate reads
    the filled object the centre line was traced from, while the table's
    axis columns read the mask as drawn.
    """

    return compute_shape_axis_ratio(np.asarray(centerline, dtype=bool))


def admit_filament(path: np.ndarray, centerline: np.ndarray) -> np.ndarray:
    """Return ``path`` unchanged, or refuse an object shaped like a blob.

    Called by the measurement layer once a path exists and before any
    quantity is derived from it.

    Parameters
    ----------
    path : np.ndarray
        The traced polyline; returned unchanged and does not enter the
        decision.
    centerline : np.ndarray
        The :func:`centerline_mask` the path was traced from, on which the
        shape is judged.

    Returns
    -------
    np.ndarray
        ``path``, when the object is admitted.

    Raises
    ------
    NonFilamentousObjectError
        If the mask covers its whole frame (no background to measure a width
        against); if it has fewer than ``CILIUM_SHAPE_PIXEL_FLOOR`` pixels,
        because the moments of so few pixels cannot tell a blob from an
        elongated object (two collinear pixels have no minor axis at all); or
        if its :func:`measured_axis_ratio` is under
        ``CILIUM_AXIS_RATIO_FLOOR`` and either its skeleton has no two-ended
        path (a ring) or the :func:`measured_elongation` of its
        ``skeletonize`` centre line is under
        ``ISOTROPIC_PATH_ELONGATION_CEILING``: roughly isotropic, and with no
        path long enough for its width to be a bent cilium.
    CenterlineExtractionError
        If the escape's skeleton has no measurable width.

    Notes
    -----
    Tracing a centerline and admitting a cilium are separate questions. A
    square or a small disc also thins to a short two-ended chain whose
    arclength would read as a length in micrometres. The extractors answer
    only whether a centerline exists, which is what a mask-integrity check
    needs; answering "no" there for an object that traces perfectly well but
    is not cilium-shaped would conflate two different findings, so the
    extractors never call this function.

    The elongation escape reads the ``skeletonize`` centre line of
    ``centerline`` whichever extractor traced ``path``, so the same objects
    are admitted under every measurement profile. The derivation of the
    three thresholds is given beside their definitions in this module.
    """

    centerline = np.asarray(centerline, dtype=bool)
    if not (~centerline).any():
        # An all-foreground mask has no background to measure a width against.
        # It is also not a cilium: a cilium occupies a small part of its frame.
        raise NonFilamentousObjectError(
            "mask covers its entire frame, so it has no width and no cilium shape"
        )
    pixels = int(np.count_nonzero(centerline))
    if pixels < CILIUM_SHAPE_PIXEL_FLOOR:
        raise NonFilamentousObjectError(
            f"object has {pixels} pixels, fewer than the {CILIUM_SHAPE_PIXEL_FLOOR} "
            "below which its shape cannot be told from a blob's; its centerline "
            "length would not be a cilium length"
        )
    axis_ratio = measured_axis_ratio(centerline)
    if axis_ratio >= CILIUM_AXIS_RATIO_FLOOR:
        return path
    under_floor = (
        f"axis ratio {axis_ratio:.3g} is under the {CILIUM_AXIS_RATIO_FLOOR:.3g} "
        "that no isotropic blob reaches"
    )
    try:
        skeleton = trace_skeletonize_centerline_mask(centerline)
    except CenterlineExtractionError as error:
        raise NonFilamentousObjectError(
            f"{under_floor}, and its skeleton has no two-ended path that could "
            f"show a bent cilium ({error}); its centerline length would not be a "
            "cilium length"
        ) from error
    elongation = measured_elongation(skeleton, centerline)
    if elongation < ISOTROPIC_PATH_ELONGATION_CEILING:
        raise NonFilamentousObjectError(
            f"{under_floor}, and its skeleton is {elongation:.3g} times its width, "
            f"under the {ISOTROPIC_PATH_ELONGATION_CEILING:.3g} that would mark a "
            "bent cilium; its centerline length would not be a cilium length"
        )
    return path


def _validate_mask(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise TypeError(
            f"mask must be a numpy.ndarray, got {type(mask).__name__}"
        )
    if mask.ndim != 2:
        raise ValueError(
            f"mask must be 2-D (row, col), got shape {mask.shape}"
        )
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        raise CenterlineExtractionError("mask has no foreground pixels")
    return binary


def _trace_skeleton(skeleton: np.ndarray) -> np.ndarray:
    """Trace the BFS-diameter path through an 8-connected skeleton.

    Two breadth-first searches: from the first endpoint find the farthest
    pixel ``A``, then from ``A`` the farthest pixel ``B``; the polyline is
    the BFS path from ``A`` to ``B``. On a tree this is the longest simple
    path (the two-pass tree-diameter result; see Cormen et al.,
    *Introduction to Algorithms*, exercise on tree diameter). The tracer's refusals
    of degenerate skeletons are re-raised as
    :class:`CenterlineExtractionError`.
    """

    skeleton = np.asarray(skeleton, dtype=bool)
    try:
        return trace_skeleton_path(skeleton)
    except ValueError as err:
        raise CenterlineExtractionError(str(err)) from err
