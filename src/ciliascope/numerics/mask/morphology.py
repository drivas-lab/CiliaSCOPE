"""Binary morphology with a disk, hole filling, and the exact Euclidean distance transform.

Dilation, erosion and closing give the masks of
``scipy.ndimage.binary_dilation``, ``binary_erosion`` and ``binary_closing``
with the disk structuring element of :func:`disk_structuring_element` and
scipy's default border handling. Hole filling is
``scipy.ndimage.binary_fill_holes`` with the 4- or 8-neighbour structuring
element of the requested background connectivity.

Notes
-----
Positions outside the array are background (``border_value = 0``): there is
no wraparound, erosion removes foreground within the radius of the array
edge, and closing (dilation then erosion) can therefore remove foreground
near the edge as well as add it.

Dilation and erosion are computed from the exact squared Euclidean distance
transform rather than by scanning every disk offset: a pixel dilates exactly
when some foreground pixel lies at squared distance ``<= r**2``, which is the
definition of the disk. The cost is one distance transform whatever the
radius, where an offset scan costs the disk's area per pixel (the basal-body
search dilates by up to 50 px for every cilium, and nucleus merging closes
by up to 64 px). The tests check both against scipy's offset-scan
morphology.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ciliascope.numerics.mask._validation import bool_mask
from ciliascope.numerics.mask.connected_components import (
    _connectivity, _nonnegative_integer, label,
)
from ciliascope.numerics.units import validate_pixel_size_um

#: The smallest width the optics resolve in a fluorescence image, in
#: micrometres. A cilium (0.2-0.3 um) is imaged at about this width whatever
#: its axoneme. 0.25 um is the figure for a high-numerical-aperture
#: objective; at lower aperture the resolution is coarser, so the bound errs
#: towards leaving a hole open. Use: :func:`fill_unresolved_interior_holes`.
DIFFRACTION_LIMITED_WIDTH_UM = 0.25


def disk_structuring_element(radius_px: int) -> np.ndarray:
    """Disk structuring element of a given radius.

    Parameters
    ----------
    radius_px : int
        Disk radius in pixels, a non-negative integer.

    Returns
    -------
    numpy.ndarray
        Boolean ``(2r + 1, 2r + 1)`` array centred on the middle pixel,
        ``True`` where ``dy**2 + dx**2 <= r**2`` (inclusive). Radius ``0`` is
        the single-pixel identity element.

    Raises
    ------
    TypeError
        If ``radius_px`` is a bool or not an integer.
    ValueError
        If ``radius_px`` is negative or ``2 * r**2`` does not fit in int64.
    """
    radius = _nonnegative_integer(radius_px, "radius_px")
    if 2 * radius * radius > np.iinfo(np.int64).max:
        raise ValueError("radius_px squared disk offsets must fit in int64")
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    return dy * dy + dx * dx <= radius * radius


def squared_euclidean_distance_transform(feature: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance from every cell to the nearest ``True`` cell.

    Parameters
    ----------
    feature : numpy.ndarray
        2-D boolean array; ``True`` cells are the features.

    Returns
    -------
    numpy.ndarray
        ``int64`` array of the feature's shape; ``result[p]`` is the integer
        ``dr**2 + dc**2`` to the nearest feature cell. When ``feature`` has no
        ``True`` cell, every cell holds the sentinel ``rows**2 + cols**2 + 1``,
        strictly larger than any realisable in-array squared distance, so an
        all-background field reads as unreachable without a special infinity.

    Raises
    ------
    TypeError
        If ``feature`` is not boolean.
    ValueError
        If ``feature`` is not 2-D, a coordinate does not fit SciPy's int32
        feature indices, or the sentinel does not fit int64.

    Notes
    -----
    The nearest feature is found by the exact feature transform of
    ``scipy.ndimage.distance_transform_edt`` (an exact algorithm, not a
    chamfer approximation); the squared distance is then formed in integer
    arithmetic from the integer offset, so the squared field is exact. Any
    nearest feature gives the same squared distance, so ties between
    equidistant features do not affect the result. A consumer needing the
    Euclidean distance converts the integer field to float64 and takes one
    ``sqrt`` at the end (:func:`euclidean_distance_transform`).
    """
    feature = bool_mask(feature, "feature")
    rows, cols = feature.shape
    if max(rows, cols) - 1 > np.iinfo(np.int32).max:
        raise ValueError("feature shape coordinates must fit SciPy's int32 feature indices")
    if rows * rows + cols * cols + 1 > np.iinfo(np.int64).max:
        raise ValueError("feature shape squared distances must fit in int64")
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.int64)
    if not feature.any():
        unreachable = rows * rows + cols * cols + 1
        return np.full((rows, cols), unreachable, dtype=np.int64)
    # distance_transform_edt measures each nonzero cell's distance to the
    # nearest zero cell, so the feature cells are passed as the zeros.
    nearest = ndimage.distance_transform_edt(
        ~feature, return_distances=False, return_indices=True
    )
    row_index, col_index = np.indices((rows, cols), dtype=np.int64)
    d_row = nearest[0].astype(np.int64) - row_index
    d_col = nearest[1].astype(np.int64) - col_index
    return d_row * d_row + d_col * d_col


def _euclidean_distance_px(feature: np.ndarray) -> np.ndarray:
    return np.sqrt(squared_euclidean_distance_transform(feature).astype(np.float64))


def euclidean_distance_transform(feature) -> np.ndarray:
    """Exact Euclidean distance in pixels from each cell to the nearest ``True`` cell.

    Parameters
    ----------
    feature
        2-D boolean array; ``True`` cells are the features.

    Returns
    -------
    numpy.ndarray
        ``float64`` distances in pixels. When ``feature`` has no ``True``
        cell, every cell holds ``sqrt(rows**2 + cols**2 + 1)``, larger than the
        longest possible in-array distance.

    Raises
    ------
    TypeError
        If ``feature`` is not boolean.
    ValueError
        As :func:`squared_euclidean_distance_transform`.

    Notes
    -----
    The ``sqrt`` of :func:`squared_euclidean_distance_transform`, taken once,
    after conversion of the exact integer squared field to float64. When the
    squared distance is exactly representable as float64, this is the
    correctly rounded ``sqrt(dr**2 + dc**2)``; larger integers can round at
    the conversion before the square root.
    """
    return _euclidean_distance_px(bool_mask(feature, "feature"))


_BACKGROUND_STRUCTURES = {
    4: ndimage.generate_binary_structure(2, 1),
    8: ndimage.generate_binary_structure(2, 2),
}


def binary_dilate(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary dilation by the disk of ``radius_px``.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.
    radius_px : int
        Disk radius in pixels, a non-negative integer.

    Returns
    -------
    numpy.ndarray
        Boolean mask, ``True`` where some foreground pixel lies within
        ``radius_px`` (squared distance ``<= radius_px**2``). An empty mask
        dilates to an empty mask at every radius.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean, or ``radius_px`` is a bool or not an
        integer.
    ValueError
        If ``mask`` is not 2-D or ``radius_px`` is negative.

    Notes
    -----
    The distance criterion holds exactly when the disk centred on the pixel
    covers a foreground pixel; the disk is symmetric, so the
    structuring-element reflection scipy applies changes nothing.
    """
    mask = bool_mask(mask)
    radius = _nonnegative_integer(radius_px, "radius_px")
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    return squared_euclidean_distance_transform(mask) <= radius * radius


def binary_erode(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary erosion by the disk of ``radius_px``, outside the array counting as background.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.
    radius_px : int
        Disk radius in pixels, a non-negative integer.

    Returns
    -------
    numpy.ndarray
        Boolean mask, ``True`` where every disk position over the pixel is
        foreground: the nearest background pixel is farther than
        ``radius_px`` and the disk does not reach past the array edge.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean, or ``radius_px`` is a bool or not an
        integer.
    ValueError
        If ``mask`` is not 2-D or ``radius_px`` is negative.

    Notes
    -----
    Only the four cardinal edge distances are needed, because every disk
    offset has ``|dr|`` and ``|dc|`` at most ``radius_px``, so a diagonal
    out-of-bounds position cannot enter the disk while all four cardinal
    extents stay in bounds.
    """
    mask = bool_mask(mask)
    radius = _nonnegative_integer(radius_px, "radius_px")
    rows, cols = mask.shape
    distance_sq = squared_euclidean_distance_transform(~mask)
    row_index = np.arange(rows, dtype=np.int64)
    col_index = np.arange(cols, dtype=np.int64)
    row_edge = np.minimum(row_index + 1, rows - row_index)
    col_edge = np.minimum(col_index + 1, cols - col_index)
    edge_distance = np.minimum(row_edge[:, None], col_edge[None, :])
    return (distance_sq > radius * radius) & (edge_distance > radius)


def binary_close(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary closing (dilation then erosion) by the disk of ``radius_px``.

    Fills gaps and concavities narrower than the disk while leaving wider
    ones open.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.
    radius_px : int
        Disk radius in pixels, a non-negative integer.

    Returns
    -------
    numpy.ndarray
        The closed boolean mask. Outside the array counts as background in
        the erosion, so foreground within ``radius_px`` of the array edge can
        be removed.

    Raises
    ------
    TypeError, ValueError
        As :func:`binary_dilate`.
    """
    return binary_erode(binary_dilate(mask, radius_px), radius_px)


def fill_holes(mask: np.ndarray, connectivity: int) -> np.ndarray:
    """Fill interior holes of a boolean mask under a chosen background connectivity.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D boolean mask.
    connectivity : int
        Background connectivity, 4 or 8.

    Returns
    -------
    numpy.ndarray
        The mask with every hole set to foreground and everything else
        unchanged. A hole is a maximal background region not connected to
        the array border through other background pixels under
        ``connectivity``. Under connectivity 4, the
        ``scipy.ndimage.binary_fill_holes`` default, a background region
        reaching the border only through a diagonal step is a hole; under
        connectivity 8 it counts as exterior and stays open.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean, or ``connectivity`` is a bool or not an
        integer.
    ValueError
        If ``mask`` is not 2-D or ``connectivity`` is not 4 or 8.
    """
    mask = bool_mask(mask)
    connectivity = _connectivity(connectivity)
    return ndimage.binary_fill_holes(mask, structure=_BACKGROUND_STRUCTURES[connectivity])


def binary_fill_holes(mask) -> np.ndarray:
    """Fill the holes of a boolean mask whose background is 4-connected.

    :func:`fill_holes` under connectivity 4, the ``scipy.ndimage`` default.

    Parameters
    ----------
    mask
        2-D boolean mask.

    Returns
    -------
    numpy.ndarray
        The filled boolean mask.

    Raises
    ------
    TypeError, ValueError
        As :func:`fill_holes`.
    """
    return fill_holes(mask, 4)


def max_unresolved_span_px(pixel_size_um: float) -> int:
    """The most pixels a hole may span in one direction and still be filled.

    Parameters
    ----------
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    int
        The largest whole number of pixels whose length, times
        ``pixel_size_um``, is at most :data:`DIFFRACTION_LIMITED_WIDTH_UM`:
        2 at 0.0901 um/px (0.18 um; 3 px is 0.27 um), 5 at 0.05 um/px and 2
        at 0.125 um/px (both exactly 0.25 um), 1 at 0.2 um/px, and 0 above
        0.25 um/px, where no hole is filled.

    Raises
    ------
    ValueError
        If ``pixel_size_um`` is not finite and strictly positive.

    Notes
    -----
    The quotient carries a tolerance of 1e-9 px, so a pixel size that
    divides the bound exactly gives the exact count even when the
    floating-point quotient falls a rounding error short of it.
    """
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    return math.floor(DIFFRACTION_LIMITED_WIDTH_UM / pixel_size_um + 1e-9)


def fill_unresolved_interior_holes(mask, *, pixel_size_um: float) -> np.ndarray:
    """Fill the interior holes of an object mask that the optics cannot resolve.

    The enclosed background is what :func:`fill_holes` under connectivity 4
    (the ``scipy.ndimage.binary_fill_holes`` rule) fills; everything beyond
    the array edge counts as background. A hole is an 8-connected component
    of that enclosed background, and it is filled when both its extents, the
    number of rows it spans times ``pixel_size_um`` and the number of columns
    it spans times ``pixel_size_um``, are at most
    :data:`DIFFRACTION_LIMITED_WIDTH_UM`.

    Parameters
    ----------
    mask
        2-D boolean object mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    numpy.ndarray
        The mask with its unresolved holes filled. Every other pixel is
        unchanged, and a mask with no such hole is returned as an equal copy.

    Raises
    ------
    TypeError
        If ``mask`` is not boolean.
    ValueError
        If ``mask`` is not 2-D or ``pixel_size_um`` is not finite and
        strictly positive.

    Notes
    -----
    Enclosure is decided under 4-connectivity, so a background pixel that
    touches the outside only at a corner is enclosed. Extent is measured
    under 8-connectivity, because enclosed pixels that touch at a corner are
    one gap to the optics: a one-pixel slit running diagonally is a staircase
    of pixels no two of which share an edge, and judged one pixel at a time
    every step would pass the bound and the whole slit would be filled.

    Why this bound: a background gap smaller than the optical resolution in
    every direction cannot be background the cilium encloses, because
    nothing that small is resolved; it is a pixel or a few that a threshold
    left out of the object. Unfilled, the skeleton loops round it: next to an
    end the loop takes the place of that end and no centre line is left, and
    in the middle the path detours round one side of the hole. Background
    that a cilium really encloses, the opening of a cilium curled into a
    lasso or the slit between the two arms of a hairpin whose tip touches its
    shaft, is longer than the resolution in at least one direction, so it
    stays open and the skeleton keeps its closed loop. At 0.09 um/px the bound
    admits holes spanning at most 2 px each way (3 px is 0.27 um); at
    0.2 um/px, one pixel.

    The bound is the same physical length at every pixel size. It is applied
    as a whole number of pixels, :func:`max_unresolved_span_px`, so a span
    whose length equals the bound is filled whatever the rounding of
    ``span_px * pixel_size_um``.
    """
    mask = bool_mask(mask)
    max_span_px = max_unresolved_span_px(pixel_size_um)
    rows_present = np.flatnonzero(mask.any(axis=1))
    if rows_present.size == 0:
        return mask.copy()
    cols_present = np.flatnonzero(mask.any(axis=0))
    row_slice = slice(int(rows_present[0]), int(rows_present[-1]) + 1)
    col_slice = slice(int(cols_present[0]), int(cols_present[-1]) + 1)
    # The object's bounding box with one background pixel all round. Every
    # hole lies inside the box, and the border ring is connected to all the
    # background outside it, so the holes found here are those of the whole
    # array with everything beyond its edge counted as background.
    padded = np.pad(mask[row_slice, col_slice], 1)
    holes = fill_holes(padded, 4) & ~padded
    if not holes.any():
        return mask.copy()
    hole_labels, _hole_count = label(holes, 8)
    unresolved = [
        hole_id
        for hole_id, (rows, cols) in enumerate(ndimage.find_objects(hole_labels), start=1)
        if rows.stop - rows.start <= max_span_px and cols.stop - cols.start <= max_span_px
    ]
    result = mask.copy()
    if unresolved:
        filled_box = padded | np.isin(hole_labels, unresolved)
        result[row_slice, col_slice] = filled_box[1:-1, 1:-1]
    return result
