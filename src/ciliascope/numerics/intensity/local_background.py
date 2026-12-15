"""Local background around each cilium, and its intensities with it taken off.

A cilium's detector values sit on a background of out-of-focus light,
cytoplasmic signal and camera offset that varies across the field. This
module estimates that background from a ring of pixels around each cilium
and reports the cilium's intensities with it subtracted.
:func:`local_background_regions` builds the regions,
:func:`local_background_scalars` reduces one channel over them, and
:func:`bin_grown_region_along_path` bins the grown region along the
centerline.

Notes
-----
Geometry, for cilium ``c`` with mask ``M_c`` in a field of instance labels.
``d_c(x)`` is the distance in pixels from pixel centre ``x`` to the cilium
under the square-union model: each mask pixel is a closed unit square and
the distance is to the nearest exposed face of those squares
(:func:`ciliascope.numerics.geometry.boundary_faces`); it is zero on
``M_c``. Every radius is given in micrometres and converted to pixels with
:func:`ciliascope.numerics.units.um_to_px` before it is compared, and a
radius that lands on a grid distance, up to the rounding of that
conversion, counts as equal to it (:data:`RADIUS_RELATIVE_TOLERANCE`).

* The **grown region** ``G_c`` is ``M_c`` together with every in-image pixel
  that lies in no cilium's mask, has ``d_c(x) <= growth``, and is strictly
  nearer to ``c`` than to every other cilium ``k`` with ``d_k(x) <= growth``.
  A pixel equidistant from two cilia belongs to neither. Growing the mask
  collects the light the optics spread just beyond its edge.
* The **ring** ``R_c`` is every in-image pixel with
  ``growth + gap <= d_c(x) <= growth + gap + width`` that lies farther than
  ``growth`` from every cilium, ``c`` included, so no pixel of any grown
  region is read as background. Distances from the grown region are taken
  as ``d_c - growth``, the exact distance from the continuous grown mask,
  so the ring does not depend on how the grown region falls on the pixels.
* **Edge loss.** Over the unbounded pixel grid the distance band alone (no
  other cilium excluded) holds ``n_geom`` positions, ``n_off`` of them
  outside the image; the ring's edge-lost fraction is ``n_off / n_geom``.
  The grown region's is the same count for ``d_c <= growth`` before pixels
  are shared out between cilia. Positions beyond the image are evaluated at
  their integer coordinates; the image is never padded.

Background statistics over the ring: ``B`` is the median (for an even count
the mean of the two middle values), ``MAD`` the median of ``|X - B|``,
unscaled, and ``n`` the pixel count. The standard error of the median is
``sqrt(pi/2) * sigma / sqrt(n)``, the asymptotic standard error of a sample
median of normal values, with ``sigma`` estimated as ``MAD`` over the upper
quartile point of the standard normal. No minimum pixel count is imposed:
the background is unmeasurable only when the ring is empty, and every other
cilium reports ``n``, ``MAD`` and the standard error so a reader can judge
its precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from ciliascope.numerics._text import float_text
from ciliascope.numerics.geometry import boundary_faces, points_to_faces_distance_sq
from ciliascope.numerics.geometry.path import cumulative_chord_length_um
from ciliascope.numerics.intensity._validation import bounded_integer
from ciliascope.numerics.intensity.profile import float_image
from ciliascope.numerics.intensity.saturation import ChannelClipping
from ciliascope.numerics.intensity.within_mask import compute_intensity_within_mask_scalars
from ciliascope.numerics.units import um_to_px, validate_finite_um, validate_pixel_size_um

#: Asymptotic standard error of a sample median in units of ``sigma / sqrt(n)``
#: for normally distributed values.
MEDIAN_STANDARD_ERROR_FACTOR = math.sqrt(math.pi / 2)

#: ``sigma`` per unit of unscaled MAD for normally distributed values: the
#: reciprocal of the standard normal's upper quartile point (about 1.4826).
MAD_TO_SIGMA = 1.0 / float(norm.ppf(0.75))

LOCAL_BACKGROUND_SCALAR_IDS: tuple[str, ...] = (
    "background_median_au",
    "background_mad_au",
    "background_pixel_count",
    "background_median_standard_error_au",
    "background_ring_edge_lost_fraction",
    "grown_region_pixel_count",
    "grown_region_edge_lost_fraction",
    "total_intensity_grown_region_au",
    "total_intensity_grown_region_subtracted_au",
    "mean_intensity_within_mask_subtracted_au",
    "median_intensity_within_mask_subtracted_au",
    "max_intensity_within_mask_subtracted_au",
    "saturated_pixel_fraction_grown_region",
    "saturated_pixel_fraction_background_ring",
)
"""The per-cilium scalars :func:`local_background_scalars` returns, in order."""

#: Relative tolerance within which a squared radius is taken to equal a
#: squared pixel-centre distance. See :func:`_within_radius`.
RADIUS_RELATIVE_TOLERANCE = 16.0 * float(np.finfo(np.float64).eps)


def _within_radius(distance_sq_px2: np.ndarray, radius_px: float) -> np.ndarray:
    """``d <= radius`` on squared grid distances, a radius on a grid distance counted.

    The two sides of the comparison are not computed alike. A pixel centre
    sits at integer coordinates and every face of the square-union model at
    a half-integer offset, so each squared distance is ``a**2 + b**2`` with
    ``a`` and ``b`` multiples of 1/2: an exact multiple of 1/4, held exactly
    in float64, and two different squared distances differ by at least 1/4.
    A radius is a decimal length in micrometres divided by a decimal pixel
    size, and neither decimal is exact in binary: 0.15 um at 0.1 um/px gives
    ``1.4999999999999998`` px, not 1.5, and a plain ``d <= radius`` would drop
    a pixel exactly 1.5 px away that the definition includes.

    The bound on that rounding: each decimal and the quotient carry at most
    half an ulp (``eps / 2``) of relative error, so a radius in pixels at most
    ``1.5 eps``; the ring's bounds add two or three such radii of one sign,
    one rounding per addition, at most ``2.5 eps``; squaring doubles that and
    rounds once more, at most ``5.5 eps``. A squared radius within
    :data:`RADIUS_RELATIVE_TOLERANCE` (``16 eps``, about three times that
    bound) of a squared grid distance is therefore taken to be equal to it.
    The tolerance cannot take in two different grid distances: the band it
    allows around a squared radius ``r**2`` is ``32 eps * r**2`` wide, and
    squared grid distances lie 1/4 apart, so one band holds at most one of
    them for every radius below about five million pixels.
    """

    return distance_sq_px2 <= (radius_px * radius_px) * (1.0 + RADIUS_RELATIVE_TOLERANCE)


def _at_least_radius(distance_sq_px2: np.ndarray, radius_px: float) -> np.ndarray:
    """``d >= radius`` under the rule of :func:`_within_radius`."""

    return distance_sq_px2 >= (radius_px * radius_px) * (1.0 - RADIUS_RELATIVE_TOLERANCE)


@dataclass(frozen=True)
class LocalBackgroundRegions:
    """The pixels of one cilium's grown region and ring, and their edge counts.

    Attributes
    ----------
    image_shape : tuple of int
        ``(height, width)`` of the label image the regions were built on.
    mask_rows, mask_cols : numpy.ndarray
        Image ``(row, col)`` indices of the cilium's own mask, raster order.
    grown_rows, grown_cols : numpy.ndarray
        Indices of the grown region ``G_c``, raster order.
    ring_rows, ring_cols : numpy.ndarray
        Indices of the background ring ``R_c``, raster order.
    grown_geometric_count : int
        Positions of the unbounded pixel grid with ``d_c <= growth``.
    grown_off_image_count : int
        How many of those fall outside the image.
    ring_geometric_count : int
        Positions of the unbounded pixel grid in the ring's distance band.
    ring_off_image_count : int
        How many of those fall outside the image.
    """

    image_shape: tuple[int, int]
    mask_rows: np.ndarray
    mask_cols: np.ndarray
    grown_rows: np.ndarray
    grown_cols: np.ndarray
    ring_rows: np.ndarray
    ring_cols: np.ndarray
    grown_geometric_count: int
    grown_off_image_count: int
    ring_geometric_count: int
    ring_off_image_count: int

    @property
    def grown_region_edge_lost_fraction(self) -> float | None:
        """Share of the geometric grown region outside the image."""

        return _fraction(self.grown_off_image_count, self.grown_geometric_count)

    @property
    def ring_edge_lost_fraction(self) -> float | None:
        """Share of the geometric ring outside the image.

        ``None`` only when the distance band holds no grid position at all,
        which a ring of positive width around a pixel mask never does at the
        widths the profiles use.
        """

        return _fraction(self.ring_off_image_count, self.ring_geometric_count)


@dataclass(frozen=True)
class LocalBackgroundReduction:
    """One channel reduced over a cilium's grown region and ring.

    Attributes
    ----------
    scalars : dict
        Every id in :data:`LOCAL_BACKGROUND_SCALAR_IDS` mapped to its value;
        ``None`` is a value that is undefined, never a stand-in number.
    status : {"ok", "ring_empty"}
        ``"ok"`` when the ring held at least one pixel and ``"ring_empty"``
        when it held none, in which case every value needing the background
        is ``None``.
    """

    scalars: dict[str, float | int | None]
    status: Literal["ok", "ring_empty"]


def _fraction(part: int, whole: int) -> float | None:
    if whole == 0:
        return None
    return part / whole


def _validate_lengths(growth_um: float, ring_gap_um: float, ring_width_um: float) -> None:
    for name, value in (("growth_um", growth_um), ("ring_gap_um", ring_gap_um)):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative, got {float_text(value)}")
    if ring_width_um <= 0.0:
        raise ValueError(f"ring_width_um must be positive, got {float_text(ring_width_um)}")


def _validated_labels(cilium_label_mask, current_label) -> tuple[np.ndarray, int]:
    if not (
        isinstance(cilium_label_mask, np.ndarray)
        and cilium_label_mask.ndim == 2
        and cilium_label_mask.dtype == np.int64
    ):
        raise TypeError("cilium_label_mask must be an int64 numpy.ndarray with shape (H, W)")
    label = bounded_integer(current_label, "current_label", -(2**63), 2**63 - 1)
    if label <= 0:
        raise ValueError(f"current_label must be positive, got {label}")
    negative = np.argwhere(cilium_label_mask < 0)
    if negative.size:
        row, col = (int(v) for v in negative[0])
        raise ValueError(
            f"label mask contains negative label at row {row}, col {col}: "
            f"{int(cilium_label_mask[row, col])}"
        )
    return cilium_label_mask, label


def local_background_regions(
    cilium_label_mask,
    current_label: int,
    pixel_size_um: float,
    *,
    growth_um: float,
    ring_gap_um: float,
    ring_width_um: float,
) -> LocalBackgroundRegions:
    """Build the grown region and background ring of one labelled cilium.

    Region definitions: the module Notes.

    Parameters
    ----------
    cilium_label_mask
        2-D int64 instance-label image (0 background, positive labels).
        Every positive label other than ``current_label`` is another cilium.
    current_label : int
        Label of the cilium.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    growth_um : float
        Growth distance in micrometres, non-negative.
    ring_gap_um : float
        Gap between the grown region and the ring in micrometres,
        non-negative.
    ring_width_um : float
        Ring width in micrometres, positive.

    Returns
    -------
    LocalBackgroundRegions

    Raises
    ------
    TypeError
        For a label image that is not a 2-D int64 array, or a label that is
        a bool or not an integer.
    ValueError
        For a non-positive or absent label, a negative label, an invalid
        pixel size, a non-finite length, a negative growth or gap, or a ring
        width that is not positive.

    Notes
    -----
    Only the neighbourhood that can hold a ring position is evaluated: the
    cilium's bounding box widened by the outer ring radius plus one pixel,
    which may extend past the image so the edge loss can be counted. Another
    cilium's distance is measured against its pixels in that box widened by
    the growth radius plus one pixel; any of its pixels within the growth
    radius of an evaluated position lies inside it, so every comparison
    with the growth radius sees the pixels that decide it.
    """
    labels, label = _validated_labels(cilium_label_mask, current_label)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    growth_um = validate_finite_um(growth_um, "growth_um")
    ring_gap_um = validate_finite_um(ring_gap_um, "ring_gap_um")
    ring_width_um = validate_finite_um(ring_width_um, "ring_width_um")
    _validate_lengths(growth_um, ring_gap_um, ring_width_um)

    current = labels == label
    rows_any = np.flatnonzero(current.any(axis=1))
    if rows_any.size == 0:
        raise ValueError(f"current_label {label} is absent from the label mask")
    cols_any = np.flatnonzero(current.any(axis=0))
    br0, br1 = int(rows_any[0]), int(rows_any[-1]) + 1
    bc0, bc1 = int(cols_any[0]), int(cols_any[-1]) + 1

    growth_px = um_to_px(growth_um, pixel_size_um)
    lower_px = growth_px + um_to_px(ring_gap_um, pixel_size_um)
    upper_px = lower_px + um_to_px(ring_width_um, pixel_size_um)
    height, width = labels.shape

    # Evaluation box in image coordinates, unclipped.
    margin = int(math.ceil(upper_px)) + 1
    er0, er1 = br0 - margin, br1 + margin
    ec0, ec1 = bc0 - margin, bc1 + margin
    grid_r, grid_c = np.mgrid[er0:er1, ec0:ec1]
    point_r = grid_r.ravel()
    point_c = grid_c.ravel()

    # Distance to the cilium, from the faces of its mask cropped to its own
    # bounding box; the crop's edge is background there, as in the image.
    own_mask = current[br0:br1, bc0:bc1]
    own_faces = boundary_faces(own_mask)
    d_own_sq = points_to_faces_distance_sq(point_r - br0, point_c - bc0, own_faces)
    in_image = (point_r >= 0) & (point_r < height) & (point_c >= 0) & (point_c < width)
    in_own_mask = np.zeros(point_r.shape, dtype=bool)
    in_own_mask[in_image] = current[point_r[in_image], point_c[in_image]]
    d_own_sq[in_own_mask] = 0.0

    # Every comparison of a distance with a radius is made on squared
    # distances under the rule of ``_within_radius``.
    geometric_grown = _within_radius(d_own_sq, growth_px)
    geometric_ring = _at_least_radius(d_own_sq, lower_px) & _within_radius(d_own_sq, upper_px)

    # Only in-image positions can belong to the grown region or the ring.
    rr = point_r[in_image]
    cc = point_c[in_image]
    d_c_sq = d_own_sq[in_image]
    own_within_growth = geometric_grown[in_image]
    point_labels = labels[rr, cc]
    in_any_mask = point_labels != 0

    # The other cilia near enough to matter, from a crop wide enough that
    # each comparison with the growth radius sees the pixels that decide it.
    reach = int(math.ceil(growth_px)) + 1
    nr0, nr1 = max(0, er0 - reach), min(height, er1 + reach)
    nc0, nc1 = max(0, ec0 - reach), min(width, ec1 + reach)
    neighbourhood = labels[nr0:nr1, nc0:nc1]
    others = [int(value) for value in np.unique(neighbourhood) if value != 0 and value != label]

    within_other_growth = np.zeros(rr.shape, dtype=bool)
    loses_contest = np.zeros(rr.shape, dtype=bool)
    for other in others:
        other_mask = neighbourhood == other
        d_k_sq = points_to_faces_distance_sq(rr - nr0, cc - nc0, boundary_faces(other_mask))
        d_k_sq[point_labels == other] = 0.0
        d_k_close = _within_radius(d_k_sq, growth_px)
        within_other_growth |= d_k_close
        # Strictly nearer to this cilium than to each other one in reach:
        # ``d_c < d_k`` compared on exact squared distances, which are sums
        # of squares of half-integers.
        loses_contest |= d_k_close & ~(d_c_sq < d_k_sq)

    grown = (point_labels == label) | (~in_any_mask & own_within_growth & ~loses_contest)
    ring = geometric_ring[in_image] & ~own_within_growth & ~within_other_growth
    mask_rr, mask_cc = np.nonzero(current)
    return LocalBackgroundRegions(
        image_shape=(height, width),
        mask_rows=mask_rr,
        mask_cols=mask_cc,
        grown_rows=rr[grown],
        grown_cols=cc[grown],
        ring_rows=rr[ring],
        ring_cols=cc[ring],
        grown_geometric_count=int(np.count_nonzero(geometric_grown)),
        grown_off_image_count=int(np.count_nonzero(geometric_grown & ~in_image)),
        ring_geometric_count=int(np.count_nonzero(geometric_ring)),
        ring_off_image_count=int(np.count_nonzero(geometric_ring & ~in_image)),
    )


def _sum_from_positive_zero(values: np.ndarray, what: str) -> float:
    """Left-to-right sum, as the within-mask reductions sum; ``0.0`` when empty."""

    if values.size == 0:
        return 0.0
    running = np.cumsum(values)
    if not np.all(np.isfinite(running)):
        raise ValueError(f"{what} produced a non-finite value")
    return float(running[-1]) + 0.0


def _median(values: np.ndarray) -> float:
    """Median of a non-empty array; the mean of the two middle values for an even count."""

    n = values.size
    ordered = np.sort(values)
    if n % 2 == 1:
        return float(ordered[n // 2])
    return 0.5 * (float(ordered[n // 2 - 1]) + float(ordered[n // 2]))


def _region_values(image: np.ndarray, regions: LocalBackgroundRegions) -> tuple[np.ndarray, ...]:
    if not isinstance(regions, LocalBackgroundRegions):
        raise TypeError("regions must be a LocalBackgroundRegions")
    if image.shape != regions.image_shape:
        raise ValueError(
            f"image shape {image.shape} does not match the regions' image shape "
            f"{regions.image_shape}"
        )
    grown = image[regions.grown_rows, regions.grown_cols]
    ring = image[regions.ring_rows, regions.ring_cols]
    for name, values, rows, cols in (
        ("grown region", grown, regions.grown_rows, regions.grown_cols),
        ("background ring", ring, regions.ring_rows, regions.ring_cols),
    ):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            index = int(bad[0])
            raise ValueError(
                f"{name} intensity at row {int(rows[index])}, col {int(cols[index])} is "
                f"non-finite: {float_text(float(values[index]))}"
            )
    return grown, ring


def _saturated_fraction(
    values: np.ndarray, channel_clipping: ChannelClipping | None, region: str
) -> float | None:
    """Share of one region's pixel ``values`` at the channel's clip value.

    ``None`` when the channel could not be judged or the region is empty,
    ``0.0`` when the channel did not clip. A value above the stated clip
    value contradicts it and is refused, as the within-mask fraction refuses
    it; ``region`` names the region in that refusal.
    """

    if channel_clipping is None or values.size == 0:
        return None
    if channel_clipping.level_au is None:
        return 0.0
    level = float(channel_clipping.level_au)
    if not (math.isfinite(level) and level > 0.0):
        raise ValueError(
            f"saturation level must be a positive finite number, got {float_text(level)}"
        )
    brightest = float(values.max())
    if brightest > level:
        raise ValueError(
            f"{region} intensity {float_text(brightest)} exceeds the stated saturation "
            f"level {float_text(level)}"
        )
    return float(np.count_nonzero(values == level)) / float(values.size)


def local_background_scalars(
    image,
    regions: LocalBackgroundRegions,
    channel_clipping: ChannelClipping | None,
) -> LocalBackgroundReduction:
    """Reduce one channel over a cilium's grown region and background ring.

    Parameters
    ----------
    image
        The channel, a 2-D float32 or float64 array in detector units of the
        shape the regions were built on.
    regions : LocalBackgroundRegions
        From :func:`local_background_regions`.
    channel_clipping : ChannelClipping or None
        The verdict
        :func:`ciliascope.numerics.intensity.saturation.detect_channel_clipping`
        reached for the whole channel in the field, ``None`` when the channel
        held too few distinct values to judge.

    Returns
    -------
    LocalBackgroundReduction
        The scalars of :data:`LOCAL_BACKGROUND_SCALAR_IDS`:

        * ``background_median_au`` ``B``, ``background_mad_au``,
          ``background_pixel_count`` ``n`` and
          ``background_median_standard_error_au``, as in the module Notes;
        * the two edge-lost fractions and ``grown_region_pixel_count``;
        * ``total_intensity_grown_region_au``, the sum over ``G_c`` left to
          right in raster order from positive zero (``0.0`` when empty), and
          ``total_intensity_grown_region_subtracted_au``, that sum minus
          ``B`` times the grown region's pixel count;
        * the mean, median and maximum over the cilium's own mask, as
          :func:`ciliascope.numerics.intensity.within_mask.compute_intensity_within_mask_scalars`
          computes them, each minus ``B``;
        * ``saturated_pixel_fraction_grown_region`` and
          ``saturated_pixel_fraction_background_ring``, the shares of the
          grown region and of the ring at the channel's clip value: ``None``
          when the channel could not be judged or the region is empty,
          ``0.0`` when the channel did not clip.

        Subtracted values may be negative, where the cilium reads below its
        surroundings, and are kept so. When the ring is empty, ``B`` and
        every value needing it are ``None`` and the status is
        ``"ring_empty"``.

    Raises
    ------
    TypeError
        If ``regions`` is not a :class:`LocalBackgroundRegions`.
    ValueError
        For an image that is not 2-D float32 or float64, an image whose shape
        differs from the regions', a non-finite value in the grown region or
        ring, a value above the stated clip value, or a non-finite result.

    Notes
    -----
    The ring median ``B`` is exact while fewer than half of the ring is
    clipped (clipped pixels sort to the top); from half on it is only a
    lower bound, and every subtracted value with it.
    """
    image = float_image(image)
    grown, ring = _region_values(image, regions)
    total = _sum_from_positive_zero(grown, "grown-region total intensity")
    grown_count = int(grown.size)
    scalars: dict[str, float | int | None] = {name: None for name in LOCAL_BACKGROUND_SCALAR_IDS}
    scalars["background_pixel_count"] = int(ring.size)
    scalars["background_ring_edge_lost_fraction"] = regions.ring_edge_lost_fraction
    scalars["grown_region_pixel_count"] = grown_count
    scalars["grown_region_edge_lost_fraction"] = regions.grown_region_edge_lost_fraction
    scalars["total_intensity_grown_region_au"] = total
    scalars["saturated_pixel_fraction_grown_region"] = _saturated_fraction(
        grown, channel_clipping, "grown-region"
    )
    scalars["saturated_pixel_fraction_background_ring"] = _saturated_fraction(
        ring, channel_clipping, "background-ring"
    )
    if ring.size == 0:
        return LocalBackgroundReduction(scalars=scalars, status="ring_empty")

    n = int(ring.size)
    background = _median(ring)
    mad = _median(np.abs(ring - background))
    standard_error = MEDIAN_STANDARD_ERROR_FACTOR * MAD_TO_SIGMA * mad / math.sqrt(n)

    # The mask reductions over a crop holding the whole mask: raster order in
    # the crop is raster order in the image.
    r0, r1 = int(regions.mask_rows.min()), int(regions.mask_rows.max()) + 1
    c0, c1 = int(regions.mask_cols.min()), int(regions.mask_cols.max()) + 1
    mask_crop = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    mask_crop[regions.mask_rows - r0, regions.mask_cols - c0] = True
    in_mask = compute_intensity_within_mask_scalars(image[r0:r1, c0:c1], mask_crop)

    subtracted = {
        "background_median_au": background,
        "background_mad_au": mad,
        "background_median_standard_error_au": standard_error,
        "total_intensity_grown_region_subtracted_au": total - background * grown_count,
        "mean_intensity_within_mask_subtracted_au": (
            in_mask["mean_intensity_within_mask_au"] - background
        ),
        "median_intensity_within_mask_subtracted_au": (
            in_mask["median_intensity_within_mask_au"] - background
        ),
        "max_intensity_within_mask_subtracted_au": (
            in_mask["max_intensity_within_mask_au"] - background
        ),
    }
    for name, value in subtracted.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} produced a non-finite value")
    scalars.update(subtracted)
    return LocalBackgroundReduction(scalars=scalars, status="ok")


def _bin_count(length_um: float, bin_um: float) -> int:
    """The number of bins: the smallest ``k >= 1`` with ``k * bin_um >= length_um``.

    A centerline a whole number of bins long ends its last bin at the tip,
    with no further bin. Neither a rounded quotient ``length_um / bin_um``
    nor a plain product comparison gets that right in floating point: a
    6 px centerline at 0.05 um/px is ``0.30000000000000004`` um, whose
    quotient by 0.1 um rounds to just over 3, and ``1 * 0.3`` is ``0.3``,
    below that same length. Either would add a bin of zero span holding only
    the tip.

    So ``k * bin_um`` within :data:`RADIUS_RELATIVE_TOLERANCE` of the length
    counts as reaching it. The rounding that tolerance has to cover: the
    chord lengths of a centerline whose steps are whole or half pixels are
    exact in pixels, so its length in micrometres carries one decimal pixel
    size and one product, ``eps`` relative, and ``k * bin_um`` the same
    again, ``2 eps`` in all, well inside ``16 eps``. A centerline with
    diagonal steps has an irrational length, never a whole number of decimal
    bins; the tolerance only folds into its last bin a sliver of length
    below ``16 eps`` relative, which no pixel can occupy apart from the tip
    the last bin takes anyway.
    """

    count = max(1, math.ceil(length_um / bin_um))
    while count > 1 and (count - 1) * bin_um * (1.0 + RADIUS_RELATIVE_TOLERANCE) >= length_um:
        count -= 1
    while count * bin_um * (1.0 + RADIUS_RELATIVE_TOLERANCE) < length_um:
        count += 1
    return count


def bin_grown_region_along_path(
    image,
    regions: LocalBackgroundRegions,
    path_px,
    pixel_size_um: float,
    bin_um: float,
    background_median_au: float | None,
) -> list[dict[str, float | int | None]]:
    """Bin the grown region's intensity along the centerline, base to tip.

    Parameters
    ----------
    image
        2-D float32 or float64 channel in detector units.
    regions : LocalBackgroundRegions
        From :func:`local_background_regions`.
    path_px
        The cilium's oriented centerline, an ``(N, 2)`` array of
        ``(row, col)`` pixel coordinates (pixel centres at integers)
        starting at the base.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    bin_um : float
        Bin length in micrometres, positive.
    background_median_au : float or None
        The ring median ``B``, or ``None`` when there is no background (an
        empty ring).

    Returns
    -------
    list of dict
        One dict per bin with ``bin_start_um``, ``bin_span_um``
        (``min(bin_um, Lc - k * bin_um)``), ``bin_pixel_count``,
        ``binned_total_au`` (left-to-right raster-order sum from positive
        zero), ``binned_total_subtracted_au`` (the total minus
        ``background_median_au`` times the count), ``binned_mean_au`` and
        ``binned_mean_subtracted_au`` (the mean minus the background). An
        empty bin has count 0, total 0 and both means ``None``. With no
        background both subtracted values are ``None``.

    Raises
    ------
    TypeError
        If ``regions`` is not a :class:`LocalBackgroundRegions`.
    ValueError
        For a non-positive or non-finite ``bin_um``, an invalid pixel size or
        path, a non-finite background, and the image faults
        :func:`local_background_scalars` refuses.

    Notes
    -----
    Each grown-region pixel is assigned to its nearest centerline point by
    Euclidean distance from its centre, a tie going to the point nearer the
    base, and takes that point's arclength ``s`` from the base in
    micrometres. With centerline length ``Lc``, bin ``k`` covers
    ``[k * bin_um, (k + 1) * bin_um)``; there are ``K`` bins, the smallest
    ``K >= 1`` with ``K * bin_um >= Lc`` (``ceil(Lc / bin_um)`` in exact
    arithmetic), and a pixel at ``s = Lc`` falls in the last. A bin bound
    within :data:`RADIUS_RELATIVE_TOLERANCE` of ``s`` counts as reached, so
    an arclength on a boundary lands in the bin that starts there. The
    mask's end caps and the growth beyond them pile onto the first and last
    bins.
    """
    image = float_image(image)
    grown, _ring = _region_values(image, regions)
    pixel_size_um = validate_pixel_size_um(pixel_size_um)
    bin_um = validate_finite_um(bin_um, "bin_um")
    if bin_um <= 0.0:
        raise ValueError(f"bin_um must be positive, got {float_text(bin_um)}")
    if background_median_au is not None:
        background_median_au = float(background_median_au)
        if not math.isfinite(background_median_au):
            raise ValueError("background_median_au must be finite or None")
    path = np.asarray(path_px, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] == 0:
        raise ValueError("path_px must be an (N, 2) array with at least one point")
    if not np.all(np.isfinite(path)):
        raise ValueError("path_px must contain only finite coordinates")
    arclength_um = cumulative_chord_length_um(path, pixel_size_um)
    length_um = float(arclength_um[-1])
    bin_count = _bin_count(length_um, bin_um)

    rows = regions.grown_rows.astype(np.float64)
    cols = regions.grown_cols.astype(np.float64)
    # ``argmin`` takes the first of equal minima, the point nearer the base.
    d_sq = (rows[:, None] - path[None, :, 0]) ** 2 + (cols[:, None] - path[None, :, 1]) ** 2
    nearest = np.argmin(d_sq, axis=1) if rows.size else np.zeros(0, dtype=np.intp)
    s = arclength_um[nearest]
    # Bin membership by the interval bounds themselves, ``k * bin_um <= s <
    # (k + 1) * bin_um``, a bound within the rounding tolerance of ``s``
    # counting as reached (as in ``_bin_count``), so an arclength on a
    # boundary lands in the bin that starts there whichever way the decimal
    # pixel size and bin width rounded.
    reach = s * (1.0 + RADIUS_RELATIVE_TOLERANCE)
    k = np.floor(s / bin_um).astype(np.int64)
    k -= (k * bin_um > reach).astype(np.int64)
    k += ((k + 1) * bin_um <= reach).astype(np.int64)
    k = np.clip(k, 0, bin_count - 1)

    result: list[dict[str, float | int | None]] = []
    for index in range(bin_count):
        values = grown[k == index]
        count = int(values.size)
        total = _sum_from_positive_zero(values, "binned total intensity")
        mean = total / count if count else None
        start = index * bin_um
        result.append(
            {
                "bin_start_um": start,
                "bin_span_um": min(bin_um, length_um - start),
                "bin_pixel_count": count,
                "binned_total_au": total,
                "binned_total_subtracted_au": (
                    None
                    if background_median_au is None
                    else total - background_median_au * count
                ),
                "binned_mean_au": mean,
                "binned_mean_subtracted_au": (
                    None
                    if background_median_au is None or mean is None
                    else mean - background_median_au
                ),
            }
        )
    return result


__all__ = [
    "LOCAL_BACKGROUND_SCALAR_IDS",
    "MAD_TO_SIGMA",
    "MEDIAN_STANDARD_ERROR_FACTOR",
    "RADIUS_RELATIVE_TOLERANCE",
    "LocalBackgroundReduction",
    "LocalBackgroundRegions",
    "bin_grown_region_along_path",
    "local_background_regions",
    "local_background_scalars",
]
