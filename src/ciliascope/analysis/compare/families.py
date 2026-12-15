"""Measurement choices available to comparisons of completed runs.

A measurement family is one quantity a comparison can report across groups.
An inferential family is tested between conditions and states its estimand:
how the per-object values become one value per replicate. A descriptive
family is shown and not tested, and states why. Every endpoint of the
analysis endpoint catalog is classified here; a catalog endpoint missing from
the classification, or a classified id the catalog lacks, stops the import.
Marker-specific, profile and bin families are built on request from their
column ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ciliascope.contracts.analysis_endpoints import (
    ANALYSIS_ENDPOINT_CATALOG,
    ANALYSIS_ENDPOINT_VALUE_LABELS,
    get_analysis_endpoint_declaration,
    get_analysis_endpoint_value_label,
    is_marker_background_subtracted_endpoint,
    is_marker_within_mask_endpoint,
)
from ciliascope.contracts.background_subtracted_scalars import (
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    parse_background_subtracted_column,
)
from ciliascope.contracts.signal_scalars import (
    END_ENRICHMENT_RATIO_IDS,
    parse_signal_scalar_column,
)
from ciliascope.contracts.within_mask_scalars import parse_within_mask_scalar_column
from ciliascope.analysis.specification import (
    CENTERLINE_INTENSITY_IDS,
    WITHIN_MASK_LEVEL_IDS,
    WITHIN_MASK_SPREAD_ID,
)

from .binned_profiles import BINNED_READOUT_IDS, SUBTRACTED_BINNED_READOUT_IDS
from .profile_reduction import PROFILE_TABLE_ROLE
from .run_folder import RunFolder

PROFILE_FAMILY_PREFIX = "intensity_profile__"
"""A descriptive family id is this prefix followed by the marker id."""

PROFILE_REASON = (
    "profiles are shown per well and are not tested pointwise; the tested "
    "quantities are the ratios between the ends, the shaft and the neck"
)


@dataclass(frozen=True)
class MeasurementFamily:
    """How a comparison reports one measurement.

    Attributes
    ----------
    endpoint_id : str
        The endpoint or column id.
    label : str
        The quantity's name for axes and tables.
    unit_symbol : str or None
        Its unit; ``None`` for a dimensionless quantity.
    source_table_role : str
        The run table the per-object values are read from.
    inferential : bool
        Whether the family is tested between conditions.
    reason : str or None
        Why a descriptive family is not tested; ``None`` when tested.
    estimand : str or None
        How the per-object values become one value per replicate; ``None``
        for a descriptive family that states none.
    caveat : str or None
        Qualification reported with every result of this family,
        whether or not a test ran.
    """

    endpoint_id: str
    label: str
    unit_symbol: str | None
    source_table_role: str
    inferential: bool
    reason: str | None
    estimand: str | None
    caveat: str | None = None


_NUCLEUS_ESTIMAND = "mean over nuclei clear of the image edge, one value per replicate"
# Every ratio read from the intensity profile is taken on the signal above
# the cilium's local background and is written only where both of its regions
# read above that background, so its estimand names the cilia it covers.
_RATIO_ESTIMAND = (
    "geometric mean over cilia with a determined base whose tip and base windows "
    "both read above the local background, one value per replicate; "
    "differences are reported as fold changes"
)


def _end_ratio_estimand(regions: str) -> str:
    return (
        "geometric mean over cilia with a determined base, at least four end windows "
        f"long, whose {regions} both read above the local background, one value per "
        "replicate; differences are reported as fold changes"
    )


_END_RATIO_ESTIMANDS = {
    "tip_to_shaft_ratio": _end_ratio_estimand("tip window and shaft"),
    "base_to_shaft_ratio": _end_ratio_estimand("base window and shaft"),
    "tip_to_neck_ratio": _end_ratio_estimand("tip and neck windows"),
}
if set(_END_RATIO_ESTIMANDS) != set(END_ENRICHMENT_RATIO_IDS):
    raise RuntimeError("every end ratio needs an estimand")
# A ratio defined only above background, and for the end ratios only on a
# cilium of four end windows or more, is a comparison of the cilia that
# qualify. A condition that shortens cilia or dims the marker changes which
# cilia those are, so the reader is told and given the counts left out.
_END_RATIO_CAVEAT = (
    "Covers only cilia at least four end windows long with signal above background "
    "in both regions; a condition that changes cilium length or brightness changes "
    "which cilia are compared. The cilia left out are counted per replicate."
)
_TIP_TO_BASE_CAVEAT = (
    "Covers only cilia with signal above background in both end windows; a condition "
    "that changes cilium brightness changes which cilia are compared. The cilia left "
    "out are counted per replicate."
)
_DISPARITY_ESTIMAND = (
    "mean end-disparity ratio over cilia whose base was not determined, "
    "one value per replicate"
)
_CV_ESTIMAND = "mean coefficient of variation over cilia, one value per replicate"
# The centre line is traced on the thinned mask, and thinning erodes the ends
# of a mask as it erodes its sides, so the centre line stops about half the
# mask's width inside each end. A reader choosing between the two lengths is
# told which one is the shorter and why.
_CENTERLINE_LENGTH_CAVEAT = (
    "The centerline ends inside the mask, about half the mask's width short of each "
    "end, so this reads shorter than the cilium length."
)
_INFERENTIAL_ESTIMANDS = {
    "tip_to_tip_length_um": (
        "mean length of measured cilia, from one edge of the mask to the other, "
        "one value per replicate"
    ),
    "length_um": "mean centerline length of measured cilia, one value per replicate",
    "percent_ciliated": "ciliated nuclei over all nuclei, pooled per replicate",
    "cilia_per_100_nuclei": "cilia over all nuclei, pooled per replicate, times 100",
    "nucleus_visible_area_um2": _NUCLEUS_ESTIMAND,
    "nucleus_axis_major_length_um": _NUCLEUS_ESTIMAND,
    "nucleus_axis_minor_length_um": _NUCLEUS_ESTIMAND,
    "nucleus_eccentricity": _NUCLEUS_ESTIMAND,
    "nucleus_solidity": _NUCLEUS_ESTIMAND,
    "tip_to_base_ratio": _RATIO_ESTIMAND,
    "intensity_end_disparity_ratio": _DISPARITY_ESTIMAND,
    "intensity_cv": _CV_ESTIMAND,
    **_END_RATIO_ESTIMANDS,
}

# A detector value is proportional to the photons collected times the
# acquisition's gain, exposure and laser power. Every channel's intensities
# over the mask, the segmentation channel's and each declared marker's, and
# the segmentation channel's intensities along the centerline are
# nonetheless tested between conditions, as the median over cilia per
# replicate in detector units, on one assumption the reader is shown beside
# every result: that every field compared was imaged with the same
# acquisition settings. Taking off the local background removes only the
# additive offset, not that multiplicative factor, so the assumption holds
# for a background-subtracted intensity as well. The settings are not read
# from the images; the comparison cannot check the assumption. The median
# stays bounded while fewer than half of a replicate's cilia are clipped,
# where one clipped cilium leaves a mean unbounded.
_DETECTOR_UNIT_ESTIMAND = "median over cilia, one value per replicate, in detector units"
_ACQUISITION_CAVEAT = (
    "Detector units: assumes the groups were imaged with the same acquisition settings."
)
# A ratio of two channels' subtracted totals divides out neither channel's
# gain, since each channel has its own, so it rests on the same assumption.
# Its replicate value is the median over cilia, as for every detector-unit
# intensity; a cilium whose cilium-channel subtracted total is near zero has
# an unbounded ratio that would also dominate a mean.
_RATIO_ESTIMAND_DETECTOR = "median over cilia of the ratio, one value per replicate"
_RATIO_ACQUISITION_CAVEAT = (
    "A ratio of two channels' detector units: assumes the groups were imaged with "
    "the same acquisition settings."
)
# The segmentation channel's intensity levels over the mask, its
# background-subtracted intensities and its intensities along the centerline
# are tested on that assumption.
_DETECTOR_UNIT_IDS = (
    *WITHIN_MASK_LEVEL_IDS,
    *SUBTRACTED_INTENSITY_IDS,
    *CENTERLINE_INTENSITY_IDS,
)
_INFERENTIAL_ESTIMANDS.update({scalar_id: _DETECTOR_UNIT_ESTIMAND for scalar_id in _DETECTOR_UNIT_IDS})
# The spread of the detector values within a cilium grows with its
# brightness through photon noise, so a difference in it between groups is
# confounded with a difference in level; it is shown and not tested.
_SPREAD_REASON = (
    "the spread within a cilium grows with its brightness, so a difference "
    "between conditions is confounded with a difference in level"
)
_NEIGHBOURHOOD_REASON = "depends on nuclei outside the field, so it has no per-replicate summary"
_CAVEATS = {
    "length_um": _CENTERLINE_LENGTH_CAVEAT,
    "cilia_per_100_nuclei": "Can exceed 100: counts all cilia, not only ciliated cells.",
    **{scalar_id: _ACQUISITION_CAVEAT for scalar_id in _DETECTOR_UNIT_IDS},
    "tip_to_base_ratio": _TIP_TO_BASE_CAVEAT,
    **{scalar_id: _END_RATIO_CAVEAT for scalar_id in END_ENRICHMENT_RATIO_IDS},
}
_DESCRIPTIVE_REASONS = {
    "straightness_dimensionless": "no agreed replicate-level test for straightness",
    WITHIN_MASK_SPREAD_ID: _SPREAD_REASON,
    "local_nucleus_count_within_radius": _NEIGHBOURHOOD_REASON,
    "edge_corrected_mean_nearest_neighbour_nucleus_distance_um": _NEIGHBOURHOOD_REASON,
}


def _build_families() -> tuple[MeasurementFamily, ...]:
    classified = set(_INFERENTIAL_ESTIMANDS) | set(_DESCRIPTIVE_REASONS)
    catalog_ids = set(ANALYSIS_ENDPOINT_CATALOG)
    if classified != catalog_ids:
        missing = sorted(catalog_ids - classified)
        unknown = sorted(classified - catalog_ids)
        raise RuntimeError(
            f"comparison family table does not match endpoint catalog; "
            f"missing={missing}, unknown={unknown}"
        )
    result = []
    for endpoint_id, declaration in ANALYSIS_ENDPOINT_CATALOG.items():
        value_label = ANALYSIS_ENDPOINT_VALUE_LABELS[endpoint_id]
        estimand = _INFERENTIAL_ESTIMANDS.get(endpoint_id)
        result.append(
            MeasurementFamily(
                endpoint_id=endpoint_id,
                label=value_label.value_label,
                unit_symbol=value_label.unit_symbol,
                source_table_role=declaration.source_table_role,
                inferential=estimand is not None,
                reason=_DESCRIPTIVE_REASONS.get(endpoint_id),
                estimand=estimand,
                caveat=_CAVEATS.get(endpoint_id),
            )
        )
    return tuple(result)


_MEASUREMENT_FAMILIES = _build_families()
_FAMILY_BY_ID = {item.endpoint_id: item for item in _MEASUREMENT_FAMILIES}


def measurement_families() -> tuple[MeasurementFamily, ...]:
    """List the comparison measurements.

    Returns
    -------
    tuple[MeasurementFamily, ...]
        Measurements in endpoint catalog order.
    """

    return _MEASUREMENT_FAMILIES


def _signal_marker_family(endpoint_id: str) -> MeasurementFamily:
    """The family for one scale-free scalar of a declared signal marker.

    It is tested the way the segmentation channel's own scalar is and
    carries the same caveat; only the label names the marker.
    """

    parsed = parse_signal_scalar_column(endpoint_id)
    if parsed is None:
        raise KeyError(f"unknown comparison measurement {endpoint_id!r}")
    scalar_id, _marker_id = parsed
    label = get_analysis_endpoint_value_label(endpoint_id)
    return MeasurementFamily(
        endpoint_id=endpoint_id,
        label=label.value_label,
        unit_symbol=None,
        source_table_role="per_cilium",
        inferential=True,
        reason=None,
        estimand=_INFERENTIAL_ESTIMANDS[scalar_id],
        caveat=_CAVEATS.get(scalar_id),
    )


def _marker_within_mask_family(endpoint_id: str) -> MeasurementFamily:
    """The family for one within-mask intensity reduction of a declared marker.

    Classed as the segmentation channel's own reduction is: an intensity
    level is tested between conditions in detector units, with the
    assumption that every compared field was imaged with the same
    acquisition settings shown beside each result, and the spread is shown,
    not tested. Only the label names the marker.
    """

    label = get_analysis_endpoint_value_label(endpoint_id)
    parsed = parse_within_mask_scalar_column(endpoint_id)
    if parsed is not None and parsed[0] == WITHIN_MASK_SPREAD_ID:
        return MeasurementFamily(
            endpoint_id=endpoint_id,
            label=label.value_label,
            unit_symbol=label.unit_symbol,
            source_table_role="per_cilium",
            inferential=False,
            reason=_SPREAD_REASON,
            estimand=None,
        )
    return MeasurementFamily(
        endpoint_id=endpoint_id,
        label=label.value_label,
        unit_symbol=label.unit_symbol,
        source_table_role="per_cilium",
        inferential=True,
        reason=None,
        estimand=_DETECTOR_UNIT_ESTIMAND,
        caveat=_ACQUISITION_CAVEAT,
    )


def _marker_background_subtracted_family(endpoint_id: str) -> MeasurementFamily:
    """The family for one background-subtracted intensity or ratio of a declared marker.

    Tested between conditions as the segmentation channel's own subtracted
    intensities are, with the same acquisition assumption shown beside each
    result. Only the label names the marker.
    """

    parsed = parse_background_subtracted_column(endpoint_id)
    if parsed is None:
        raise KeyError(f"unknown comparison measurement {endpoint_id!r}")
    ratio = parsed[0] == RATIO_ID
    label = get_analysis_endpoint_value_label(endpoint_id)
    return MeasurementFamily(
        endpoint_id=endpoint_id,
        label=label.value_label,
        unit_symbol=label.unit_symbol,
        source_table_role="per_cilium",
        inferential=True,
        reason=None,
        estimand=_RATIO_ESTIMAND_DETECTOR if ratio else _DETECTOR_UNIT_ESTIMAND,
        caveat=_RATIO_ACQUISITION_CAVEAT if ratio else _ACQUISITION_CAVEAT,
    )


def profile_family_marker(endpoint_id: str) -> str | None:
    """Extract the marker from a profile family identifier.

    Parameters
    ----------
    endpoint_id : str
        Measurement family identifier.

    Returns
    -------
    str | None
        Nonempty suffix after the profile prefix, or None if absent.
    """

    if not endpoint_id.startswith(PROFILE_FAMILY_PREFIX):
        return None
    marker = endpoint_id[len(PROFILE_FAMILY_PREFIX) :]
    return marker or None


def _marker_display_name(marker_id: str) -> str:
    # Local import: the marker library reads YAML from the knowledge package.
    from ciliascope.knowledge.markers import load_marker_library

    entry = load_marker_library().get(marker_id)
    return marker_id if entry is None else entry.display_name


def _profile_family(marker_id: str) -> MeasurementFamily:
    """The descriptive family drawing one marker's intensity along the cilium."""

    return MeasurementFamily(
        endpoint_id=f"{PROFILE_FAMILY_PREFIX}{marker_id}",
        label=f"Intensity along the cilium ({_marker_display_name(marker_id)})",
        unit_symbol="AU",
        source_table_role=PROFILE_TABLE_ROLE,
        inferential=False,
        reason=PROFILE_REASON,
        estimand=None,
    )


# The bins of each measured channel's grown region from the cilium's base,
# one family per channel and readout. Each is drawn and not tested: a test
# per bin would be one test for every bin along the cilium, on bins that
# share their cilia.
_BINNED_LABELS = {
    "binned_mean_subtracted_au": ("Subtracted mean by distance from base", "Subtracted mean"),
    "binned_total_subtracted_au": ("Subtracted total by distance from base", "Subtracted total"),
    "binned_mean_au": ("Mean by distance from base", "Mean"),
    "binned_total_au": ("Total by distance from base", "Total"),
}
BINNED_REASON = (
    "bins are shown per well and per condition and are not tested bin by bin"
)
BINNED_ESTIMAND = (
    "per well, the median over its cilia that reach each bin; per condition, "
    "the mean over wells"
)
_BINNED_CLIPPING_CAVEAT = (
    "A clipped cilium's bins are lower bounds, and the measurement does not record "
    "which of its bins hold the clipped pixels."
)
_BINNED_RING_CAVEAT = (
    "A cilium whose background ring median is at the clip value counts as clipped: "
    "its background is a lower bound, so its subtracted bins can be off either way."
)
_BINNED_TOTAL_CAVEAT = (
    "A total covers its bin's span, and a cilium's last bin is usually shorter than "
    "the bin width."
)


def binned_family_parts(endpoint_id: str) -> tuple[str, str] | None:
    """Parse a bin profile family identifier.

    Parameters
    ----------
    endpoint_id : str
        Measurement family identifier.

    Returns
    -------
    tuple[str, str] | None
        ``(readout_id, marker_id)`` for a column of the form
        ``<readout_id>__<marker_id>``, or None for an unknown bin
        readout, a missing separator or an empty marker.
    """

    readout, separator, marker = endpoint_id.partition("__")
    if not separator or not marker or readout not in BINNED_READOUT_IDS:
        return None
    return readout, marker


def binned_value_label(readout_id: str) -> str:
    """Look up the axis label for a bin quantity.

    Parameters
    ----------
    readout_id : str
        Bin measurement identifier.

    Returns
    -------
    str
        Axis label, such as ``Subtracted mean``.

    Raises
    ------
    KeyError
        If the readout is unknown.
    """

    return _BINNED_LABELS[readout_id][1]


def _binned_family(readout_id: str, marker_id: str) -> MeasurementFamily:
    """The descriptive family drawing one marker's bin readout from the base."""

    caveat = f"{_ACQUISITION_CAVEAT} {_BINNED_CLIPPING_CAVEAT}"
    if readout_id in SUBTRACTED_BINNED_READOUT_IDS:
        caveat += f" {_BINNED_RING_CAVEAT}"
    if readout_id in ("binned_total_au", "binned_total_subtracted_au"):
        caveat += f" {_BINNED_TOTAL_CAVEAT}"
    return MeasurementFamily(
        endpoint_id=f"{readout_id}__{marker_id}",
        label=f"{_BINNED_LABELS[readout_id][0]} ({_marker_display_name(marker_id)})",
        unit_symbol="AU",
        source_table_role=PROFILE_TABLE_ROLE,
        inferential=False,
        reason=BINNED_REASON,
        estimand=BINNED_ESTIMAND,
        caveat=caveat,
    )


def family(endpoint_id: str) -> MeasurementFamily:
    """Return the comparison family for one endpoint or column id.

    Parameters
    ----------
    endpoint_id : str
        A catalog endpoint, a declared marker's suffixed scalar column, a
        profile family id (:data:`PROFILE_FAMILY_PREFIX` and a marker) or a
        bin family id (``<readout_id>__<marker_id>``).

    Returns
    -------
    MeasurementFamily

    Raises
    ------
    KeyError
        When the id is none of these.
    """

    if endpoint_id in _FAMILY_BY_ID:
        return _FAMILY_BY_ID[endpoint_id]
    if parse_signal_scalar_column(endpoint_id) is not None:
        return _signal_marker_family(endpoint_id)
    if is_marker_within_mask_endpoint(endpoint_id):
        return _marker_within_mask_family(endpoint_id)
    if is_marker_background_subtracted_endpoint(endpoint_id):
        return _marker_background_subtracted_family(endpoint_id)
    marker = profile_family_marker(endpoint_id)
    if marker is not None:
        return _profile_family(marker)
    binned = binned_family_parts(endpoint_id)
    if binned is not None:
        return _binned_family(*binned)
    raise KeyError(f"unknown comparison measurement {endpoint_id!r}")


def available_families(runs: Sequence[RunFolder]) -> tuple[MeasurementFamily, ...]:
    """Return measurements every supplied run produced.

    Parameters
    ----------
    runs : Sequence[RunFolder]
        The runs a comparison draws on.

    Returns
    -------
    tuple of MeasurementFamily
        Empty when ``runs`` is empty. Otherwise, in this order: catalog
        families whose source table every run wrote and whose producing
        property every run requested, in catalog order; then each declared
        marker's scale-free scalars, within-mask reductions and
        background-subtracted intensities and ratio that every run wrote
        (only when every run wrote a ``per_cilium`` table), sorted by
        column id; then a profile family for each marker every run holds
        intensity samples for; then the four bin readouts of each marker
        every run binned.

    Notes
    -----
    A run's manifest names the properties its measurement profile requested,
    so a measurement the profile declined is not offered and does not appear
    as a "Not run" result.
    """

    if not runs:
        return ()
    static = tuple(
        item
        for item in _MEASUREMENT_FAMILIES
        if all(
            item.source_table_role in run.table_roles
            and get_analysis_endpoint_declaration(item.endpoint_id).producer_property_id
            in run.property_ids
            for run in runs
        )
    )
    # A marker's scalars are offered when every run profiled that marker: the
    # manifests name the suffixed columns they wrote, and the intersection is
    # what all the selected runs share.
    shared = frozenset.intersection(*(run.property_ids for run in runs))
    per_cilium_everywhere = all("per_cilium" in run.table_roles for run in runs)
    markers = tuple(
        _signal_marker_family(property_id)
        for property_id in sorted(shared)
        if per_cilium_everywhere and parse_signal_scalar_column(property_id) is not None
    )
    # Likewise a marker's within-mask reductions, when every run reduced it.
    within_mask = tuple(
        _marker_within_mask_family(property_id)
        for property_id in sorted(shared)
        if per_cilium_everywhere and is_marker_within_mask_endpoint(property_id)
    )
    # And its background-subtracted intensities and ratio.
    background = tuple(
        _marker_background_subtracted_family(property_id)
        for property_id in sorted(shared)
        if per_cilium_everywhere and is_marker_background_subtracted_endpoint(property_id)
    )
    # A profile family is offered for each marker every run has intensity
    # samples for. Within a run the markers are pooled over images, because a
    # field with no cilia writes no profile rows at all and must not remove a
    # marker the rest of the run profiled.
    profiled = frozenset.intersection(
        *(
            frozenset().union(*(image.profile_marker_ids for image in run.images))
            for run in runs
        )
    )
    profiles = tuple(_profile_family(marker) for marker in sorted(profiled))
    # Likewise the bins of each channel's grown region, one family per bin
    # readout, for every marker every run binned.
    binned = frozenset.intersection(
        *(
            frozenset().union(*(image.binned_marker_ids for image in run.images))
            for run in runs
        )
    )
    bins = tuple(
        _binned_family(readout, marker)
        for marker in sorted(binned)
        for readout in BINNED_READOUT_IDS
    )
    return static + markers + within_mask + background + profiles + bins


__all__ = [
    "BINNED_ESTIMAND",
    "BINNED_REASON",
    "PROFILE_FAMILY_PREFIX",
    "PROFILE_REASON",
    "MeasurementFamily",
    "available_families",
    "binned_family_parts",
    "binned_value_label",
    "family",
    "measurement_families",
    "profile_family_marker",
]
