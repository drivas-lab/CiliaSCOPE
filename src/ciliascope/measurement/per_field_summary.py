"""Per-field aggregator over per-cilium scalar measurement records.

Consumes the iterable of per-cilium scalar dicts the runtime emits
for one image and reduces them to a single per-field summary row.
The aggregator is family-agnostic: it sees "one row per cilium with
named scalar columns" and emits ``<col>_median``, ``<col>_iqr``, and
``<col>_n_cilia_with_value`` per linear scalar column it encounters,
plus field-level cilium and nucleus summary columns. Threshold-gated
``<col>_fraction_above_<threshold>`` columns appear only when the
caller supplies an explicit ``thresholds`` mapping.

``None`` and non-finite values in the per-cilium records are filtered
out before aggregation; ``n_cilia_with_value`` records the post-filter
count per column so a downstream consumer can distinguish "no cilia in
the field" from "cilia present but the column was undefined for all of
them".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from ciliascope.analysis.statistics.circular import (
    summarize_axial_orientations_deg,
    summarize_directed_orientations_deg,
)
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.measurement_output import BASE_DESIGNATION_SOURCE_COLUMN
from ciliascope.contracts.measurement_profile import (
    BASE_DESIGNATION_SOURCES,
    BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    CiliationEligibilityPolicy,
    cilium_row_is_counted,
)
from ciliascope.measurement.ciliation_rule import cilium_parentage, is_valid_parent_id
from ciliascope.numerics.nucleus.spatial_edge import kaplan_meier_mean_nearest_neighbour_um

# orientation_deg is circular, so an arithmetic median and IQR over it are not
# the quantities their names claim. base_designation_source is categorical
# provenance the orientation columns are reduced against; it reaches the
# aggregator for that purpose and must not acquire a median and an IQR of its
# own when a field carries no value for it.
_LINEAR_AGGREGATION_EXCLUDED_COLUMNS = frozenset(
    {"orientation_deg", BASE_DESIGNATION_SOURCE_COLUMN}
)


def aggregate_per_field(
    records: Iterable[Mapping[str, object]],
    thresholds: Mapping[str, float] | None = None,
    *,
    total_nuclei: int | None = None,
    nucleus_mask_pixel_count: int | None = None,
    image_pixel_count: int | None = None,
    nuclei_density_per_um2: float | None = None,
    mean_nearest_neighbour_nucleus_distance_um: float | None = None,
    ciliation_records: Iterable[Mapping[str, object]] | None = None,
    ciliation_denominator_nucleus_ids: Iterable[int] | None = None,
    total_nuclei_edge_included: int | None = None,
    ciliation_denominator_nucleus_ids_edge_included: Iterable[int] | None = None,
    total_nuclei_edge_excluded: int | None = None,
    ciliation_denominator_nucleus_ids_edge_excluded: Iterable[int] | None = None,
    nucleus_records: Iterable[Mapping[str, object]] | None = None,
    nuclei_rejected_below_area_floor: int | None = None,
    cilium_length_bounds: CiliumLengthBoundsReport | None = None,
    cilium_length_bounds_objects_edited_by_hand: bool | None = None,
    ciliation_eligibility: CiliationEligibilityPolicy,
    cilia_excluded: int = 0,
    nuclei_left_out_at_excluded_edges: int | None = None,
) -> dict[str, object]:
    """Aggregate per-cilium records into the per-field summary row.

    Parameters
    ----------
    records : Iterable[Mapping[str, object]]
        One dict of scalar columns per cilium the statistics count. A cilium
        the measurement profile leaves out (it touches an excluded image
        edge, and its row names the edge in ``excluded_by``) is not among
        them.
    thresholds : Mapping[str, float] or None
        Column name to threshold; for each pair the result includes a
        ``<col>_fraction_above_<threshold>`` column, the fraction of finite
        entries strictly greater than the threshold.
    total_nuclei : int or None
        The nuclei the profile counts, the ciliation denominator.
    nucleus_mask_pixel_count : int or None
        Pixels of the nucleus mask counted for confluence; at most
        ``image_pixel_count``.
    image_pixel_count : int or None
        Positive pixel count of the image.
    nuclei_density_per_um2 : float or None
        Counted nuclei per square micrometre.
    mean_nearest_neighbour_nucleus_distance_um : float or None
        Mean nearest-neighbour distance between counted nuclei, as measured.
    ciliation_records : Iterable[Mapping[str, object]] or None
        Per-cilium parentage rows for every cilium the field counts,
        edge-cut and outlier-flagged ones included.
    ciliation_denominator_nucleus_ids : Iterable[int] or None
        Ids of the nuclei the profile counts; as many as ``total_nuclei``.
    total_nuclei_edge_included, total_nuclei_edge_excluded : int or None
        Nucleus counts with and without every edge-touching nucleus.
    ciliation_denominator_nucleus_ids_edge_included, ciliation_denominator_nucleus_ids_edge_excluded : Iterable[int] or None
        The ids behind those two counts, one per counted nucleus.
    nucleus_records : Iterable[Mapping[str, object]] or None
        Per-nucleus visible-geometry rows for instance-labelled nuclei; the
        visible-area and edge-corrected neighbour summaries are derived from
        them and stay ``None`` when only a semantic-binary nucleus mask is
        available.
    nuclei_rejected_below_area_floor : int or None
        Nucleus instances the profile's minimum nucleus diameter excluded
        from the field.
    cilium_length_bounds : CiliumLengthBoundsReport or None
        The package's record of the detection bounds the field was predicted
        under. Its two counts are reported so a field summarised with no
        cilia can be read as "none detected" rather than "all of them
        rejected". Both columns stay ``None`` when the package carries no
        such record, which is a package built with no bound applied rather
        than a bound that removed nothing.
    cilium_length_bounds_objects_edited_by_hand : bool or None
        The package's mark of whether its cilia were edited by hand after
        that prediction, reported as
        ``cilia_edited_by_hand_after_length_bound``. The two counts are kept
        either way, because they stay true of the prediction; the column
        says whether they still describe every cilium. Given exactly when
        ``cilium_length_bounds`` is.
    ciliation_eligibility : CiliationEligibilityPolicy
        Which parentage sources ciliate a nucleus.
    cilia_excluded : int
        Cilia the profile leaves out: counted here, in no median, spread or
        orientation summary.
    nuclei_left_out_at_excluded_edges : int or None
        Nucleus instances meeting the minimum diameter that touch an
        excluded image edge.

    Returns
    -------
    dict[str, object]
        The per-field summary row.

    Raises
    ------
    TypeError
        If ``ciliation_eligibility`` is not a policy or a count has the
        wrong type.
    ValueError
        If a count is negative, an id set's size differs from its count, the
        nucleus mask has more pixels than the image, or the length-bound
        record and its edited-by-hand mark are not given together.

    Notes
    -----
    ``total_cilia`` counts the included and excluded cilia;
    ``cilia_included`` and ``cilia_excluded`` split it.

    ``percent_ciliated`` counts the nuclei linked by the cilium rows that
    satisfy ``ciliation_eligibility``. A policy that includes
    ``"proximity_predicted"`` still requires an explicit
    ``parent_link_predicted_confidence`` of ``"auto_confirmed"`` or
    ``"flagged"``; ``flagged_cilium_fraction`` reports the share resting on
    low-confidence calls. A cilium whose parentage the policy cannot resolve
    (an unaccepted source, a proximity prediction without an explicit
    confidence, a prediction that named no nucleus and made no orphan claim, an
    invalid parent id) ciliates no nucleus: it leaves the numerator and is
    counted in ``unresolved_parent_cilium_fraction``, so the rate is always
    computed from the parentage that is resolved.

    The numerator is the count of unique parent-nucleus ids claimed by
    any policy-eligible non-orphan cilium, written as ``ciliated_nuclei``; the
    denominator is ``total_nuclei`` (the nuclei the profile counts). One nucleus
    bearing two cilia counts once: the value answers "what fraction of
    nuclei carry at least one eligible cilium," not "ratio of cilia to
    nuclei."

    A cilium whose parent was withdrawn by the solitary-cilium rule
    (``model_cascade_demoted`` or ``proximity_predicted_demoted``) is
    *accounted* but enters neither the numerator nor
    ``orphan_cilium_fraction``; its share is ``withdrawn_parent_cilium_fraction``.
    Counting it as unaccounted would blank ``percent_ciliated`` on almost every
    field of a confluent culture, and counting it as an orphan would state that
    a model found no parent in frame when the model named one and a cardinality
    rule overruled it.

    ``cilia_per_100_nuclei`` answers the ratio question over the same
    denominator. Its numerator is ``cilia_included``, so a nucleus bearing two
    cilia contributes twice and the value exceeds 100 on a field with more cilia
    than nuclei, which is why it is not named as a percentage of nuclei even
    though prior cilium-counting tools report this quantity under that name. It
    consults neither ``ciliation_eligibility`` nor the parentage, so it is
    populated whenever ``total_nuclei`` is positive.

    Image edges the profile excludes act on each count through its own object.
    A nucleus touching one leaves the denominators; a cilium touching one
    leaves ``cilia_included`` and with it the numerator of
    ``cilia_per_100_nuclei``. ``percent_ciliated`` counts nuclei, so a nucleus
    that is counted is ciliated by any eligible cilium linked to it, including
    one the frame cuts: the cut cilium's length is wrong, its existence is not.
    The parentage fractions (``orphan_cilium_fraction``,
    ``unresolved_parent_cilium_fraction``, ``withdrawn_parent_cilium_fraction``,
    ``flagged_cilium_fraction``) are taken over every cilium the field counts,
    edge-cut and outlier-flagged ones included, written as
    ``cilia_counted_for_parentage``; ``multi_cilium_assignment_rate`` is the
    share of the nuclei those cilia link that carry two or more of them. That
    is the set each per-nucleus row's ``parent_links_complete`` is reduced
    from, so ``unresolved_parent_cilium_fraction`` is zero or blank exactly
    when the field's nuclei read ``parent_links_complete`` true. It is blank
    when the field counts no cilium (every nucleus is then complete) or when
    no per-cilium parentage was supplied.

    A cilium under the profile's minimum cilium length
    (``field_aggregator.minimum_cilium_length_um``), or of unmeasured length
    while a minimum is stated, is left out more completely than an edge
    cilium: it is not counted as a cilium at all. It is in ``cilia_excluded``
    rather than ``cilia_included``, and it ciliates no nucleus, so a nucleus
    whose only cilia fall under the minimum leaves the ``percent_ciliated``
    numerator and both edge-policy ciliated counts.

    ``MeasurementProfile.field_aggregator.excluded_edges`` decides which
    nuclei count. With none excluded, the default, edge-touching nuclei count,
    so a nucleus partially imaged at the frame edge enters the denominator
    even though its cilium may sit outside the field and the ratio biases
    downward. A nucleus touching an excluded edge leaves the count unless
    ``minimum_visible_arc_fraction`` rescues it: the circular arc still visible
    inside the frame covers at least that fraction of a full turn (the
    boundary fit recorded per nucleus in ``per_nucleus.csv``). The edges
    govern instance counts (``total_nuclei``, ``percent_ciliated``, density,
    mean nearest-neighbour distance) and not
    ``confluence_nuclei_area_fraction``, an area metric whose pixel count comes
    from the visible nucleus mask regardless of completeness. Which of that
    mask's pixels count is ``field_aggregator.confluence_area``: all of them,
    or only those of objects meeting the minimum nucleus diameter.
    """

    record_list = list(records)
    if not isinstance(ciliation_eligibility, CiliationEligibilityPolicy):
        raise TypeError(
            "ciliation_eligibility must be a CiliationEligibilityPolicy, got "
            f"{type(ciliation_eligibility).__name__}"
        )
    if isinstance(cilia_excluded, bool) or not isinstance(cilia_excluded, int):
        raise TypeError("cilia_excluded must be an int")
    if cilia_excluded < 0:
        raise ValueError("cilia_excluded must be >= 0")
    included_cilia = len(record_list)
    summary: dict[str, object] = {
        "total_cilia": included_cilia + cilia_excluded,
        "cilia_included": included_cilia,
        "cilia_excluded": cilia_excluded,
    }
    _add_core_field_columns(
        summary,
        total_nuclei=total_nuclei,
        nucleus_mask_pixel_count=nucleus_mask_pixel_count,
        image_pixel_count=image_pixel_count,
        nuclei_density_per_um2=nuclei_density_per_um2,
        mean_nearest_neighbour_nucleus_distance_um=(
            mean_nearest_neighbour_nucleus_distance_um
        ),
        ciliation_records=ciliation_records,
        ciliation_denominator_nucleus_ids=ciliation_denominator_nucleus_ids,
        total_nuclei_edge_included=total_nuclei_edge_included,
        ciliation_denominator_nucleus_ids_edge_included=(
            ciliation_denominator_nucleus_ids_edge_included
        ),
        total_nuclei_edge_excluded=total_nuclei_edge_excluded,
        ciliation_denominator_nucleus_ids_edge_excluded=(
            ciliation_denominator_nucleus_ids_edge_excluded
        ),
        nucleus_records=nucleus_records,
        nuclei_rejected_below_area_floor=nuclei_rejected_below_area_floor,
        ciliation_eligibility=ciliation_eligibility,
    )
    # Nucleus instances that met the minimum diameter, split by whether they
    # touch an excluded image edge. The included ones are total_nuclei; the
    # excluded ones leave the profile's nucleus counts, and stay in the two
    # cohort edge-policy denominators, which do not follow the profile.
    summary["nuclei_included"] = summary["total_nuclei"]
    summary["nuclei_excluded"] = _nonnegative_int_or_none(
        nuclei_left_out_at_excluded_edges, "nuclei_left_out_at_excluded_edges"
    )
    summary["cilia_rejected_below_length_floor"] = (
        None
        if cilium_length_bounds is None
        else int(cilium_length_bounds.dropped_below_floor_count)
    )
    summary["cilia_rejected_above_length_ceiling"] = (
        None
        if cilium_length_bounds is None
        else int(cilium_length_bounds.dropped_above_ceiling_count)
    )
    if (cilium_length_bounds is None) != (cilium_length_bounds_objects_edited_by_hand is None):
        raise ValueError(
            "a length-bound record and its edited-by-hand mark are given together "
            "or not at all"
        )
    edited_by_hand = cilium_length_bounds_objects_edited_by_hand
    summary["cilia_edited_by_hand_after_length_bound"] = (
        None if edited_by_hand is None else bool(edited_by_hand)
    )
    _add_field_orientation_columns(summary, record_list)
    if included_cilia == 0:
        return summary

    columns: dict[str, list[float]] = {}
    seen_numeric_keys: set[str] = set()
    for record in record_list:
        for key, value in record.items():
            if key in _LINEAR_AGGREGATION_EXCLUDED_COLUMNS:
                continue
            if isinstance(value, bool):
                continue
            if value is None:
                # An all-None column still appears in the output as a
                # zero-count row so a downstream consumer can tell
                # "every cilium had this column undefined" apart from
                # "no cilium emitted this column at all".
                seen_numeric_keys.add(key)
                continue
            if not isinstance(value, (int, float)):
                continue
            seen_numeric_keys.add(key)
            columns.setdefault(key, []).append(float(value))

    for key in seen_numeric_keys:
        columns.setdefault(key, [])

    for column, values in columns.items():
        finite = [v for v in values if np.isfinite(v)]
        n_with_value = len(finite)
        summary[f"{column}_n_cilia_with_value"] = n_with_value
        if n_with_value == 0:
            summary[f"{column}_median"] = None
            summary[f"{column}_iqr"] = None
            continue
        arr = np.asarray(finite, dtype=np.float64)
        summary[f"{column}_median"] = float(np.median(arr))
        # cite-id: hyndman-fan-1996-type8-quantile
        # Hyndman-Fan 1996 Type 8 sample quantile (NumPy
        # ``method="median_unbiased"``). Type 8 is approximately
        # median-unbiased regardless of the underlying distribution,
        # which matters because per-field cilium-length and curvature
        # samples are non-normal. On small per-field samples (n < 10)
        # the spread vs. the NumPy default Type 7 is non-trivial.
        q25, q75 = np.percentile(arr, [25.0, 75.0], method="median_unbiased")
        summary[f"{column}_iqr"] = float(q75 - q25)

    if thresholds:
        for column, threshold in thresholds.items():
            values = columns.get(column, [])
            finite = [v for v in values if np.isfinite(v)]
            n_with_value = len(finite)
            key = f"{column}_fraction_above_{threshold}"
            if n_with_value == 0:
                summary[key] = None
            else:
                summary[key] = float(
                    sum(1 for v in finite if v > threshold) / n_with_value
                )
    return summary


def _add_core_field_columns(
    summary: dict[str, object],
    *,
    total_nuclei: int | None,
    nucleus_mask_pixel_count: int | None,
    image_pixel_count: int | None,
    nuclei_density_per_um2: float | None,
    mean_nearest_neighbour_nucleus_distance_um: float | None,
    ciliation_records: Iterable[Mapping[str, object]] | None,
    ciliation_denominator_nucleus_ids: Iterable[int] | None,
    total_nuclei_edge_included: int | None,
    ciliation_denominator_nucleus_ids_edge_included: Iterable[int] | None,
    total_nuclei_edge_excluded: int | None,
    ciliation_denominator_nucleus_ids_edge_excluded: Iterable[int] | None,
    nucleus_records: Iterable[Mapping[str, object]] | None,
    nuclei_rejected_below_area_floor: int | None,
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> None:
    summary["nuclei_rejected_below_area_floor"] = _nonnegative_int_or_none(
        nuclei_rejected_below_area_floor,
        "nuclei_rejected_below_area_floor",
    )
    total_nuclei = _nonnegative_int_or_none(total_nuclei, "total_nuclei")
    eligible_nucleus_ids = _positive_int_set_or_none(
        ciliation_denominator_nucleus_ids,
        "ciliation_denominator_nucleus_ids",
    )
    if (
        total_nuclei is not None
        and eligible_nucleus_ids is not None
        and len(eligible_nucleus_ids) != total_nuclei
    ):
        raise ValueError(
            "ciliation_denominator_nucleus_ids count must match total_nuclei"
        )
    edge_included = _validated_policy_denominator(
        total_nuclei_edge_included,
        ciliation_denominator_nucleus_ids_edge_included,
        "edge_included",
    )
    edge_excluded = _validated_policy_denominator(
        total_nuclei_edge_excluded,
        ciliation_denominator_nucleus_ids_edge_excluded,
        "edge_excluded",
    )
    nucleus_mask_pixel_count = _nonnegative_int_or_none(
        nucleus_mask_pixel_count,
        "nucleus_mask_pixel_count",
    )
    image_pixel_count = _positive_int_or_none(image_pixel_count, "image_pixel_count")
    if (
        nucleus_mask_pixel_count is not None
        and image_pixel_count is not None
        and nucleus_mask_pixel_count > image_pixel_count
    ):
        raise ValueError(
            "nucleus_mask_pixel_count must not exceed image_pixel_count"
        )

    summary["total_nuclei"] = total_nuclei
    summary["percent_ciliated"] = None
    # The integer numerator of percent_ciliated: the counted nuclei (the
    # profile's own, total_nuclei) that an eligible cilium links.
    summary["ciliated_nuclei"] = None
    # The parentage-free ratio: its numerator counts cilia rather than the
    # nuclei carrying them, so it is the only ciliation-shaped number available
    # on a field whose parentage cannot be accounted for.
    summary["cilia_per_100_nuclei"] = None
    # Explicit ciliation numerator/denominator with and without every
    # edge-touching nucleus, so a
    # downstream proportion analysis can pool counts under either policy without
    # re-measuring. Denominators are populated whenever their label set is
    # supplied; numerators count the nuclei the field's resolved parentage
    # links, and are None only when there is no label set to intersect against,
    # never zero-filled.
    summary["total_nuclei_edge_included"] = edge_included[0]
    summary["ciliated_nucleus_count_edge_included"] = None
    summary["total_nuclei_edge_excluded"] = edge_excluded[0]
    summary["ciliated_nucleus_count_edge_excluded"] = None
    summary["confluence_nuclei_area_fraction"] = None
    summary["nuclei_density_per_um2"] = _nonnegative_float_or_none(
        nuclei_density_per_um2,
        "nuclei_density_per_um2",
    )
    summary["mean_nearest_neighbour_nucleus_distance_um"] = _nonnegative_float_or_none(
        mean_nearest_neighbour_nucleus_distance_um,
        "mean_nearest_neighbour_nucleus_distance_um",
    )
    ciliation_record_list = list(ciliation_records or ())
    # Materialized once: two consumers read it, and a generator would arrive
    # empty at the second.
    nucleus_record_list = None if nucleus_records is None else list(nucleus_records)
    _add_visible_nucleus_area_columns(
        summary,
        nucleus_record_list,
    )
    _add_edge_corrected_neighbour_columns(
        summary,
        nucleus_record_list,
    )
    _add_assignment_qc_columns(
        summary,
        ciliation_records=None if ciliation_records is None else ciliation_record_list,
        ciliation_eligibility=ciliation_eligibility,
    )

    if total_nuclei is not None and total_nuclei > 0:
        # No eligibility gate: every included cilium counts, orphan or
        # linked, resolved or not. That is what separates this column from
        # percent_ciliated, which counts only linked nuclei.
        summary["cilia_per_100_nuclei"] = float(
            100.0 * summary["cilia_included"] / total_nuclei
        )
        if summary["total_cilia"] == 0:
            summary["percent_ciliated"] = 0.0
        else:
            linked_nuclei, _unresolved = _ciliation_status(
                ciliation_record_list,
                ciliation_eligibility,
            )
            if eligible_nucleus_ids is not None:
                linked_nuclei = linked_nuclei & eligible_nucleus_ids
            # The numerator counts nuclei drawn from the denominator, so it
            # cannot exceed it. When the caller supplied the nucleus count
            # without the label set there is nothing to intersect against,
            # and parent ids naming nuclei the field never counted would
            # otherwise divide through to a rate above 100%, an arithmetic
            # contradiction rather than a measurement, so it stays None.
            if len(linked_nuclei) <= total_nuclei:
                summary["percent_ciliated"] = float(
                    100.0 * len(linked_nuclei) / total_nuclei
                )

    if eligible_nucleus_ids is not None:
        counted_linked = (
            set()
            if summary["total_cilia"] == 0
            else _ciliation_status(ciliation_record_list, ciliation_eligibility)[0]
        )
        summary["ciliated_nuclei"] = len(counted_linked & eligible_nucleus_ids)

    _add_both_policy_ciliation_counts(
        summary,
        ciliation_records=ciliation_record_list,
        edge_included_ids=edge_included[1],
        edge_excluded_ids=edge_excluded[1],
        ciliation_eligibility=ciliation_eligibility,
    )

    if nucleus_mask_pixel_count is not None and image_pixel_count is not None:
        summary["confluence_nuclei_area_fraction"] = float(
            nucleus_mask_pixel_count / image_pixel_count
        )


def _validated_policy_denominator(
    total: int | None,
    ids: Iterable[int] | None,
    policy: str,
) -> tuple[int | None, set[int] | None]:
    total_value = _nonnegative_int_or_none(total, f"total_nuclei_{policy}")
    id_set = _positive_int_set_or_none(
        ids,
        f"ciliation_denominator_nucleus_ids_{policy}",
    )
    if total_value is not None and id_set is not None and len(id_set) != total_value:
        raise ValueError(
            f"ciliation_denominator_nucleus_ids_{policy} count must match "
            f"total_nuclei_{policy}"
        )
    return total_value, id_set


def _add_both_policy_ciliation_counts(
    summary: dict[str, object],
    *,
    ciliation_records: Iterable[Mapping[str, object]],
    edge_included_ids: set[int] | None,
    edge_excluded_ids: set[int] | None,
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> None:
    """Emit the ciliated-nucleus numerator with and without edge-touching nuclei.

    The numerator is the unique linked-nucleus set from
    ``_ciliation_status`` (the same set ``percent_ciliated`` uses),
    intersected against each policy's denominator, so a field never
    credits a nucleus that is not in that policy's counted denominator.
    A field with no cilia has a defined numerator of zero; a cilium whose
    parentage is unresolved links no nucleus and is counted in
    ``unresolved_parent_cilium_fraction`` instead. Denominators absent from
    the context leave their numerator ``None`` because there is nothing to
    intersect against.
    """

    total_cilia = int(summary["total_cilia"])
    if total_cilia == 0:
        numerator_linked: set[int] = set()
    else:
        numerator_linked, _unresolved = _ciliation_status(
            ciliation_records,
            ciliation_eligibility,
        )

    if edge_included_ids is not None:
        summary["ciliated_nucleus_count_edge_included"] = len(
            numerator_linked & edge_included_ids
        )
    if edge_excluded_ids is not None:
        summary["ciliated_nucleus_count_edge_excluded"] = len(
            numerator_linked & edge_excluded_ids
        )


def _add_edge_corrected_neighbour_columns(
    summary: dict[str, object],
    nucleus_records: Iterable[Mapping[str, object]] | None,
) -> None:
    """Emit the field's nearest-neighbour distance corrected for the frame.

    ``mean_nearest_neighbour_nucleus_distance_um`` averages the distances as
    measured, which reads high: a nucleus whose true nearest neighbour lies
    outside the imaged field is recorded against the nearest one that happens to
    be visible.  The correction treats a nucleus whose neighbour is further away
    than the frame as an observation known only to exceed its distance to the
    frame, and estimates the mean from the resulting survival curve.

    Filtering those nuclei out instead would select on the very distance being
    averaged and would understate the mean, so the columns below are a field
    estimate rather than a per-nucleus one.  The restriction distance and the
    two counts travel with the estimate so a reader can see how much of the
    field was complete and how far the curve was integrated.
    """

    summary["edge_corrected_mean_nearest_neighbour_nucleus_distance_um"] = None
    summary["edge_corrected_neighbour_distance_restricted_to_um"] = None
    summary["edge_corrected_neighbour_distance_complete_count"] = None
    summary["edge_corrected_neighbour_distance_censored_count"] = None
    if nucleus_records is None:
        return

    neighbour_um: list[float] = []
    boundary_um: list[float] = []
    for record in nucleus_records:
        neighbour = _nonnegative_float_or_none(
            record.get("nucleus_nearest_neighbour_distance_um"),
            "nucleus_nearest_neighbour_distance_um",
        )
        boundary = _nonnegative_float_or_none(
            record.get("nucleus_centroid_boundary_distance_um"),
            "nucleus_centroid_boundary_distance_um",
        )
        # A field with one nucleus has no neighbour distance at all, and a row
        # carrying no centroid-to-frame distance cannot be censored against
        # anything.  Neither contributes an observation.
        if neighbour is None or boundary is None:
            continue
        neighbour_um.append(neighbour)
        boundary_um.append(boundary)

    if not neighbour_um:
        return

    estimate = kaplan_meier_mean_nearest_neighbour_um(
        np.asarray(neighbour_um, dtype=np.float64),
        np.asarray(boundary_um, dtype=np.float64),
    )
    if estimate is None:
        # Every nucleus is nearer the frame than its nearest visible neighbour,
        # so the curve has no step and the mean is not identified. The counts
        # still report what was seen.
        summary["edge_corrected_neighbour_distance_complete_count"] = 0
        summary["edge_corrected_neighbour_distance_censored_count"] = len(neighbour_um)
        return

    summary["edge_corrected_mean_nearest_neighbour_nucleus_distance_um"] = float(
        estimate["mean_um"]
    )
    summary["edge_corrected_neighbour_distance_restricted_to_um"] = float(
        estimate["restricted_to_um"]
    )
    summary["edge_corrected_neighbour_distance_complete_count"] = int(
        estimate["uncensored_count"]
    )
    summary["edge_corrected_neighbour_distance_censored_count"] = int(
        estimate["censored_count"]
    )


def _add_visible_nucleus_area_columns(
    summary: dict[str, object],
    nucleus_records: Iterable[Mapping[str, object]] | None,
) -> None:
    summary["mean_visible_nucleus_area_um2"] = None
    summary["median_visible_nucleus_area_um2"] = None
    summary["mean_non_edge_visible_nucleus_area_um2"] = None
    summary["median_non_edge_visible_nucleus_area_um2"] = None
    summary["total_visible_nucleus_area_um2"] = None
    summary["edge_touching_nucleus_count"] = None
    summary["non_edge_touching_nucleus_count"] = None
    summary["field_edge_nucleus_fraction"] = None
    if nucleus_records is None:
        return

    record_count = 0
    visible_areas: list[float] = []
    non_edge_visible_areas: list[float] = []
    edge_touching_count = 0
    non_edge_touching_count = 0
    for record in nucleus_records:
        record_count += 1
        area_um2 = _nonnegative_float_or_none(
            record.get("nucleus_visible_area_um2"),
            "nucleus_visible_area_um2",
        )
        touches_edge = _bool_or_none(
            record.get("nucleus_touches_image_edge"),
            "nucleus_touches_image_edge",
        )
        if touches_edge is True:
            edge_touching_count += 1
        elif touches_edge is False:
            non_edge_touching_count += 1

        if area_um2 is None:
            continue
        visible_areas.append(area_um2)
        if touches_edge is False:
            non_edge_visible_areas.append(area_um2)

    summary["edge_touching_nucleus_count"] = edge_touching_count
    summary["non_edge_touching_nucleus_count"] = non_edge_touching_count
    classified_count = edge_touching_count + non_edge_touching_count
    if record_count > 0 and classified_count == record_count:
        summary["field_edge_nucleus_fraction"] = float(
            edge_touching_count / record_count
        )
    if visible_areas:
        arr = np.asarray(visible_areas, dtype=np.float64)
        summary["mean_visible_nucleus_area_um2"] = float(np.mean(arr))
        summary["median_visible_nucleus_area_um2"] = float(np.median(arr))
        summary["total_visible_nucleus_area_um2"] = float(np.sum(arr))
    if non_edge_visible_areas:
        arr = np.asarray(non_edge_visible_areas, dtype=np.float64)
        summary["mean_non_edge_visible_nucleus_area_um2"] = float(np.mean(arr))
        summary["median_non_edge_visible_nucleus_area_um2"] = float(np.median(arr))


def _ciliation_status(
    records: Iterable[Mapping[str, object]],
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> tuple[set[int], int]:
    """The nuclei the field's resolved parentage links, and how many cilia it could not place."""

    (
        linked_counts,
        _orphan_count,
        _demoted_count,
        _flagged_count,
        unresolved_count,
    ) = _assignment_summary(records, ciliation_eligibility)
    return set(linked_counts), unresolved_count


def _add_assignment_qc_columns(
    summary: dict[str, object],
    *,
    ciliation_records: Iterable[Mapping[str, object]] | None,
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> None:
    """Emit the parentage fractions over every cilium the field counts.

    The denominator, ``cilia_counted_for_parentage``, is the cilia
    ``nucleus_ciliation`` reduces each nucleus's ``ciliation_state`` from: a
    cilium on an excluded image edge or flagged as an outlier is in it, since
    its measurements are wrong or suspect and its existence is not, and an
    object under the minimum cilium length is not. A field therefore reads a
    nonzero ``unresolved_parent_cilium_fraction`` exactly when its nuclei
    read ``parent_links_complete`` false. Every column stays ``None`` when no
    per-cilium parentage was supplied, and the fractions stay ``None`` when
    the field counts no cilium.
    """

    summary["cilia_counted_for_parentage"] = None
    summary["orphan_cilium_fraction"] = None
    summary["withdrawn_parent_cilium_fraction"] = None
    summary["unresolved_parent_cilium_fraction"] = None
    summary["multi_cilium_assignment_rate"] = None
    summary["flagged_cilium_fraction"] = None
    if ciliation_records is None:
        return
    counted_records = [
        record for record in ciliation_records if cilium_row_is_counted(record)
    ]
    counted_cilia = len(counted_records)
    summary["cilia_counted_for_parentage"] = counted_cilia
    if counted_cilia == 0:
        return
    (
        linked_counts,
        orphan_count,
        demoted_count,
        flagged_count,
        unresolved_count,
    ) = _assignment_summary(counted_records, ciliation_eligibility)
    summary["orphan_cilium_fraction"] = float(orphan_count / counted_cilia)
    summary["withdrawn_parent_cilium_fraction"] = float(demoted_count / counted_cilia)
    summary["unresolved_parent_cilium_fraction"] = float(unresolved_count / counted_cilia)
    summary["flagged_cilium_fraction"] = float(flagged_count / counted_cilia)
    if linked_counts:
        multi_ciliated = sum(1 for count in linked_counts.values() if count >= 2)
        summary["multi_cilium_assignment_rate"] = float(
            multi_ciliated / len(linked_counts)
        )


def _assignment_summary(
    records: Iterable[Mapping[str, object]],
    ciliation_eligibility: CiliationEligibilityPolicy,
) -> tuple[dict[int, int], int, int, int, int]:
    """Place every cilium: linked to a nucleus, orphan, withdrawn, or unresolved.

    Returns the linked-nucleus multiplicities, the orphan count, the withdrawn
    count, the flagged count, and the unresolved count. A cilium is unresolved
    when the policy cannot say which nucleus, if any, it belongs to; it enters
    no other tally and the field's rate is computed without it. Each cilium is
    placed by ``cilium_parentage``, the rule each per-nucleus row's
    ``ciliation_state`` is also reduced from. A cilium the field does not
    count (under the profile's minimum cilium length) is skipped, as that
    reduction skips it.
    """

    linked: dict[int, int] = {}
    orphan_count = 0
    demoted_count = 0
    flagged_count = 0
    unresolved_count = 0
    for record in records:
        if not cilium_row_is_counted(record):
            continue
        parentage = cilium_parentage(record, ciliation_eligibility)
        if parentage.flagged:
            flagged_count += 1
        if parentage.outcome == "unresolved":
            unresolved_count += 1
        elif parentage.outcome == "withdrawn":
            demoted_count += 1
        elif parentage.outcome == "orphan":
            orphan_count += 1
        else:
            parent_id = parentage.parent_nucleus_id
            assert parent_id is not None
            linked[parent_id] = linked.get(parent_id, 0) + 1
    return (
        linked,
        orphan_count,
        demoted_count,
        flagged_count,
        unresolved_count,
    )


def _add_field_orientation_columns(
    summary: dict[str, object],
    records: Iterable[Mapping[str, object]],
) -> None:
    """Report field orientation as both an axis and a base-to-tip direction.

    The two answer different questions and disagree on an anti-parallel field:
    the axial columns say the cilia are aligned, the directed columns say they
    have no common heading. Reporting only one would decide which experiment
    the field belongs to on the reader's behalf.

    ``orientation_deg`` is the angle of the base-to-tip vector, and which
    endpoint is the base is decided by the registered ``tip_base`` estimator,
    not observed from a basal-body channel. A directed summary over a field
    whose bases all fell back carries that estimator's tie-break and not a
    measured polarity. The axial columns are free of this: folding an
    orientation onto its reverse discards exactly the component the base
    designation supplies.

    The directed columns are therefore reported with
    ``field_base_designation_biological_fraction``, the share of the same cilia
    whose base was determined from the specimen rather than by the
    coordinate-order tie-break. At 1.0 every base was discriminated; at 0.0 the
    directed columns describe that tie-break and carry no polarity a reader
    should interpret. The fraction is left empty whenever any contributing
    cilium does not carry the provenance, because a fraction over an unknown
    denominator would imply traceability that is not there.
    """

    summary["field_orientation_order_parameter"] = None
    summary["field_mean_orientation_axis_deg"] = None
    summary["field_orientation_axis_dispersion_deg"] = None
    summary["field_base_to_tip_resultant_length"] = None
    summary["field_mean_base_to_tip_direction_deg"] = None
    summary["field_base_to_tip_dispersion_deg"] = None
    summary["field_base_designation_biological_fraction"] = None
    record_list = list(records)
    # Validated before the orientation early-returns below, so a malformed
    # provenance value is rejected on its own terms rather than only when some
    # other cilium in the field happens to carry an orientation.
    biological_fraction = _base_designation_biological_fraction(record_list)
    signed_values: list[float] = []
    has_missing = False
    for record in record_list:
        value = record.get("orientation_deg")
        if value is None:
            has_missing = True
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise TypeError("orientation_deg must be a finite float or None")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("orientation_deg must be finite")
        if value <= -180.0 or value > 180.0:
            raise ValueError(
                "orientation_deg must be in the signed source range (-180, 180]"
            )
        signed_values.append(value)
    if has_missing:
        return
    if not signed_values:
        return

    axial_summary = summarize_axial_orientations_deg(
        [_signed_orientation_deg_to_axial(value) for value in signed_values],
        source_range="axial_0_180",
    )
    summary["field_orientation_order_parameter"] = axial_summary.order_parameter
    summary["field_mean_orientation_axis_deg"] = axial_summary.mean_axis_deg
    summary["field_orientation_axis_dispersion_deg"] = axial_summary.dispersion_deg

    directed_summary = summarize_directed_orientations_deg(signed_values)
    summary["field_base_to_tip_resultant_length"] = directed_summary.resultant_length
    summary["field_mean_base_to_tip_direction_deg"] = (
        directed_summary.mean_direction_deg
    )
    summary["field_base_to_tip_dispersion_deg"] = directed_summary.dispersion_deg
    summary["field_base_designation_biological_fraction"] = biological_fraction


def _base_designation_biological_fraction(
    records: Sequence[Mapping[str, object]],
) -> float | None:
    """Share of ``records`` whose base was determined from the specimen.

    Returns ``None`` for an empty field, and when any record omits
    ``base_designation_source``, so the column is empty rather than reporting a
    share over a denominator that does not cover every cilium behind the
    directed columns.
    """

    if not records:
        return None
    determined = 0
    for record in records:
        source = record.get(BASE_DESIGNATION_SOURCE_COLUMN)
        if source is None:
            return None
        if not isinstance(source, str):
            raise TypeError("base_designation_source must be a string or None")
        if source not in BASE_DESIGNATION_SOURCES:
            raise ValueError(
                "base_designation_source must be one of "
                f"{sorted(BASE_DESIGNATION_SOURCES)}; got {source!r}"
            )
        if source in BIOLOGICAL_BASE_DESIGNATION_SOURCES:
            determined += 1
    return determined / len(records)


def _signed_orientation_deg_to_axial(value: float) -> float:
    if value <= -180.0 or value > 180.0:
        raise ValueError("orientation_deg must be in the signed source range (-180, 180]")
    axial = value % 180.0
    if axial == -0.0:
        axial = 0.0
    return float(axial)


def _positive_int_set_or_none(
    values: Iterable[int] | None,
    name: str,
) -> set[int] | None:
    if values is None:
        return None
    result: set[int] = set()
    for value in values:
        if not is_valid_parent_id(value):
            raise ValueError(f"{name} must contain positive integer nucleus ids")
        result.add(int(value))
    return result


def _nonnegative_int_or_none(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int or None")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _positive_int_or_none(value: int | None, name: str) -> int | None:
    value = _nonnegative_int_or_none(value, name)
    if value is not None and value == 0:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_float_or_none(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} must be a finite float or None")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _bool_or_none(value: object, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{name} must be a bool or None")
