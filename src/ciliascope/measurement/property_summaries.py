"""Property summaries that describe what a measurement run produced.

Each measured property (a per-cilium endpoint such as length or mean
intensity, a per-nucleus scalar, a signal-scalar outcome, the field's
percent ciliated and cilia per 100 nuclei, the edge-corrected neighbour
distance) gets one :class:`MeasurementPropertySummary` per field:
which producer made it, how many observations were expected, and how many
succeeded, were skipped or failed, with a count per reason. Endpoint
availability resolves a producer summary by property id and refuses an
endpoint that has none, so a property missing here is never silently treated
as measured.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ciliascope.contracts.analysis_endpoints import (
    get_analysis_endpoint_declaration,
    per_nucleus_scalar_endpoint_ids,
    sole_request_for_endpoint,
)
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_ID,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
)
from ciliascope.contracts.measurement_profile import (
    NOT_MEASURED_ESTIMATOR_ID,
    MeasurementProfile,
)
from ciliascope.contracts.measurement_status import MeasurementPropertySummary
from ciliascope.contracts.signal_scalars import (
    END_ENRICHMENT_RATIO_IDS,
    SIGNAL_SCALAR_IDS,
    SIGNAL_SCALAR_SOURCE_QUANTITY,
    count_signal_scalar_outcomes,
    signal_scalar_column,
)
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_SUBTRACTED_QUANTITY,
    BACKGROUND_SUBTRACTED_ROLE_KIND,
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    background_subtracted_column,
    count_background_subtracted_outcomes,
)
from ciliascope.contracts.within_mask_scalars import (
    WITHIN_MASK_INTENSITY_IDS,
    WITHIN_MASK_ROLE_KIND,
    WITHIN_MASK_SOURCE_QUANTITY,
    count_within_mask_outcomes,
    within_mask_scalar_column,
)
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.registry import describe_estimator


# Which measured quantity produces each per-cilium analysis endpoint.
#
# One quantity can back several endpoints: the length estimators return an
# endpoint chord beside their arclength, and the within-mask reduction
# returns seven scalars from one pass over the foreground pixels. Endpoints
# that share a quantity share its status column, so their observation
# counts agree by construction rather than by coincidence.
#
# Every endpoint the analysis catalog declares with a ``per_cilium`` table
# role must appear here, because availability resolves a producer summary
# by exactly this property id and refuses an endpoint that has none.
_PER_CILIUM_ENDPOINT_QUANTITIES: tuple[tuple[str, str], ...] = (
    ("tip_to_tip_length_um", "length"),
    ("length_um", "length"),
    ("straightness_dimensionless", "length"),
    ("mean_intensity_on_centerline_au", "intensity_profile"),
    ("integrated_intensity_on_centerline_au_um", "intensity_profile"),
    ("min_intensity_within_mask_au", "intensity_within_mask"),
    ("max_intensity_within_mask_au", "intensity_within_mask"),
    ("mean_intensity_within_mask_au", "intensity_within_mask"),
    ("median_intensity_within_mask_au", "intensity_within_mask"),
    ("std_intensity_within_mask_au", "intensity_within_mask"),
    ("integrated_intensity_au", "intensity_within_mask"),
    ("top_10pct_mean_intensity_au", "intensity_within_mask"),
    ("tip_to_base_ratio", "intensity_profile"),
    ("intensity_end_disparity_ratio", "intensity_profile"),
    ("intensity_cv", "intensity_profile"),
    *((scalar_id, "intensity_profile") for scalar_id in END_ENRICHMENT_RATIO_IDS),
    *(
        (scalar_id, BACKGROUND_SUBTRACTED_QUANTITY)
        for scalar_id in SUBTRACTED_INTENSITY_IDS
    ),
)


def _per_cilium_property_summary(
    profile: MeasurementProfile,
    rows: tuple[Mapping[str, object], ...],
    endpoint_id: str,
    quantity: str,
) -> MeasurementPropertySummary:
    """Summarize what the run observed for one per-cilium endpoint.

    The counts come from the measured quantity's own status and reason
    columns, which every cilium row carries whether or not the profile
    measured that quantity. A profile that declares the quantity
    ``not_measured`` reports ``requested=False``, so a consumer can tell a
    quantity nobody asked for from one that was asked for and failed.

    An endpoint is also not requested when the declared estimator measures
    the quantity without writing the endpoint's column: only the B-spline
    length estimator extends the centre line to the mask's edge, so a
    profile measuring length another way has a centerline length and no
    tip-to-tip length. Every row is then an observation nobody asked for,
    whatever the quantity's own status says about the columns it did write.
    """

    estimator = profile.estimators[quantity]
    quantity_measured = estimator.estimator_id != NOT_MEASURED_ESTIMATOR_ID
    measured = quantity_measured
    if quantity_measured:
        ensure_builtin_estimators_registered()
        measured = (
            endpoint_id in describe_estimator(quantity, estimator.estimator_id).scalar_columns
        )
    status_counts = {
        "ok": 0,
        "skipped": 0,
        "failed_input": 0,
        "failed_computation": 0,
    }
    reason_counts: dict[str, int] = {}
    if quantity_measured and not measured:
        status_counts["skipped"] = len(rows)
        if rows:
            reason_counts["not_requested"] = len(rows)
    else:
        for row in rows:
            status_counts[str(row[f"{quantity}_status"])] += 1
            reason = row.get(f"{quantity}_reason_code")
            if reason is not None:
                reason_text = str(reason)
                reason_counts[reason_text] = reason_counts.get(reason_text, 0) + 1

    return MeasurementPropertySummary(
        property_id=endpoint_id,
        capability_variant="default",
        requested=measured,
        producer_quantity_id=quantity,
        producer_id=estimator.estimator_id,
        producer_version=estimator.version,
        source_table_role="per_cilium",
        expected_observation_count=len(rows),
        emitted_row_count=len(rows),
        successful_observation_count=status_counts["ok"],
        skipped_observation_count=status_counts["skipped"],
        failed_input_count=status_counts["failed_input"],
        failed_computation_count=status_counts["failed_computation"],
        reason_counts=reason_counts,
    )


def _per_nucleus_property_summaries(
    per_nucleus_rows: tuple[Mapping[str, object], ...],
) -> tuple[MeasurementPropertySummary, ...]:
    """Summarize what the run observed for each per-nucleus endpoint.

    Unlike a per-cilium quantity, a per-nucleus column carries no status of
    its own: the geometry core either returns every descriptor for a nucleus
    or raises, so an emitted row is a measured row. What varies between rows
    is eligibility, and the endpoints do not share one rule. A shape
    descriptor is computed on the visible region, so a nucleus meeting the
    boundary yields the shape of the truncated part; a fixed-radius neighbour
    count is taken over a disc that may extend past the frame, so what decides
    it is the centroid's distance to the frame rather than whether the frame
    cuts the nucleus. Each endpoint therefore names its own deciding column
    and the value that means eligible, and this reads that declaration rather
    than assuming the shape rule for everything in the table.

    Every emitted row is expected, and the ineligible ones are reported as
    ineligible rather than dropped silently or called failures. They are not
    failures: the visible region of a boundary-crossing nucleus was measured
    correctly, and what the endpoint refuses is letting that truncated value
    stand for the quantity. Counting them as failed inputs would make a sample
    unusable whenever any nucleus met the boundary, which on real fields is
    nearly always.

    A row carrying no verdict at all is skipped rather than judged. The
    neighbour count is optional -- a run with local density switched off
    emits neither a count nor a border verdict -- and reading that absent
    verdict as "ineligible" would report an eligibility refusal for a
    quantity the run never measured.

    A field whose nuclei are all ineligible reports no successful
    observation, which is what makes that unit unavailable for the endpoint
    instead of contributing a mean of truncated values.
    """

    if not per_nucleus_rows:
        return ()
    summaries: list[MeasurementPropertySummary] = []
    for endpoint_id in per_nucleus_scalar_endpoint_ids():
        declaration = get_analysis_endpoint_declaration(endpoint_id)
        eligibility = declaration.row_eligibility
        variant = declaration.capability_variant_for(
            sole_request_for_endpoint(endpoint_id)
        )
        successful = 0
        ineligible = 0
        failed_input = 0
        skipped = 0
        reason_counts: dict[str, int] = {}
        for row in per_nucleus_rows:
            verdict = None if eligibility is None else row[eligibility.column]
            if eligibility is not None and verdict is None:
                reason = "not_requested"
                skipped += 1
            elif eligibility is not None and bool(verdict) != eligibility.eligible_when:
                reason = "usable_range_refused"
                ineligible += 1
            elif row.get(endpoint_id) is None:
                reason = "missing_geometry"
                failed_input += 1
            else:
                successful += 1
                continue
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        summaries.append(
            MeasurementPropertySummary(
                property_id=endpoint_id,
                capability_variant=variant,
                requested=skipped < len(per_nucleus_rows),
                producer_quantity_id=endpoint_id,
                producer_id=NUCLEUS_MEASUREMENT_CONTRACT_ID,
                producer_version=NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
                source_table_role="per_nucleus",
                expected_observation_count=len(per_nucleus_rows),
                emitted_row_count=len(per_nucleus_rows),
                successful_observation_count=successful,
                skipped_observation_count=skipped,
                failed_input_count=failed_input,
                failed_computation_count=0,
                reason_counts=reason_counts,
                ineligible_observation_count=ineligible,
            )
        )
    return tuple(summaries)


def _signal_scalar_property_summary(
    column: str,
    rows: tuple[Mapping[str, object], ...],
    *,
    requested: bool,
    producer_id: str,
    producer_version: str,
    channel_present: bool,
) -> MeasurementPropertySummary:
    """Summarize one scale-free scalar column by the signal-scalar cell rule.

    Each cell is read by the one rule in ``ciliascope.contracts.signal_scalars``
    that the run manifest also applies when it recounts the published table:
    a blank ratio on a cilium whose base was never established is outside the
    scalar's scope, not a failure and not a measured value, and any other
    blank takes the failure recorded by whatever sampled the centerline (the
    intensity-profile quantity, or the bound marker's own outcome columns).
    """

    status_counts, reason_counts = count_signal_scalar_outcomes(
        rows, column, channel_present=channel_present
    )
    return MeasurementPropertySummary(
        property_id=column,
        capability_variant="default",
        requested=requested,
        producer_quantity_id=SIGNAL_SCALAR_SOURCE_QUANTITY,
        producer_id=producer_id,
        producer_version=producer_version,
        source_table_role="per_cilium",
        expected_observation_count=len(rows),
        emitted_row_count=len(rows),
        successful_observation_count=status_counts["ok"],
        skipped_observation_count=status_counts["skipped"],
        failed_input_count=status_counts["failed_input"],
        failed_computation_count=status_counts["failed_computation"],
        reason_counts=reason_counts,
        ineligible_observation_count=status_counts["ineligible"],
    )


def _signal_scalar_property_summaries(
    profile: MeasurementProfile,
    rows: tuple[Mapping[str, object], ...],
    *,
    bound_signal_markers: tuple[str, ...],
) -> list[MeasurementPropertySummary]:
    """One summary per scale-free scalar column, unsuffixed and marker-suffixed.

    The segmentation channel's own columns are produced by the
    intensity-profile estimator; a marker-suffixed column's producer is the
    role binding, whose kind and version identify what filled it.
    """

    sampling = profile.estimators[SIGNAL_SCALAR_SOURCE_QUANTITY]
    if sampling.estimator_id == NOT_MEASURED_ESTIMATOR_ID:
        # No centerline was sampled, so the cells are blank on every
        # row for the one reason the generic per-cilium summary would also
        # report: nobody asked. Reading the cells would call each blank an
        # ineligible or missing value instead.
        summaries = [
            _per_cilium_property_summary(
                profile, rows, scalar_id, SIGNAL_SCALAR_SOURCE_QUANTITY
            )
            for scalar_id in SIGNAL_SCALAR_IDS
        ]
    else:
        summaries = [
            _signal_scalar_property_summary(
                scalar_id,
                rows,
                requested=True,
                producer_id=sampling.estimator_id,
                producer_version=sampling.version,
                channel_present=True,
            )
            for scalar_id in SIGNAL_SCALAR_IDS
        ]
    for binding in profile.role_bindings:
        if binding.role_kind in (WITHIN_MASK_ROLE_KIND, BACKGROUND_SUBTRACTED_ROLE_KIND):
            continue
        for scalar_id in SIGNAL_SCALAR_IDS:
            summaries.append(
                _signal_scalar_property_summary(
                    signal_scalar_column(scalar_id, binding.marker_id),
                    rows,
                    requested=True,
                    producer_id=binding.role_kind,
                    producer_version=binding.version,
                    channel_present=binding.marker_id in bound_signal_markers,
                )
            )
    return summaries


def _marker_within_mask_property_summaries(
    profile: MeasurementProfile,
    rows: tuple[Mapping[str, object], ...],
    *,
    bound_signal_markers: tuple[str, ...],
) -> list[MeasurementPropertySummary]:
    """One summary per within-mask intensity column of each marker bound to the mask.

    Each cell is read against the marker's own within-mask outcome columns,
    by the rule the run manifest applies when it recounts the published
    table. The detector ceiling and the saturated fraction are not
    summarized: they qualify the intensity columns and are not measurements
    a comparison is run on.
    """

    summaries: list[MeasurementPropertySummary] = []
    for binding in profile.role_bindings:
        if binding.role_kind != WITHIN_MASK_ROLE_KIND:
            continue
        for scalar_id in WITHIN_MASK_INTENSITY_IDS:
            column = within_mask_scalar_column(scalar_id, binding.marker_id)
            status_counts, reason_counts = count_within_mask_outcomes(
                rows, column, channel_present=binding.marker_id in bound_signal_markers
            )
            summaries.append(
                MeasurementPropertySummary(
                    property_id=column,
                    capability_variant="default",
                    requested=True,
                    producer_quantity_id=WITHIN_MASK_SOURCE_QUANTITY,
                    producer_id=binding.role_kind,
                    producer_version=binding.version,
                    source_table_role="per_cilium",
                    expected_observation_count=len(rows),
                    emitted_row_count=len(rows),
                    successful_observation_count=status_counts["ok"],
                    skipped_observation_count=status_counts["skipped"],
                    failed_input_count=status_counts["failed_input"],
                    failed_computation_count=status_counts["failed_computation"],
                    reason_counts=reason_counts,
                    ineligible_observation_count=status_counts["ineligible"],
                )
            )
    return summaries


def _background_subtracted_summary(
    column: str,
    rows: tuple[Mapping[str, object], ...],
    *,
    producer_id: str,
    producer_version: str,
    channel_present: bool,
) -> MeasurementPropertySummary:
    """Summarize one background-subtracted column by its cell rule; always requested."""
    status_counts, reason_counts = count_background_subtracted_outcomes(
        rows, column, channel_present=channel_present
    )
    return MeasurementPropertySummary(
        property_id=column,
        capability_variant="default",
        requested=True,
        producer_quantity_id=BACKGROUND_SUBTRACTED_QUANTITY,
        producer_id=producer_id,
        producer_version=producer_version,
        source_table_role="per_cilium",
        expected_observation_count=len(rows),
        emitted_row_count=len(rows),
        successful_observation_count=status_counts["ok"],
        skipped_observation_count=status_counts["skipped"],
        failed_input_count=status_counts["failed_input"],
        failed_computation_count=status_counts["failed_computation"],
        reason_counts=reason_counts,
        ineligible_observation_count=status_counts["ineligible"],
    )


def _background_subtracted_property_summaries(
    profile: MeasurementProfile,
    rows: tuple[Mapping[str, object], ...],
    *,
    bound_signal_markers: tuple[str, ...],
) -> list[MeasurementPropertySummary]:
    """One summary per background-subtracted intensity, unsuffixed and marker-suffixed.

    A subtracted value can be blank on a cilium whose background was taken
    (a total per micrometre without a measured length, a ratio over a
    cilium channel at or below its background), so each cell is read by the
    cell rule in ``ciliascope.contracts.background_subtracted_scalars``
    rather than by the quantity's status alone. A profile that does not
    measure the segmentation channel's background reports it as not
    requested. The background statistics, pixel counts, edge fractions and
    saturated fraction qualify the intensities and are not summarized.
    """

    estimator = profile.estimators[BACKGROUND_SUBTRACTED_QUANTITY]
    if estimator.estimator_id == NOT_MEASURED_ESTIMATOR_ID:
        summaries = [
            _per_cilium_property_summary(profile, rows, scalar_id, BACKGROUND_SUBTRACTED_QUANTITY)
            for scalar_id in SUBTRACTED_INTENSITY_IDS
        ]
    else:
        summaries = [
            _background_subtracted_summary(
                scalar_id,
                rows,
                producer_id=estimator.estimator_id,
                producer_version=estimator.version,
                channel_present=True,
            )
            for scalar_id in SUBTRACTED_INTENSITY_IDS
        ]
    for binding in profile.role_bindings:
        if binding.role_kind != BACKGROUND_SUBTRACTED_ROLE_KIND:
            continue
        for scalar_id in (*SUBTRACTED_INTENSITY_IDS, RATIO_ID):
            summaries.append(
                _background_subtracted_summary(
                    background_subtracted_column(scalar_id, binding.marker_id),
                    rows,
                    producer_id=binding.role_kind,
                    producer_version=binding.version,
                    channel_present=binding.marker_id in bound_signal_markers,
                )
            )
    return summaries


def _cilium_property_summaries(
    profile: MeasurementProfile,
    *,
    per_cilium_rows: Iterable[Mapping[str, object]],
    per_field_summary_row: Mapping[str, object],
    per_nucleus_rows: tuple[Mapping[str, object], ...] = (),
    bound_signal_markers: tuple[str, ...] = (),
) -> tuple[MeasurementPropertySummary, ...]:
    """Every property summary for one field, per-cilium first, then field-level, then per-nucleus.

    ``percent_ciliated`` gets one summary per edge variant, with one
    observation each: it fails as ``missing_denominator`` when the variant's
    nucleus total is absent or zero, and as
    ``unresolved_parent_link_provenance`` when the ciliated-nucleus count is
    absent. ``cilia_per_100_nuclei`` fails as ``missing_denominator`` when
    absent. Raises ``ValueError`` when a ciliated-nucleus count exceeds its
    nucleus total.
    """
    rows = tuple(per_cilium_rows)
    summaries = [
        _per_cilium_property_summary(profile, rows, endpoint_id, quantity)
        for endpoint_id, quantity in _PER_CILIUM_ENDPOINT_QUANTITIES
        if endpoint_id not in SIGNAL_SCALAR_IDS and endpoint_id not in SUBTRACTED_INTENSITY_IDS
    ]
    summaries.extend(
        _signal_scalar_property_summaries(
            profile, rows, bound_signal_markers=bound_signal_markers
        )
    )
    summaries.extend(
        _marker_within_mask_property_summaries(
            profile, rows, bound_signal_markers=bound_signal_markers
        )
    )
    summaries.extend(
        _background_subtracted_property_summaries(
            profile, rows, bound_signal_markers=bound_signal_markers
        )
    )

    for variant in ("edge_included", "edge_excluded"):
        numerator = per_field_summary_row.get(
            f"ciliated_nucleus_count_{variant}"
        )
        denominator = per_field_summary_row.get(f"total_nuclei_{variant}")
        if denominator is None or denominator == 0:
            successful = 0
            reason = "missing_denominator"
        elif numerator is None:
            successful = 0
            reason = "unresolved_parent_link_provenance"
        elif int(numerator) > int(denominator):
            raise ValueError(
                f"ciliated nucleus count {numerator} exceeds total nuclei count "
                f"{denominator} for {variant}"
            )
        else:
            successful = 1
            reason = None
        summaries.append(
            MeasurementPropertySummary(
                property_id="percent_ciliated",
                capability_variant=variant,
                requested=True,
                producer_quantity_id=None,
                producer_id=PER_FIELD_SUMMARY_CONTRACT_ID,
                producer_version=PER_FIELD_SUMMARY_CONTRACT_VERSION,
                source_table_role="per_field_summary",
                expected_observation_count=1,
                emitted_row_count=1,
                successful_observation_count=successful,
                skipped_observation_count=0,
                failed_input_count=0 if reason is None else 1,
                failed_computation_count=0,
                reason_counts={} if reason is None else {reason: 1},
            )
        )
    burden = per_field_summary_row.get("cilia_per_100_nuclei")
    burden_successful = int(burden is not None)
    burden_reason = None if burden is not None else "missing_denominator"
    summaries.append(
        MeasurementPropertySummary(
            property_id="cilia_per_100_nuclei",
            capability_variant="default",
            requested=True,
            producer_quantity_id=None,
            producer_id=PER_FIELD_SUMMARY_CONTRACT_ID,
            producer_version=PER_FIELD_SUMMARY_CONTRACT_VERSION,
            source_table_role="per_field_summary",
            expected_observation_count=1,
            emitted_row_count=1,
            successful_observation_count=burden_successful,
            skipped_observation_count=0,
            failed_input_count=1 - burden_successful,
            failed_computation_count=0,
            reason_counts={} if burden_reason is None else {burden_reason: 1},
        )
    )
    summaries.append(
        _edge_corrected_neighbour_distance_property_summary(per_field_summary_row)
    )
    summaries.extend(_per_nucleus_property_summaries(per_nucleus_rows))
    return tuple(summaries)


def _edge_corrected_neighbour_distance_property_summary(
    per_field_summary_row: Mapping[str, object],
) -> MeasurementPropertySummary:
    """Summarize the field's edge-corrected nearest-neighbour distance.

    The field is the observation, so there is exactly one, and its outcome is
    whether the survival estimate is identified. It is not when the field
    holds no nucleus pair to measure at all, and it is not when every nucleus
    is nearer the frame than its nearest visible neighbour -- every
    observation is then censored, the curve never steps down, and no mean
    follows from it. The second case is reported as a missing input rather
    than as an estimator failure: nothing computed wrongly, the field simply
    carries no complete observation to estimate from.
    """

    endpoint_id = "edge_corrected_mean_nearest_neighbour_nucleus_distance_um"
    estimate = per_field_summary_row.get(endpoint_id)
    complete = per_field_summary_row.get(
        "edge_corrected_neighbour_distance_complete_count"
    )
    if estimate is not None:
        successful, failed_input, reason_counts = 1, 0, {}
    elif complete is None:
        # No nucleus in the field carried both a neighbour distance and a
        # centroid-to-frame distance, so there was nothing to censor.
        successful, failed_input, reason_counts = 0, 1, {"missing_geometry": 1}
    else:
        successful, failed_input, reason_counts = 0, 1, {"missing_required_input": 1}
    return MeasurementPropertySummary(
        property_id=endpoint_id,
        capability_variant="default",
        requested=True,
        producer_quantity_id=None,
        producer_id=PER_FIELD_SUMMARY_CONTRACT_ID,
        producer_version=PER_FIELD_SUMMARY_CONTRACT_VERSION,
        source_table_role="per_field_summary",
        expected_observation_count=1,
        emitted_row_count=1,
        successful_observation_count=successful,
        skipped_observation_count=0,
        failed_input_count=failed_input,
        failed_computation_count=0,
        reason_counts=reason_counts,
    )
