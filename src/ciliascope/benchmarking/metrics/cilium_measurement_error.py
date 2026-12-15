"""Per-cilium measurement error between predicted and annotated masks.

A missed tip can change length substantially despite high pixel overlap.
Measure both masks of each optimal match through the same profile as the
analysis, including path extraction, estimator execution and scalar reporting.
Report unmatched counts separately because unmatched objects lack a comparison.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.length_error_aggregation import fov_estimand_status
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.benchmarking.metrics.matching import (
    InstanceMasks,
    hungarian_instance_matches,
    instance_mask,
)
from ciliascope.measurement.estimators.centerline import (
    CenterlineExtractionError,
    centerline_mask,
)
from ciliascope.measurement.path_provider import build_path_provider_from_profile
from ciliascope.measurement.profile_rows import (
    runtime_dependencies_for_quantities,
    scalar_measurements_from_execution_result,
)
from ciliascope.measurement.estimator_execution import execute_measurements
from ciliascope.numerics.verification.error_metrics import pointwise_errors

# The measured columns the reported panel carries an error for. The two
# curvature entries are the robust interior median and the robust maximum
# rather than a naive mean and maximum: on a discrete centerline a naive
# maximum is set by estimator noise at the single worst point, which is why
# the measurement layer does not emit one.
PANEL_MEASUREMENT_COLUMNS: tuple[str, ...] = (
    "length_um",
    "curvature_interior_median_per_um",
    "curvature_robust_max_per_um",
    "mean_width_um",
    "orientation_deg",
)

# Which measurement quantity has to execute for each panel column to exist.
_COLUMN_QUANTITY: Mapping[str, str] = {
    "length_um": "length",
    "curvature_interior_median_per_um": "curvature",
    "curvature_robust_max_per_um": "curvature",
    "mean_width_um": "width",
    "orientation_deg": "orientation",
}

# The estimator id a profile uses to declare that it does not measure a
# quantity at all.
_NOT_MEASURED = "not_measured"


def required_quantities_for_columns(
    columns: Sequence[str],
    *,
    profile: MeasurementProfile,
) -> tuple[str, ...]:
    """The measurement quantities that must execute to produce ``columns``.

    Parameters
    ----------
    columns : Sequence[str]
        Requested scalar columns.
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.

    Returns
    -------
    tuple[str, ...]
        Distinct quantities in request order followed by their runtime dependencies,
        including the base-to-tip designation where required for orientation.

    Raises
    ------
    ValueError
        A column has no known measurement quantity.
    """

    quantities: list[str] = []
    for column in columns:
        quantity = _COLUMN_QUANTITY.get(column)
        if quantity is None:
            raise ValueError(
                f"no measurement quantity produces column {column!r}; known columns are "
                f"{sorted(_COLUMN_QUANTITY)}"
            )
        if quantity not in quantities:
            quantities.append(quantity)
    for dependency in runtime_dependencies_for_quantities(profile, list(quantities)):
        if dependency not in quantities:
            quantities.append(dependency)
    return tuple(quantities)


def validate_profile_supports_columns(
    profile: MeasurementProfile,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> None:
    """Reject a profile that cannot produce the requested panel columns.

    Parameters
    ----------
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    columns : Sequence[str]
        Requested scalar columns.

    Raises
    ------
    ValueError
        An unknown column is requested, or the profile disables a required estimator
        or runtime path extraction.

    Notes
    -----
    Fixture paths are keyed by sample and object id. A prediction has no fixture row,
    so its profile must derive a centerline from the mask.
    """

    skeleton = profile.estimators["skeleton_path"].estimator_id
    if skeleton == _NOT_MEASURED:
        raise ValueError(
            "measurement-error reporting needs a profile that derives centerlines from "
            "the mask at runtime; this profile selects the fixture-mode skeleton_path "
            "estimator, which has no row for a predicted object"
        )
    unmeasured = [
        quantity
        for quantity in required_quantities_for_columns(columns, profile=profile)
        if profile.estimators[quantity].estimator_id == _NOT_MEASURED
    ]
    if unmeasured:
        raise ValueError(
            "measurement profile does not measure "
            f"{', '.join(sorted(unmeasured))}, so the requested columns cannot be "
            "produced; select estimators for those quantities or narrow the requested "
            "columns"
        )


def resolve_panel_profile(
    profile_id: str,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> MeasurementProfile:
    """Resolve a declared profile id to the profile the panel will measure with.

    Parameters
    ----------
    profile_id : str
        Name of a packaged preset.
    columns : Sequence[str]
        Requested scalar columns.

    Returns
    -------
    MeasurementProfile
        A compatible profile fixed by the source revision, independent of local
        overrides.

    Raises
    ------
    KeyError
        No packaged preset has that id.
    ValueError
        An unknown column is requested, or the profile disables a required estimator
        or runtime path extraction.
    """

    from ciliascope.knowledge.registry import (
        resolve_packaged_measurement_profile_preset,
    )

    profile = resolve_packaged_measurement_profile_preset(profile_id).profile
    validate_profile_supports_columns(profile, columns)
    return profile


def panel_profile_provenance(
    profile: MeasurementProfile,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> dict[str, object]:
    """Identify the estimators behind a set of measurement errors.

    Parameters
    ----------
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    columns : Sequence[str]
        Requested scalar columns.

    Returns
    -------
    dict[str, object]
        Profile id and fingerprint, column names and estimator ids for the path,
        quantities and dependencies.

    Raises
    ------
    ValueError
        A column has no known measurement quantity.

    Notes
    -----
    Differences between estimators, particularly for curvature, can change measured
    errors even for identical predictions.
    """

    quantities = required_quantities_for_columns(columns, profile=profile)
    return {
        "profile_id": profile.profile_id,
        "profile_fingerprint": profile.fingerprint(),
        "columns": list(columns),
        "estimators": {
            quantity: profile.estimators[quantity].estimator_id
            for quantity in ("skeleton_path", *quantities)
        },
    }


@dataclass(frozen=True)
class PairedMeasurement:
    """One matched pair's measured value on each side of one column.

    Attributes
    ----------
    column : str
        Scalar column specifying the quantity and units.
    predicted : float
        Value from the predicted mask.
    annotated : float
        Value from the annotated mask.
    """

    column: str
    predicted: float
    annotated: float


@dataclass(frozen=True)
class FieldMeasurementErrors:
    """One field of view's matched-pair measurements and its unmatched counts.

    Attributes
    ----------
    sample_id : str
        Field identifier.
    pairs : tuple[PairedMeasurement, ...]
        One entry per column and match with two centerlines. An estimator refusal
        leaves its column non-finite.
    unmatched_predictions : int
        Predictions left unmatched by assignment.
    unmatched_annotations : int
        Annotations left unmatched by assignment.
    unmeasurable_pairs : int
        Matches lacking a centerline on at least one side.
    reference_instances : int
        Number of annotated instances.
    """

    sample_id: str
    pairs: tuple[PairedMeasurement, ...]
    unmatched_predictions: int
    unmatched_annotations: int
    unmeasurable_pairs: int
    reference_instances: int

    @property
    def is_estimable(self) -> bool:
        """Whether any paired entries exist, even if their values are non-finite."""
        return bool(self.pairs)

    def matched_pairs(self, column: str) -> int:
        """How many pairs the assignment matched, as seen from one column.

        Parameters
        ----------
        column : str
            Name of a measured column.

        Returns
        -------
        int
            Column entries plus matches lacking a centerline.
        """
        return self.unmeasurable_pairs + sum(pair.column == column for pair in self.pairs)

    def measurement_failed_pairs(self, column: str) -> int:
        """Matched pairs with no finite value for ``column`` on one side or both.

        Parameters
        ----------
        column : str
            Name of a measured column.

        Returns
        -------
        int
            Matches without a centerline or with a non-finite value on either side.
        """
        measured = sum(
            pair.column == column
            and bool(np.isfinite(pair.predicted))
            and bool(np.isfinite(pair.annotated))
            for pair in self.pairs
        )
        return self.matched_pairs(column) - measured

    def estimand_status(self, column: str) -> str:
        """Classify field coverage for one column.

        Parameters
        ----------
        column : str
            Name of a measured column.

        Returns
        -------
        str
            Status from ``fov_estimand_status`` after excluding failed pairs.
        """
        matched = self.matched_pairs(column)
        return fov_estimand_status(
            reference_instances=self.reference_instances,
            matched_pairs=matched,
            measurable_pairs=matched - self.measurement_failed_pairs(column),
        )

    def mean_absolute_error(self, column: str) -> float | None:
        """Compute mean absolute error in the column’s units.

        Parameters
        ----------
        column : str
            Name of a measured column.

        Returns
        -------
        float | None
            Mean of abs(predicted - annotated) over finite pairs, or ``None`` without
            any.
        """
        deviations = [
            abs(pair.predicted - pair.annotated)
            for pair in self.pairs
            if pair.column == column
            and np.isfinite(pair.predicted)
            and np.isfinite(pair.annotated)
        ]
        if not deviations:
            return None
        return float(np.mean(deviations))


def measure_object_columns(
    mask: np.ndarray,
    *,
    profile: MeasurementProfile,
    pixel_size_um: float,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
    object_id: int = 1,
) -> dict[str, float] | None:
    """Measure one object's panel columns through ``profile``.

    Parameters
    ----------
    mask : np.ndarray
        Single-object mask.
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    pixel_size_um : float
        Pixel size in micrometres.
    columns : Sequence[str]
        Requested scalar columns.
    object_id : int
        Identifier passed to the path provider.

    Returns
    -------
    dict[str, float] | None
        Scalar values by column, or ``None`` if no path can be traced, as for a closed
        loop or a single pixel.

    Raises
    ------
    ValueError
        An unknown column is requested, or the profile disables a required estimator
        or runtime path extraction.

    Notes
    -----
    Estimator failures affect their own columns only. A path too short for a B-spline
    second derivative can yield non-finite curvature and still contribute to the
    length comparison.
    """

    values, _failures = _measure_object(
        mask,
        profile=profile,
        pixel_size_um=pixel_size_um,
        columns=columns,
        object_id=object_id,
    )
    return values


def measure_object_length(
    mask: np.ndarray,
    *,
    profile: MeasurementProfile,
    pixel_size_um: float,
    object_id: int = 1,
) -> tuple[float | None, str | None]:
    """One object's centerline length in micrometres, or why it has none.

    Parameters
    ----------
    mask : np.ndarray
        Single-object mask.
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    pixel_size_um : float
        Pixel size in micrometres.
    object_id : int
        Identifier passed to the path provider.

    Returns
    -------
    tuple[float | None, str | None]
        ``(length, None)`` for finite ``length_um``, otherwise ``(None, reason)``
        describing the path failure, estimator refusal or non-finite result.

    Raises
    ------
    ValueError
        The profile disables path extraction or a quantity required for length.
    """

    values, failures = _measure_object(
        mask,
        profile=profile,
        pixel_size_um=pixel_size_um,
        columns=("length_um",),
        object_id=object_id,
    )
    if values is None:
        return None, failures["centerline"]
    length_um = values["length_um"]
    if np.isfinite(length_um):
        return float(length_um), None
    return None, failures.get("length", "length estimator returned a non-finite value")


def _measure_object(
    mask: np.ndarray,
    *,
    profile: MeasurementProfile,
    pixel_size_um: float,
    columns: Sequence[str],
    object_id: int,
) -> tuple[dict[str, float] | None, dict[str, str]]:
    """Trace one object and measure ``columns``, keeping each refusal's reason.

    Returns ``(None, {"centerline": reason})`` when no centerline exists, and
    otherwise the measured columns (non-finite where the quantity refused)
    with the refused quantities' reasons keyed by quantity.
    """

    validate_profile_supports_columns(profile, columns)
    path_provider = build_path_provider_from_profile(
        profile, fixture=None, sample_id=_MEASUREMENT_SAMPLE_ID
    )
    binary = np.asarray(mask, dtype=bool)
    # The centre line is traced from, and its widths read on, the mask with
    # the interior holes filled that the optics cannot resolve, exactly as a
    # measurement run does; the mask's own quantities read it as drawn.
    traced_from = centerline_mask(binary, pixel_size_um=float(pixel_size_um))
    try:
        path = path_provider(object_id, traced_from)
    except CenterlineExtractionError as error:
        return None, {"centerline": f"{type(error).__name__}: {error}"}
    if path is None or np.asarray(path).size == 0:
        return None, {"centerline": "CenterlineExtractionError: no centerline was traced"}

    result = execute_measurements(
        profile,
        quantities=list(required_quantities_for_columns(columns, profile=profile)),
        path=np.asarray(path, dtype=np.float64),
        mask=binary,
        centerline_mask=traced_from,
        pixel_size_um=float(pixel_size_um),
        isolate_failures=True,
    )
    scalars = scalar_measurements_from_execution_result(
        profile=profile,
        result=result,
        path=np.asarray(path, dtype=np.float64),
        pixel_size_um=float(pixel_size_um),
    )
    measured: dict[str, float] = {}
    for column in columns:
        value = scalars.get(column)
        measured[column] = float(value) if isinstance(value, (int, float)) else float("nan")
    return measured, dict(result.failures)


# The measurement profile's fixture mode keys paths by sample id. The panel
# never runs in fixture mode (a predicted mask has no fixture row), so this
# identifier only exists to satisfy the provider constructor's signature, and
# a fixture-mode profile is rejected before it is used.
_MEASUREMENT_SAMPLE_ID = "measurement-error-panel"


def measure_field_pairs(
    predicted_instances: InstanceMasks,
    annotated_instances: InstanceMasks,
    *,
    profile: MeasurementProfile,
    pixel_size_um: float,
    sample_id: str,
    iou_threshold: float,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> FieldMeasurementErrors:
    """Measure optimally matched pairs in one field.

    Parameters
    ----------
    predicted_instances : InstanceMasks
        Predicted instances.
    annotated_instances : InstanceMasks
        Annotated instances.
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    pixel_size_um : float
        Pixel size in micrometres.
    sample_id : str
        Field identifier.
    iou_threshold : float
        Minimum qualifying IoU, inclusive.
    columns : Sequence[str]
        Requested scalar columns.

    Returns
    -------
    FieldMeasurementErrors
        Paired values and counts for unmatched and unmeasurable objects.
    """

    return measure_field_pairs_at_thresholds(
        predicted_instances,
        annotated_instances,
        profile=profile,
        pixel_size_um=pixel_size_um,
        sample_id=sample_id,
        iou_thresholds=(iou_threshold,),
        columns=columns,
    )[float(iou_threshold)]


def measure_field_pairs_at_thresholds(
    predicted_instances: InstanceMasks,
    annotated_instances: InstanceMasks,
    *,
    profile: MeasurementProfile,
    pixel_size_um: float,
    sample_id: str,
    iou_thresholds: Sequence[float],
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> dict[float, FieldMeasurementErrors]:
    """Measure one field's matched pairs under each requested overlap threshold.

    Parameters
    ----------
    predicted_instances : InstanceMasks
        Predicted instances.
    annotated_instances : InstanceMasks
        Annotated instances.
    profile : MeasurementProfile
        Profile specifying path extraction and estimators.
    pixel_size_um : float
        Pixel size in micrometres.
    sample_id : str
        Field identifier.
    iou_thresholds : Sequence[float]
        Minimum qualifying IoUs, inclusive.
    columns : Sequence[str]
        Requested scalar columns.

    Returns
    -------
    dict[float, FieldMeasurementErrors]
        Paired values and counts by threshold, with a separate optimal assignment at
        each threshold.

    Notes
    -----
    At fixed calibration and profile, an object's measurement is independent
    of its match. Reuse its result across thresholds, including failure to
    trace a centerline.
    """

    predicted = predicted_instances
    annotated = annotated_instances

    # Keyed by side and label rather than by pair: an object's measurement
    # depends only on its own mask, so a label matched under both thresholds is
    # measured once. ``None`` is a real cached outcome (the object admits no
    # centerline) and is distinct from an absent key.
    measured: dict[tuple[str, int], dict[str, float] | None] = {}

    def measure(
        side: str,
        instances: InstanceMasks,
        label: int,
    ) -> dict[str, float] | None:
        key = (side, int(label))
        if key not in measured:
            measured[key] = measure_object_columns(
                instance_mask(instances, label),
                profile=profile,
                pixel_size_um=pixel_size_um,
                columns=columns,
                object_id=int(label),
            )
        return measured[key]

    results: dict[float, FieldMeasurementErrors] = {}
    for threshold in iou_thresholds:
        matching = hungarian_instance_matches(
            predicted, annotated, iou_threshold=float(threshold)
        )
        pairs: list[PairedMeasurement] = []
        unmeasurable = 0
        for predicted_label, annotated_label, _overlap in matching.pairs:
            predicted_measurements = measure("predicted", predicted, predicted_label)
            annotated_measurements = measure("annotated", annotated, annotated_label)
            if predicted_measurements is None or annotated_measurements is None:
                unmeasurable += 1
                continue
            for column in columns:
                pairs.append(
                    PairedMeasurement(
                        column=column,
                        predicted=predicted_measurements[column],
                        annotated=annotated_measurements[column],
                    )
                )
        results[float(threshold)] = FieldMeasurementErrors(
            sample_id=sample_id,
            pairs=tuple(pairs),
            unmatched_predictions=len(matching.unmatched_predictions),
            unmatched_annotations=len(matching.unmatched_annotations),
            unmeasurable_pairs=unmeasurable,
            reference_instances=matching.n_annotated,
        )
    return results


def paired_values(
    fields: Sequence[FieldMeasurementErrors],
    column: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled ``(predicted, annotated)`` vectors for one column across fields.

    Parameters
    ----------
    fields : Sequence[FieldMeasurementErrors]
        Field records for one overlap threshold.
    column : str
        Name of a measured column.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two aligned float64 vectors, excluding a pair when either value is non-finite.
        Their shared length is the denominator.
    """

    predicted: list[float] = []
    annotated: list[float] = []
    for field in fields:
        for pair in field.pairs:
            if pair.column != column:
                continue
            if not (np.isfinite(pair.predicted) and np.isfinite(pair.annotated)):
                continue
            predicted.append(pair.predicted)
            annotated.append(pair.annotated)
    return (
        np.asarray(predicted, dtype=np.float64),
        np.asarray(annotated, dtype=np.float64),
    )


def field_ledger(fields: Sequence[FieldMeasurementErrors]) -> dict[str, float]:
    """Count fields, unmatched instances and unmeasurable pairs.

    Parameters
    ----------
    fields : Sequence[FieldMeasurementErrors]
        Field records for one overlap threshold.

    Returns
    -------
    dict[str, float]
        Totals including reference-positive fields and those without paired entries.

    Notes
    -----
    ``fields_not_estimable_zero_matches`` also counts reference-positive fields whose
    matches all lack a usable centerline. Such pairs remain matched and count
    separately as ``unmeasurable_pairs``.
    """

    reference_positive = [field for field in fields if field.reference_instances > 0]
    not_estimable = [field for field in reference_positive if not field.is_estimable]
    return {
        "fields_total": float(len(fields)),
        "fields_reference_positive": float(len(reference_positive)),
        "fields_not_estimable_zero_matches": float(len(not_estimable)),
        "unmatched_annotations": float(sum(f.unmatched_annotations for f in fields)),
        "unmatched_predictions": float(sum(f.unmatched_predictions for f in fields)),
        "unmeasurable_pairs": float(sum(f.unmeasurable_pairs for f in fields)),
    }


def field_aggregated_absolute_error(
    fields: Sequence[FieldMeasurementErrors],
    column: str,
) -> tuple[float | None, int]:
    """The field-aggregated mean absolute error for one column.

    Parameters
    ----------
    fields : Sequence[FieldMeasurementErrors]
        Field records for one overlap threshold.
    column : str
        Name of a measured column.

    Returns
    -------
    tuple[float | None, int]
        Mean of field MAEs and contributing field count, or ``(None, 0)`` if no field
        contributes.

    Notes
    -----
    Each field with a finite pair contributes once, irrespective of cilium count.
    Empty fields contribute no imputed error.
    """

    per_field = [
        value
        for value in (field.mean_absolute_error(column) for field in fields)
        if value is not None
    ]
    if not per_field:
        return None, 0
    return float(np.mean(per_field)), len(per_field)


def panel_metrics(
    fields: Sequence[FieldMeasurementErrors],
    *,
    suffix: str,
    columns: Sequence[str] = PANEL_MEASUREMENT_COLUMNS,
) -> dict[str, float]:
    """Reduce one threshold's field records to the reported measurement panel.

    Parameters
    ----------
    fields : Sequence[FieldMeasurementErrors]
        Field records for one overlap threshold.
    suffix : str
        Threshold label appended to metric names.
    columns : Sequence[str]
        Requested scalar columns.

    Returns
    -------
    dict[str, float]
        Per-threshold coverage and per-column field MAE, pooled error families and
        counts of contributing fields, failed pairs and fields with only failed
        matches.

    Notes
    -----
    Without finite pairs the column retains its coverage counts but omits the error
    estimates. Relative errors exclude zero references, including a valid orientation
    of zero degrees. Non-finite relative metrics are omitted.
    """

    metrics: dict[str, float] = {}
    ledger = field_ledger(fields)
    for name, value in ledger.items():
        metrics[f"val_measure_{name}_{suffix}"] = float(value)
    for column in columns:
        point, contributing = field_aggregated_absolute_error(fields, column)
        metrics[f"val_measure_{column}_contributing_fields_{suffix}"] = float(contributing)
        metrics[f"val_measure_{column}_measurement_failed_pairs_{suffix}"] = float(
            sum(field.measurement_failed_pairs(column) for field in fields)
        )
        metrics[
            f"val_measure_{column}_fields_not_estimable_measurement_failure_{suffix}"
        ] = float(
            sum(
                field.estimand_status(column) == "not_estimable_measurement_failure"
                for field in fields
            )
        )
        if point is not None:
            metrics[f"val_measure_{column}_field_mae_{suffix}"] = float(point)
        families = error_families(fields, column)
        if families is None:
            continue
        for family, value in families.items():
            # A relative error is undefined against a reference of exactly
            # zero, and the error routine reports that as a non-number alongside a
            # relative count of zero. An orientation of 0 degrees is a real
            # measurement for an axis-aligned cilium, so this is reachable.
            # Omitting the key keeps "not defined here" spelled the same way
            # it is spelled everywhere else in this panel; letting the
            # non-number through would put `nan` in the comparison table,
            # which reads as a measurement rather than as its absence.
            if family.startswith("rel_") and not np.isfinite(value):
                continue
            metrics[f"val_measure_{column}_{family}_{suffix}"] = float(value)
    return metrics


def error_families(
    fields: Sequence[FieldMeasurementErrors],
    column: str,
) -> Mapping[str, float] | None:
    """The eight-value absolute and relative error family for one column.

    Parameters
    ----------
    fields : Sequence[FieldMeasurementErrors]
        Field records for one overlap threshold.
    column : str
        Name of a measured column.

    Returns
    -------
    Mapping[str, float] | None
        Eight error statistics and their denominators, or ``None`` without a pair
        finite on both sides.

    Raises
    ------
    ValueError
        Error arithmetic overflows.

    Notes
    -----
    Use :func:`ciliascope.numerics.verification.error_metrics.pointwise_errors` for
    absolute and relative mean magnitude, signed maximum, RMS and infinity norm.
    Relative errors exclude exactly zero annotations.
    """

    predicted, annotated = paired_values(fields, column)
    if predicted.size == 0:
        return None
    return pointwise_errors(predicted, annotated)
