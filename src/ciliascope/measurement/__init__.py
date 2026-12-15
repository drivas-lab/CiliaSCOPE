"""Per-object measurement: estimators, their execution, and the output tables.

``estimators/`` holds the per-object quantities: the built-in estimator
builders and their registration table (curvature, tangent, length, width,
mask shape, intensity, tip/base designation and orientation), centerline
extraction from a cilium mask, the anchored distribution-shape family, and the
named width and intensity summaries. Builders are registered in
:mod:`~ciliascope.measurement.registry` and executed per object by
:mod:`~ciliascope.measurement.estimator_execution`. The numbers themselves
come from :mod:`ciliascope.numerics`; the modules here marshal inputs,
record status and write rows.

One sample is measured by :mod:`~ciliascope.measurement.sample_measurement`,
which builds per-object inputs with
:mod:`~ciliascope.measurement.runtime_inputs` and writes the per-cilium,
per-nucleus, profile and per-field summary tables
(:mod:`~ciliascope.measurement.per_field_summary`,
:mod:`~ciliascope.measurement.property_summaries`).
:mod:`~ciliascope.measurement.run` drives a whole run over sample packages or
live masks, for the CLI, folder runs and the napari measure surface.

The names re-exported here are the estimator registry, the estimator
execution entry point and its errors, and the named width and intensity
summaries.
"""

from .registry import (
    EstimatorBuilder,
    build_estimator,
    clear_registry,
    iter_registered,
    register_estimator,
)
from .estimator_execution import (
    ExecutedMeasurement,
    MeasurementBootstrapError,
    MeasurementEndpointError,
    MeasurementEstimatorConfigError,
    MeasurementExecutionFailureError,
    MeasurementExecutionResult,
    MeasurementRuntimeError,
    MissingMeasurementInputError,
    UnsupportedMeasurementQuantityError,
    execute_measurements,
)
from .estimators.summary import (
    base_tip_mean_intensities_au,
    tip_to_base_ratio,
    intensity_cv,
    intensity_peak_count,
    max_width_um,
    mean_width_um,
    min_width_um,
)

__all__ = [
    "EstimatorBuilder",
    "ExecutedMeasurement",
    "MeasurementBootstrapError",
    "MeasurementEndpointError",
    "MeasurementEstimatorConfigError",
    "MeasurementExecutionResult",
    "MeasurementExecutionFailureError",
    "MeasurementRuntimeError",
    "MissingMeasurementInputError",
    "UnsupportedMeasurementQuantityError",
    "base_tip_mean_intensities_au",
    "tip_to_base_ratio",
    "build_estimator",
    "clear_registry",
    "execute_measurements",
    "intensity_cv",
    "intensity_peak_count",
    "iter_registered",
    "max_width_um",
    "mean_width_um",
    "min_width_um",
    "register_estimator",
]
