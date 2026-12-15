"""Welch tests of independent groups and their planned contrasts.

Each value represents one randomized unit. Group summaries and contrasts
carry both the analysis scale and the scale used for reporting.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
from scipy import stats

from ciliascope.analysis.clipping import CLIPPING_UNBOUNDED, is_unbounded, mean_bounds
from ciliascope.analysis.specification import (
    ConfidenceSpecification,
    EndpointAnalysisSpecification,
)
from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.contracts.validators import require_exact_keys, require_text

RateModelRoute = Literal["direct_rate", "count_model_required"]
NonIndependentDesignKind = Literal["paired", "repeated", "factorial", "clustered"]
# Every scale follows from the endpoint's canonical contract (its unit value
# scale and contrast scale), so each endpoint reports its own unit. Two
# contract scales are shown otherwise than they are analysed:
#
# * A proportion (percent ciliated) is analysed as a direct rate in [0, 1]
#   per randomized unit and shown times 100, as a percent per group and a
#   difference in percentage points per contrast.
# * A log ratio is analysed as the mean of the logs per randomized unit,
#   and a contrast of two such means is a log fold change. The kernel
#   reports both on that log scale, named so; exponentiating them into a
#   geometric mean and a fold change is a display step for the reader.
AnalysisScale = Literal[
    "micrometers", "square_micrometers", "dimensionless", "cilia_per_100_nuclei",
    "log_ratio", "arbitrary_units", "arbitrary_units_per_micrometer",
    "arbitrary_unit_micrometers", "direct_randomized_unit_rate",
]
GroupDisplayScale = Literal[
    "micrometers", "square_micrometers", "dimensionless", "cilia_per_100_nuclei",
    "log_ratio", "arbitrary_units", "arbitrary_units_per_micrometer",
    "arbitrary_unit_micrometers", "percent",
]
ContrastDisplayScale = Literal[
    "micrometers", "square_micrometers", "dimensionless", "cilia_per_100_nuclei",
    "log_fold_change", "arbitrary_units", "arbitrary_units_per_micrometer",
    "arbitrary_unit_micrometers", "percentage_points",
]


def _require_group_ids(raw_group_ids: Sequence[str]) -> tuple[str, ...]:
    group_ids = tuple(
        require_text(group_id, f"group_ids[{index}]")
        for index, group_id in enumerate(raw_group_ids)
    )
    if not group_ids:
        raise ValueError("group_ids must be non-empty")
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("group_ids must be unique")
    return group_ids


@dataclass(frozen=True)
class IndependentMultiGroupDesign:
    """Independent groups in reporting order. The Welch analysis refuses endpoints
    requiring a count model.
    """

    randomized_unit: str
    group_ids: tuple[str, ...]
    rate_model_route: RateModelRoute = "direct_rate"
    design_kind: Literal["independent_multigroup"] = field(
        init=False, default="independent_multigroup"
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "randomized_unit", require_text(self.randomized_unit, "randomized_unit")
        )
        object.__setattr__(self, "group_ids", _require_group_ids(self.group_ids))
        if self.rate_model_route not in {"direct_rate", "count_model_required"}:
            raise ValueError("rate_model_route must be 'direct_rate' or 'count_model_required'")

    def to_dict(self) -> dict[str, object]:
        """Serialize group IDs in reporting order."""
        return {
            "design_kind": self.design_kind,
            "randomized_unit": self.randomized_unit,
            "group_ids": list(self.group_ids),
            "rate_model_route": self.rate_model_route,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> IndependentMultiGroupDesign:
        """Read an independent-group design, requiring the declared rate model."""
        require_exact_keys(
            payload,
            {"design_kind", "randomized_unit", "group_ids", "rate_model_route"},
            "independent multi-group design",
        )
        if payload["design_kind"] != "independent_multigroup":
            raise ValueError("design_kind must be 'independent_multigroup'")
        group_ids = payload["group_ids"]
        if not isinstance(group_ids, (list, tuple)):
            raise TypeError("group_ids must be a list")
        return cls(
            randomized_unit=cast(str, payload["randomized_unit"]),
            group_ids=tuple(cast(Sequence[str], group_ids)),
            rate_model_route=cast(RateModelRoute, payload["rate_model_route"]),
        )


@dataclass(frozen=True)
class NonIndependentMultiGroupDesign:
    """Paired, repeated, factorial or clustered design ineligible for the
    independent-group test.
    """

    randomized_unit: str
    group_ids: tuple[str, ...]
    design_kind: NonIndependentDesignKind

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "randomized_unit", require_text(self.randomized_unit, "randomized_unit")
        )
        object.__setattr__(self, "group_ids", _require_group_ids(self.group_ids))
        if self.design_kind not in {"paired", "repeated", "factorial", "clustered"}:
            raise ValueError("unsupported nonindependent design_kind")

    def to_dict(self) -> dict[str, object]:
        """Serialize the design with group IDs in reporting order."""
        return {
            "design_kind": self.design_kind,
            "randomized_unit": self.randomized_unit,
            "group_ids": list(self.group_ids),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> NonIndependentMultiGroupDesign:
        """Read a design that requires a different test."""
        require_exact_keys(
            payload,
            {"design_kind", "randomized_unit", "group_ids"},
            "nonindependent multi-group design",
        )
        group_ids = payload["group_ids"]
        if not isinstance(group_ids, (list, tuple)):
            raise TypeError("group_ids must be a list")
        return cls(
            randomized_unit=cast(str, payload["randomized_unit"]),
            group_ids=tuple(cast(Sequence[str], group_ids)),
            design_kind=cast(NonIndependentDesignKind, payload["design_kind"]),
        )


MultiGroupDesign = IndependentMultiGroupDesign | NonIndependentMultiGroupDesign


@dataclass(frozen=True)
class PlannedContrast:
    """Linear contrast of group means in coefficient order. The kernel requires a finite
    weight for each group and zero sum within absolute tolerance 1e−12.
    """

    contrast_id: str
    coefficients: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "contrast_id", require_text(self.contrast_id, "contrast_id"))
        if not isinstance(self.coefficients, Mapping):
            raise TypeError("contrast coefficients must be a mapping")
        normalized: dict[str, float] = {}
        for raw_group_id, raw_coefficient in self.coefficients.items():
            group_id = require_text(raw_group_id, "contrast coefficient group id")
            if group_id in normalized:
                raise ValueError(f"duplicate contrast coefficient for {group_id!r}")
            if isinstance(raw_coefficient, bool) or not isinstance(raw_coefficient, (int, float)):
                raise TypeError("contrast coefficients must be real numbers")
            normalized[group_id] = float(raw_coefficient)
        object.__setattr__(self, "coefficients", MappingProxyType(normalized))

    def to_dict(self) -> dict[str, object]:
        """Serialize the contrast with its group weights."""
        return {
            "contrast_id": self.contrast_id,
            "coefficients": dict(self.coefficients),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PlannedContrast:
        """Read a named contrast and its group weights."""
        require_exact_keys(payload, {"contrast_id", "coefficients"}, "planned contrast")
        coefficients = payload["coefficients"]
        if not isinstance(coefficients, Mapping):
            raise TypeError("contrast coefficients must be a mapping")
        return cls(
            contrast_id=cast(str, payload["contrast_id"]),
            coefficients=cast(Mapping[str, float], coefficients),
        )


@dataclass(frozen=True)
class PlannedContrastFamily:
    """Bonferroni family for p-values and simultaneous intervals. The declared size
    includes withheld contrasts.
    """

    family_id: str | None
    contrasts: tuple[PlannedContrast, ...]
    declared_family_size: int
    adjustment_method: Literal["bonferroni"] = "bonferroni"

    def __post_init__(self) -> None:
        if self.family_id is not None:
            object.__setattr__(self, "family_id", require_text(self.family_id, "family_id"))
        contrasts = tuple(self.contrasts)
        if any(not isinstance(contrast, PlannedContrast) for contrast in contrasts):
            raise TypeError("contrasts must contain PlannedContrast values")
        object.__setattr__(self, "contrasts", contrasts)
        if isinstance(self.declared_family_size, bool) or not isinstance(
            self.declared_family_size, int
        ):
            raise TypeError("declared_family_size must be an integer")
        if self.declared_family_size < 0:
            raise ValueError("declared_family_size must be nonnegative")
        if self.adjustment_method != "bonferroni":
            raise ValueError("multi-group planned families require bonferroni adjustment")

    def to_dict(self) -> dict[str, object]:
        """Serialize all planned contrasts in reporting order."""
        return {
            "family_id": self.family_id,
            "contrasts": [contrast.to_dict() for contrast in self.contrasts],
            "declared_family_size": self.declared_family_size,
            "adjustment_method": self.adjustment_method,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PlannedContrastFamily:
        """Read the family and its declared size, retaining contrast order."""
        require_exact_keys(
            payload,
            {"family_id", "contrasts", "declared_family_size", "adjustment_method"},
            "planned contrast family",
        )
        contrasts = payload["contrasts"]
        if not isinstance(contrasts, (list, tuple)):
            raise TypeError("contrasts must be a list")
        parsed_contrasts: list[PlannedContrast] = []
        for index, contrast in enumerate(contrasts):
            if not isinstance(contrast, Mapping):
                raise TypeError(f"contrasts[{index}] must be a mapping")
            parsed_contrasts.append(PlannedContrast.from_dict(contrast))
        return cls(
            family_id=cast(str | None, payload["family_id"]),
            contrasts=tuple(parsed_contrasts),
            declared_family_size=cast(int, payload["declared_family_size"]),
            adjustment_method=cast(Literal["bonferroni"], payload["adjustment_method"]),
        )


@dataclass(frozen=True)
class MultiGroupAnalysisSpecification:
    """Endpoint, design, planned contrasts and family-level confidence."""

    endpoint: EndpointAnalysisSpecification
    design: MultiGroupDesign
    family: PlannedContrastFamily
    confidence: ConfidenceSpecification

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint, EndpointAnalysisSpecification):
            raise TypeError("endpoint must be an EndpointAnalysisSpecification")
        if not isinstance(
            self.design, (IndependentMultiGroupDesign, NonIndependentMultiGroupDesign)
        ):
            raise TypeError("design must be a multi-group design declaration")
        if not isinstance(self.family, PlannedContrastFamily):
            raise TypeError("family must be a PlannedContrastFamily")
        if not isinstance(self.confidence, ConfidenceSpecification):
            raise TypeError("confidence must be a ConfidenceSpecification")

    @property
    def endpoint_id(self) -> str:
        """Identifier of the endpoint measured in every group."""
        return self.endpoint.endpoint_id

    @property
    def is_direct_rate(self) -> bool:
        """Whether each randomized unit's value is a proportion in [0, 1]."""

        return self.endpoint.unit_value_scale == "proportion"

    @property
    def display_factor(self) -> float:
        """The factor from the analysis scale to the displayed one: 100 for a rate."""

        return 100.0 if self.is_direct_rate else 1.0

    @property
    def analysis_scale(self) -> AnalysisScale:
        """Scale of the randomized-unit values passed to the tests."""
        if self.is_direct_rate:
            return "direct_randomized_unit_rate"
        return cast(AnalysisScale, self.endpoint.unit_value_scale)

    @property
    def group_display_scale(self) -> GroupDisplayScale:
        """Scale of the reported means, with proportions shown as percentages."""
        if self.is_direct_rate:
            return "percent"
        return cast(GroupDisplayScale, self.endpoint.unit_value_scale)

    @property
    def contrast_display_scale(self) -> ContrastDisplayScale:
        """Scale of contrasts, with log ratios compared as log fold changes."""
        if self.endpoint.unit_value_scale == "log_ratio":
            return "log_fold_change"
        return cast(ContrastDisplayScale, self.endpoint.contrast_scale)

    def to_dict(self) -> dict[str, object]:
        """Include the three scale labels derived from the endpoint."""
        return {
            "endpoint": self.endpoint.to_dict(),
            "design": self.design.to_dict(),
            "family": self.family.to_dict(),
            "confidence": self.confidence.to_dict(),
            "analysis_scale": self.analysis_scale,
            "group_display_scale": self.group_display_scale,
            "contrast_display_scale": self.contrast_display_scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MultiGroupAnalysisSpecification:
        """Read the specification and check the saved scale labels against the endpoint."""
        require_exact_keys(
            payload,
            {
                "endpoint",
                "design",
                "family",
                "confidence",
                "analysis_scale",
                "group_display_scale",
                "contrast_display_scale",
            },
            "multi-group analysis specification",
        )
        endpoint = cast(Mapping[str, object], payload["endpoint"])
        design_payload = cast(Mapping[str, object], payload["design"])
        family = cast(Mapping[str, object], payload["family"])
        confidence = cast(Mapping[str, object], payload["confidence"])
        if design_payload.get("design_kind") == "independent_multigroup":
            design: MultiGroupDesign = IndependentMultiGroupDesign.from_dict(design_payload)
        else:
            design = NonIndependentMultiGroupDesign.from_dict(design_payload)
        result = cls(
            endpoint=EndpointAnalysisSpecification.from_dict(endpoint),
            design=design,
            family=PlannedContrastFamily.from_dict(family),
            confidence=ConfidenceSpecification.from_dict(confidence),
        )
        for field_name in (
            "analysis_scale",
            "group_display_scale",
            "contrast_display_scale",
        ):
            if payload[field_name] != getattr(result, field_name):
                raise ValueError(f"serialized {field_name} disagrees with endpoint contract")
        return result

    def fingerprint(self) -> str:
        """Return the SHA-256 digest of the canonical specification."""
        return fingerprint_payload(self.to_dict())


@dataclass(frozen=True)
class MultiGroupEstimate:
    """Empty groups have no mean and singletons have no sample variance. Mean unit
    bounds describe censoring on the analysis scale, separately from sampling error.
    Infinite bounds are allowed, NaN is invalid.
    """
    group_id: str
    randomized_unit_count: int
    mean: float | None
    variance: float | None
    display_mean: float | None
    display_scale: GroupDisplayScale
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None


@dataclass(frozen=True)
class WelchOmnibusResult:
    """Welch’s one-way test of equal group means."""
    statistic: float
    df_num: float
    df_den: float
    p_value: float
    method: str = "scipy.stats.f_oneway(equal_var=False)"

    @property
    def status(self) -> Literal["inferential"]:
        return "inferential"


@dataclass(frozen=True)
class DescriptiveOmnibusResult:
    """Reason for withholding the omnibus test."""
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"


MultiGroupOmnibusOutcome = WelchOmnibusResult | DescriptiveOmnibusResult


@dataclass(frozen=True)
class PlannedContrastResult:
    """Two-sided Welch–Satterthwaite contrast with Bonferroni adjustment. Clipping
    bounds stay on the analysis scale, separate from the simultaneous interval.
    """
    contrast_id: str
    coefficients: Mapping[str, float]
    estimate: float
    standard_error: float
    statistic: float
    degrees_of_freedom: float
    p_value: float
    adjusted_p_value: float
    simultaneous_interval: tuple[float, float]
    display_estimate: float
    display_standard_error: float
    display_interval: tuple[float, float]
    display_scale: ContrastDisplayScale
    method: str = "Welch-Satterthwaite contrast with Bonferroni family"
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["inferential"]:
        return "inferential"


@dataclass(frozen=True)
class DescriptiveContrastResult:
    """Point estimate and reason for withholding inference. Clipping bounds stay on the
    analysis scale.
    """
    contrast_id: str
    coefficients: Mapping[str, float]
    estimate: float
    display_estimate: float
    display_scale: ContrastDisplayScale
    reason_code: str
    detail: str
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"


MultiGroupContrastOutcome = PlannedContrastResult | DescriptiveContrastResult


@dataclass(frozen=True)
class MultiGroupAnalysisResult:
    """Group estimates and contrasts in their respective declared orders."""
    specification: MultiGroupAnalysisSpecification
    groups: tuple[MultiGroupEstimate, ...]
    omnibus: MultiGroupOmnibusOutcome
    contrasts: tuple[MultiGroupContrastOutcome, ...]

    @property
    def status(self) -> Literal["complete"]:
        return "complete"


@dataclass(frozen=True)
class MultiGroupDescriptiveOnlyResult:
    """Group summaries and the reason the data cannot support inference."""
    specification: MultiGroupAnalysisSpecification
    groups: tuple[MultiGroupEstimate, ...]
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"


@dataclass(frozen=True)
class MultiGroupRefusedResult:
    """Design or planned family incompatible with the independent-group procedure."""
    specification: MultiGroupAnalysisSpecification
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["refused"]:
        return "refused"


@dataclass(frozen=True)
class MultiGroupInvalidResult:
    """Invalid group observations or clipping bounds."""
    specification: MultiGroupAnalysisSpecification
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["invalid"]:
        return "invalid"


MultiGroupResult = (
    MultiGroupAnalysisResult
    | MultiGroupDescriptiveOnlyResult
    | MultiGroupRefusedResult
    | MultiGroupInvalidResult
)


def _validate_family(
    specification: MultiGroupAnalysisSpecification,
) -> tuple[bool, str]:
    family = specification.family
    if family.family_id is None:
        if family.contrasts or family.declared_family_size != 0:
            return False, "an unnamed family must contain no contrasts"
        return True, ""
    if not family.contrasts:
        return False, "at least one planned contrast is required"
    if family.declared_family_size != len(family.contrasts):
        return False, "declared_family_size must equal the number of contrasts"
    contrast_ids = tuple(contrast.contrast_id for contrast in family.contrasts)
    if len(contrast_ids) != len(set(contrast_ids)):
        return False, "contrast ids must be unique"
    expected_groups = set(specification.design.group_ids)
    for contrast in family.contrasts:
        if set(contrast.coefficients) != expected_groups:
            return False, f"contrast {contrast.contrast_id!r} must key every declared group"
        coefficients = tuple(contrast.coefficients.values())
        if any(not math.isfinite(value) for value in coefficients):
            return False, f"contrast {contrast.contrast_id!r} has a non-finite coefficient"
        if not math.isclose(sum(coefficients), 0.0, rel_tol=0.0, abs_tol=1e-12):
            return False, f"contrast {contrast.contrast_id!r} coefficients must sum to zero"
    return True, ""


def _parse_groups(
    specification: MultiGroupAnalysisSpecification,
    groups: Mapping[str, Sequence[float]],
) -> tuple[tuple[np.ndarray, ...] | None, str]:
    expected = set(specification.design.group_ids)
    if set(groups) != expected:
        return None, "groups must exactly match the declared group ids"
    parsed: list[np.ndarray] = []
    for group_id in specification.design.group_ids:
        try:
            values = np.asarray(tuple(groups[group_id]), dtype=np.float64)
        except (TypeError, ValueError):
            return None, f"group {group_id!r} contains a non-numeric value"
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            return None, f"group {group_id!r} must contain finite scalar values"
        if specification.is_direct_rate and np.any(
            (values < 0.0) | (values > 1.0)
        ):
            return None, "direct randomized-unit rates must lie in [0, 1]"
        parsed.append(values)
    return tuple(parsed), ""


def _parse_clipping_bounds(
    specification: MultiGroupAnalysisSpecification,
    groups: tuple[np.ndarray, ...],
    clipping_bounds: Mapping[str, Sequence[tuple[float, float]]],
) -> tuple[dict[str, tuple[float, float]] | None, str]:
    """Each group's mean clipping bounds, or a reason the bounds are malformed."""

    if set(clipping_bounds) != set(specification.design.group_ids):
        return None, "clipping bounds must key exactly the declared group ids"
    by_group: dict[str, tuple[float, float]] = {}
    for group_id, values in zip(specification.design.group_ids, groups):
        pairs = tuple(clipping_bounds[group_id])
        if len(pairs) != values.size:
            return None, f"group {group_id!r} needs one pair of clipping bounds per value"
        for (low, high), value in zip(pairs, values):
            if math.isnan(low) or math.isnan(high) or not low <= value <= high:
                return None, f"group {group_id!r} has clipping bounds that exclude its value"
        if pairs:
            by_group[group_id] = cast(tuple[float, float], mean_bounds(pairs))
    return by_group, ""


def _group_estimates(
    specification: MultiGroupAnalysisSpecification,
    groups: tuple[np.ndarray, ...],
    clipping: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[MultiGroupEstimate, ...]:
    factor = specification.display_factor
    estimates = []
    for group_id, values in zip(specification.design.group_ids, groups):
        bounds = None if clipping is None else clipping.get(group_id)
        estimates.append(
            MultiGroupEstimate(
                group_id=group_id,
                randomized_unit_count=int(values.size),
                mean=None if values.size == 0 else float(np.mean(values)),
                variance=None if values.size < 2 else float(np.var(values, ddof=1)),
                display_mean=(None if values.size == 0 else float(np.mean(values)) * factor),
                display_scale=specification.group_display_scale,
                clipping_bound_low=None if bounds is None else bounds[0],
                clipping_bound_high=None if bounds is None else bounds[1],
            )
        )
    return tuple(estimates)


def contrast_clipping_bounds(
    coefficients: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    """Propagate group mean bounds in coefficient order. Negative weights swap
    endpoints. Zero weights contribute nothing even for infinite bounds, but still
    require a group entry.
    """

    low = 0.0
    high = 0.0
    for group_id, coefficient in coefficients.items():
        group_low, group_high = bounds[group_id]
        if coefficient > 0.0:
            low += coefficient * group_low
            high += coefficient * group_high
        elif coefficient < 0.0:
            low += coefficient * group_high
            high += coefficient * group_low
    return low, high


def _welch_denominator_degrees_of_freedom(
    groups: tuple[np.ndarray, ...], variances: tuple[float, ...]
) -> float:
    weights = np.asarray(
        [values.size / variance for values, variance in zip(groups, variances)],
        dtype=np.float64,
    )
    normalized = weights / float(np.sum(weights))
    correction = sum(
        ((1.0 - float(weight)) ** 2) / (values.size - 1)
        for weight, values in zip(normalized, groups)
    ) / (len(groups) ** 2 - 1)
    return 1.0 / (3.0 * correction)


def run_multigroup_kernel(
    specification: MultiGroupAnalysisSpecification,
    groups: Mapping[str, Sequence[float]],
    clipping_bounds: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> MultiGroupResult:
    """Run Welch’s one-way test and planned contrasts on independent randomized units.
    Supply one finite vector per declared group and, for censored data, an enclosing
    interval per observation in the same order. Direct rates lie in [0, 1].

    Fewer than three groups, fewer than two units in any group or all identical
    values give descriptive results only. Zero group variance or unbounded clipping
    can rule out the omnibus test while leaving individual contrasts estimable. Both
    p-values and simultaneous intervals use the full planned Bonferroni family.
    """

    if not isinstance(specification, MultiGroupAnalysisSpecification):
        raise TypeError("specification must be a MultiGroupAnalysisSpecification")
    if isinstance(specification.design, NonIndependentMultiGroupDesign):
        return MultiGroupRefusedResult(
            specification,
            "nonindependent_design",
            f"{specification.design.design_kind} designs require a different model",
        )
    if specification.design.rate_model_route == "count_model_required":
        return MultiGroupRefusedResult(
            specification,
            "count_model_required",
            "the declared design requires a count-aware model",
        )
    family_valid, family_detail = _validate_family(specification)
    if not family_valid:
        return MultiGroupRefusedResult(specification, "malformed_family", family_detail)
    parsed, parse_detail = _parse_groups(specification, groups)
    if parsed is None:
        return MultiGroupInvalidResult(specification, "invalid_input", parse_detail)
    clipping: dict[str, tuple[float, float]] | None = None
    if clipping_bounds is not None:
        clipping, clipping_detail = _parse_clipping_bounds(specification, parsed, clipping_bounds)
        if clipping is None:
            return MultiGroupInvalidResult(specification, "invalid_input", clipping_detail)
    estimates = _group_estimates(specification, parsed, clipping)
    if len(specification.design.group_ids) < 3:
        return MultiGroupDescriptiveOnlyResult(
            specification,
            estimates,
            "unsupported_group_count",
            "multi-group inference requires at least three groups",
        )
    if any(values.size < 2 for values in parsed):
        return MultiGroupDescriptiveOnlyResult(
            specification,
            estimates,
            "insufficient_units",
            "every group requires at least two randomized units",
        )
    all_values = np.concatenate(parsed)
    if np.all(all_values == all_values[0]):
        return MultiGroupDescriptiveOnlyResult(
            specification,
            estimates,
            "all_ties",
            "all randomized-unit endpoint values are identical",
        )

    variances = tuple(group.variance for group in estimates)
    if any(variance is None for variance in variances):
        raise RuntimeError("inferential multi-group estimates require variances")
    numeric_variances = cast(tuple[float, ...], variances)
    unbounded_groups = tuple(
        group.group_id
        for group in estimates
        if is_unbounded(group.clipping_bound_low, group.clipping_bound_high)
    )
    if any(variance == 0.0 for variance in numeric_variances):
        omnibus: MultiGroupOmnibusOutcome = DescriptiveOmnibusResult(
            "zero_variance_group",
            "Welch omnibus requires positive variance in every group",
        )
    elif unbounded_groups:
        omnibus = DescriptiveOmnibusResult(
            CLIPPING_UNBOUNDED,
            "clipping leaves the mean of "
            + ", ".join(repr(group_id) for group_id in unbounded_groups)
            + " without a bound",
        )
    else:
        scipy_result = stats.f_oneway(*parsed, equal_var=False)
        omnibus = WelchOmnibusResult(
            statistic=float(scipy_result.statistic),
            df_num=float(len(parsed) - 1),
            df_den=_welch_denominator_degrees_of_freedom(parsed, numeric_variances),
            p_value=float(scipy_result.pvalue),
        )

    means = {group.group_id: cast(float, group.mean) for group in estimates}
    variances_by_group = {group.group_id: cast(float, group.variance) for group in estimates}
    sizes = {
        group_id: int(values.size)
        for group_id, values in zip(specification.design.group_ids, parsed)
    }
    factor = specification.display_factor
    family_size = specification.family.declared_family_size
    alpha = 1.0 - specification.confidence.level
    contrast_results: list[MultiGroupContrastOutcome] = []
    for contrast in specification.family.contrasts:
        estimate = sum(
            coefficient * means[group_id] for group_id, coefficient in contrast.coefficients.items()
        )
        components = {
            group_id: coefficient**2 * variances_by_group[group_id] / sizes[group_id]
            for group_id, coefficient in contrast.coefficients.items()
        }
        contrast_variance = sum(components.values())
        bounds = (
            None if clipping is None else contrast_clipping_bounds(contrast.coefficients, clipping)
        )
        bound_fields = (
            {}
            if bounds is None
            else {"clipping_bound_low": bounds[0], "clipping_bound_high": bounds[1]}
        )
        if contrast_variance <= 0.0:
            contrast_results.append(
                DescriptiveContrastResult(
                    contrast_id=contrast.contrast_id,
                    coefficients=contrast.coefficients,
                    estimate=estimate,
                    display_estimate=estimate * factor,
                    display_scale=specification.contrast_display_scale,
                    reason_code="zero_contrast_variance",
                    detail="planned contrast standard error is zero",
                    **bound_fields,
                )
            )
            continue
        if bounds is not None and is_unbounded(*bounds):
            contrast_results.append(
                DescriptiveContrastResult(
                    contrast_id=contrast.contrast_id,
                    coefficients=contrast.coefficients,
                    estimate=estimate,
                    display_estimate=estimate * factor,
                    display_scale=specification.contrast_display_scale,
                    reason_code=CLIPPING_UNBOUNDED,
                    detail="clipping leaves the contrast without a bound",
                    **bound_fields,
                )
            )
            continue
        standard_error = math.sqrt(contrast_variance)
        denominator = sum(
            component**2 / (sizes[group_id] - 1) for group_id, component in components.items()
        )
        degrees_of_freedom = contrast_variance**2 / denominator
        statistic = estimate / standard_error
        p_value = float(2.0 * stats.t.sf(abs(statistic), degrees_of_freedom))
        adjusted_p_value = min(1.0, family_size * p_value)
        critical = float(stats.t.ppf(1.0 - alpha / (2.0 * family_size), degrees_of_freedom))
        interval = (
            estimate - critical * standard_error,
            estimate + critical * standard_error,
        )
        contrast_results.append(
            PlannedContrastResult(
                contrast_id=contrast.contrast_id,
                coefficients=contrast.coefficients,
                estimate=estimate,
                standard_error=standard_error,
                statistic=statistic,
                degrees_of_freedom=degrees_of_freedom,
                p_value=p_value,
                adjusted_p_value=adjusted_p_value,
                simultaneous_interval=interval,
                display_estimate=estimate * factor,
                display_standard_error=standard_error * factor,
                display_interval=(interval[0] * factor, interval[1] * factor),
                display_scale=specification.contrast_display_scale,
                **bound_fields,
            )
        )
    return MultiGroupAnalysisResult(
        specification=specification,
        groups=estimates,
        omnibus=omnibus,
        contrasts=tuple(contrast_results),
    )


__all__ = [
    "DescriptiveContrastResult",
    "DescriptiveOmnibusResult",
    "IndependentMultiGroupDesign",
    "MultiGroupAnalysisResult",
    "MultiGroupAnalysisSpecification",
    "MultiGroupDescriptiveOnlyResult",
    "MultiGroupEstimate",
    "MultiGroupInvalidResult",
    "MultiGroupRefusedResult",
    "MultiGroupResult",
    "NonIndependentMultiGroupDesign",
    "PlannedContrast",
    "PlannedContrastFamily",
    "PlannedContrastResult",
    "WelchOmnibusResult",
    "contrast_clipping_bounds",
    "run_multigroup_kernel",
]
