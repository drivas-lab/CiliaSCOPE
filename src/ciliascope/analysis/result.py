"""Typed outcomes from the canonical cohort-analysis service.

A comparison member ends in exactly one of four states, :data:`CanonicalResult`:
inferential (a test was run), descriptive only (estimates without a test),
refused (the design needs another model), or invalid (the input cannot
support a result). Each state validates its own invariants on construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    CanonicalEndpointId,
    is_canonical_endpoint,
)
from ciliascope.contracts.analysis_endpoints import CILIUM_LENGTH_ENDPOINT_IDS
from ciliascope.contracts.validators import (
    require_finite_float,
    require_non_negative_int,
    require_text,
)


@dataclass(frozen=True)
class RandomizedUnitSummary:
    """One randomized unit. Store percent_ciliated as a fraction and
    cilia_per_100_nuclei per hundred. Intensity bounds use medians with censored
    values moved to the relevant infinity. Count each affected cilium once.
    """

    endpoint_id: CanonicalEndpointId
    randomized_unit_id: str
    condition: str
    value: float
    source_row_count: int
    eligible_observation_count: int
    ciliated_nuclei: int | None = None
    eligible_nuclei: int | None = None
    total_cilia: int | None = None
    total_nuclei: int | None = None
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None
    right_censored_cilia: int | None = None
    left_censored_cilia: int | None = None
    censored_cilia: int | None = None

    def __post_init__(self) -> None:
        endpoint_id = require_text(self.endpoint_id, "endpoint_id")
        if not is_canonical_endpoint(endpoint_id):
            raise ValueError(f"unknown canonical endpoint {endpoint_id!r}")
        for name in ("randomized_unit_id", "condition"):
            object.__setattr__(self, name, require_text(getattr(self, name), name))
        value = require_finite_float(self.value, "value")
        source_rows = require_non_negative_int(self.source_row_count, "source_row_count")
        eligible = require_non_negative_int(
            self.eligible_observation_count,
            "eligible_observation_count",
        )
        if source_rows == 0:
            raise ValueError("source_row_count must be positive for a unit summary")
        if eligible == 0:
            raise ValueError("eligible_observation_count must be positive for a unit summary")
        if endpoint_id in CILIUM_LENGTH_ENDPOINT_IDS:
            if value <= 0.0:
                raise ValueError("length unit value must be strictly positive")
            if self.ciliated_nuclei is not None or self.eligible_nuclei is not None:
                raise ValueError("length unit summaries do not carry nucleus counts")
            if eligible > source_rows:
                raise ValueError("eligible length observations cannot exceed source rows")
        elif endpoint_id == "percent_ciliated":
            if self.ciliated_nuclei is None or self.eligible_nuclei is None:
                raise ValueError("percent unit summaries require both nucleus counts")
            ciliated = require_non_negative_int(
                self.ciliated_nuclei,
                "ciliated_nuclei",
            )
            denominator = require_non_negative_int(
                self.eligible_nuclei,
                "eligible_nuclei",
            )
            if denominator == 0:
                raise ValueError("eligible_nuclei must be positive for a percent summary")
            if ciliated > denominator:
                raise ValueError("ciliated_nuclei cannot exceed eligible_nuclei")
            if eligible != denominator:
                raise ValueError(
                    "eligible_observation_count must equal eligible_nuclei for percent ciliation"
                )
            if value != ciliated / denominator:
                raise ValueError("percent unit value must equal ciliated_nuclei / eligible_nuclei")
        elif endpoint_id == "cilia_per_100_nuclei":
            total_cilia = require_non_negative_int(self.total_cilia, "total_cilia")
            total_nuclei = require_non_negative_int(self.total_nuclei, "total_nuclei")
            if total_nuclei == 0 or value != 100 * total_cilia / total_nuclei:
                raise ValueError("burden unit value must equal 100 * total_cilia / total_nuclei")
        elif self.ciliated_nuclei is not None or self.eligible_nuclei is not None:
            raise ValueError("morphology unit summaries do not carry ciliation counts")
        object.__setattr__(self, "value", value)
        self._validate_clipping(value, eligible)

    def _validate_clipping(self, value: float, eligible: int) -> None:
        clipping = (
            self.clipping_bound_low,
            self.clipping_bound_high,
            self.right_censored_cilia,
            self.left_censored_cilia,
            self.censored_cilia,
        )
        if all(item is None for item in clipping):
            return
        if any(item is None for item in clipping):
            raise ValueError("clipping bounds and censored counts are set together or not at all")
        low, high = validate_clipping_bounds(
            self.clipping_bound_low, self.clipping_bound_high, value, "unit value"
        )
        counts = {}
        for name in ("right_censored_cilia", "left_censored_cilia", "censored_cilia"):
            count = require_non_negative_int(getattr(self, name), name)
            if count > eligible:
                raise ValueError(f"{name} cannot exceed eligible_observation_count")
            counts[name] = count
        right, left = counts["right_censored_cilia"], counts["left_censored_cilia"]
        if not max(right, left) <= counts["censored_cilia"] <= right + left:
            raise ValueError(
                "censored_cilia must lie between the larger one-sided count and their sum"
            )
        object.__setattr__(self, "clipping_bound_low", low)
        object.__setattr__(self, "clipping_bound_high", high)


def validate_clipping_bounds(
    low: object, high: object, value: float, what: str
) -> tuple[float, float]:
    """Check that ``low <= value <= high``, either bound possibly infinite on its own side.

    Parameters
    ----------
    low, high : object
        The bounds; converted with ``float``.
    value : float
        The value they must enclose.
    what : str
        Names the value in the error message.

    Returns
    -------
    tuple[float, float]
        ``(low, high)`` as floats.

    Raises
    ------
    TypeError
        If a bound is a boolean.
    ValueError
        If a bound is NaN, ``low`` is ``+inf`` or ``high`` is ``-inf``, or the
        bounds do not enclose ``value``. ``float`` refusals of a non-numeric
        bound propagate.
    """

    if isinstance(low, bool) or isinstance(high, bool):
        raise TypeError("clipping bounds must be real numbers")
    low = float(low)  # type: ignore[arg-type]
    high = float(high)  # type: ignore[arg-type]
    if math.isnan(low) or math.isnan(high) or low == math.inf or high == -math.inf:
        raise ValueError("a clipping bound can be infinite only on its own side")
    if not low <= value <= high:
        raise ValueError(f"clipping bounds must enclose the {what}")
    return low, high


@dataclass(frozen=True)
class UnavailableRandomizedUnit:
    """One declared unit without a defensible endpoint value.

    Attributes
    ----------
    endpoint_id : CanonicalEndpointId
        A canonical endpoint.
    randomized_unit_id : str
        The unit.
    condition : str
        The unit's condition.
    source_row_count : int
        Source rows belonging to the unit; may be zero.
    reason_code : str
        Why no value exists (for example ``length_endpoint_unavailable``,
        ``percent_endpoint_unverifiable``).
    """

    endpoint_id: CanonicalEndpointId
    randomized_unit_id: str
    condition: str
    source_row_count: int
    reason_code: str

    def __post_init__(self) -> None:
        endpoint_id = require_text(self.endpoint_id, "endpoint_id")
        if not is_canonical_endpoint(endpoint_id):
            raise ValueError(f"unknown canonical endpoint {endpoint_id!r}")
        for name in ("randomized_unit_id", "condition", "reason_code"):
            object.__setattr__(self, name, require_text(getattr(self, name), name))
        require_non_negative_int(self.source_row_count, "source_row_count")


@dataclass(frozen=True)
class AnalysisResultContext:
    """The immutable specification and evidence shared by every result state.

    Attributes
    ----------
    specification : CanonicalAnalysisSpecification
        The analysis.
    member_id : str
        The family member this result belongs to.
    unit_summaries : tuple[RandomizedUnitSummary, ...]
        The member's unit values; each of the member's endpoint, in one of
        the two compared conditions, and unique per ``(condition, unit)``.
    source_package_ids : tuple[str, ...]
        Non-empty, unique sample ids the comparison drew on.
    unavailable_units : tuple[UnavailableRandomizedUnit, ...]
        Units without a value, under the same rules; no unit is both
        available and unavailable.

    Raises
    ------
    TypeError
        If a field holds the wrong type.
    ValueError
        If any rule above is broken or ``member_id`` is not declared.
    """

    specification: CanonicalAnalysisSpecification
    member_id: str
    unit_summaries: tuple[RandomizedUnitSummary, ...]
    source_package_ids: tuple[str, ...]
    unavailable_units: tuple[UnavailableRandomizedUnit, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.specification, CanonicalAnalysisSpecification):
            raise TypeError("specification must be a CanonicalAnalysisSpecification")
        member_id = require_text(self.member_id, "member_id")
        member = self.specification.family.require_member(member_id)
        units = tuple(self.unit_summaries)
        if any(not isinstance(unit, RandomizedUnitSummary) for unit in units):
            raise TypeError("unit_summaries must contain RandomizedUnitSummary values")
        expected_conditions = {
            self.specification.design.reference_condition,
            self.specification.design.condition,
        }
        seen_units: set[tuple[str, str]] = set()
        for unit in units:
            if unit.endpoint_id != member.endpoint_id:
                raise ValueError("unit summary endpoint does not match the comparison member")
            if unit.condition not in expected_conditions:
                raise ValueError("unit summary condition is outside the declared two-group design")
            identity = (unit.condition, unit.randomized_unit_id)
            if identity in seen_units:
                raise ValueError(f"duplicate randomized unit summary: {identity!r}")
            seen_units.add(identity)
        unavailable = tuple(self.unavailable_units)
        if any(not isinstance(unit, UnavailableRandomizedUnit) for unit in unavailable):
            raise TypeError("unavailable_units must contain UnavailableRandomizedUnit values")
        seen_unavailable: set[tuple[str, str]] = set()
        for unit in unavailable:
            if unit.endpoint_id != member.endpoint_id:
                raise ValueError("unavailable unit endpoint does not match the comparison member")
            if unit.condition not in expected_conditions:
                raise ValueError(
                    "unavailable unit condition is outside the declared two-group design"
                )
            identity = (unit.condition, unit.randomized_unit_id)
            if identity in seen_units:
                raise ValueError(
                    f"randomized unit cannot be both available and unavailable: {identity!r}"
                )
            if identity in seen_unavailable:
                raise ValueError(f"duplicate unavailable randomized unit: {identity!r}")
            seen_unavailable.add(identity)
        packages = tuple(
            require_text(package_id, f"source_package_ids[{index}]")
            for index, package_id in enumerate(self.source_package_ids)
        )
        if not packages:
            raise ValueError("source_package_ids must be non-empty")
        if len(packages) != len(set(packages)):
            raise ValueError("source_package_ids must not contain duplicates")
        object.__setattr__(self, "member_id", member_id)
        object.__setattr__(self, "unit_summaries", units)
        object.__setattr__(self, "source_package_ids", packages)
        object.__setattr__(self, "unavailable_units", unavailable)

    @property
    def family_size(self) -> int:
        return self.specification.family_size

    @property
    def endpoint_id(self) -> CanonicalEndpointId:
        return self.specification.family.require_member(self.member_id).endpoint_id


@dataclass(frozen=True)
class GroupEstimate:
    """One condition's mean over its randomized units, each weighted equally.

    Attributes
    ----------
    condition : str
        The condition.
    mean : float
        Finite mean of the unit values, on the contrast's value scale.
    randomized_unit_count : int
        Positive number of units.
    clipping_bound_low, clipping_bound_high : float or None
        For a detector-unit intensity, the mean of the units' lower and of
        their upper clipping bounds; set together or not at all, enclosing
        ``mean``.
    """

    condition: str
    mean: float
    randomized_unit_count: int
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "condition", require_text(self.condition, "condition"))
        object.__setattr__(self, "mean", require_finite_float(self.mean, "mean"))
        count = require_non_negative_int(
            self.randomized_unit_count,
            "randomized_unit_count",
        )
        if count == 0:
            raise ValueError("randomized_unit_count must be positive")
        _set_clipping_bounds(self, self.mean, "group mean")


def _set_clipping_bounds(carrier: object, value: float, what: str) -> None:
    low = getattr(carrier, "clipping_bound_low")
    high = getattr(carrier, "clipping_bound_high")
    if low is None and high is None:
        return
    if low is None or high is None:
        raise ValueError("clipping bounds are set together or not at all")
    low, high = validate_clipping_bounds(low, high, value, what)
    object.__setattr__(carrier, "clipping_bound_low", low)
    object.__setattr__(carrier, "clipping_bound_high", high)


@dataclass(frozen=True)
class EffectSizeEstimate:
    """A standardized mean difference of condition against reference.

    No interval method is accepted for it, so ``interval`` is always
    ``None``.

    Attributes
    ----------
    hedges_g : float
        Hedges' g: Cohen's d times the exact gamma small-sample correction
        (:func:`ciliascope.analysis.statistics.effect_sizes.hedges_g`).
    cohens_d : float
        Condition mean minus reference mean, over the pooled standard
        deviation.
    pooled_standard_deviation : float
        Square root of the ``n - 2`` degrees-of-freedom pooled sample
        variance of the unit values.
    n_reference, n_condition : int
        Units in each group.
    interval : None
        Always ``None``.
    """

    hedges_g: float
    cohens_d: float
    pooled_standard_deviation: float
    n_reference: int
    n_condition: int
    interval: None = None


def _validate_groups(
    context: AnalysisResultContext,
    groups: tuple[GroupEstimate, ...],
) -> tuple[GroupEstimate, GroupEstimate]:
    groups = tuple(groups)
    if len(groups) != 2 or any(not isinstance(group, GroupEstimate) for group in groups):
        raise ValueError("two-group result requires exactly two GroupEstimate values")
    expected = (
        context.specification.design.reference_condition,
        context.specification.design.condition,
    )
    if tuple(group.condition for group in groups) != expected:
        raise ValueError("group estimates must be ordered reference then condition")
    return groups[0], groups[1]


def _require_reason(reason_code: str, detail: str) -> tuple[str, str]:
    return require_text(reason_code, "reason_code"), require_text(detail, "detail")


def canonical_method_label(specification: CanonicalAnalysisSpecification) -> str:
    """Describe the predeclared analysis method for every typed outcome.

    Parameters
    ----------
    specification : CanonicalAnalysisSpecification
        The analysis.

    Returns
    -------
    str
        The method label naming the Welch-Satterthwaite contrast, the
        adjustment method and the family size.

    Raises
    ------
    TypeError
        If ``specification`` is not a ``CanonicalAnalysisSpecification``.
    """

    if not isinstance(specification, CanonicalAnalysisSpecification):
        raise TypeError("specification must be a CanonicalAnalysisSpecification")
    return (
        "Welch-Satterthwaite randomized-unit contrast; "
        f"{specification.family.adjustment_method} correction over "
        f"{specification.family_size} predeclared member(s)"
    )


@dataclass(frozen=True)
class InferentialResult:
    """Welch comparison in reference, condition order. The estimate is condition minus
    reference. Detector clipping gives separate finite bounds on that difference.
    Unbounded contrasts are withheld.
    """

    context: AnalysisResultContext
    groups: tuple[GroupEstimate, GroupEstimate]
    estimate: float
    standard_error: float
    statistic: float
    degrees_of_freedom: float
    p_value: float
    adjusted_p_value: float
    confidence_interval: tuple[float, float]
    method: str
    effect_size: EffectSizeEstimate | None = None
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["inferential"]:
        return "inferential"

    def __post_init__(self) -> None:
        if not isinstance(self.context, AnalysisResultContext):
            raise TypeError("context must be an AnalysisResultContext")
        reference, condition = _validate_groups(self.context, self.groups)
        object.__setattr__(self, "groups", (reference, condition))
        estimate = require_finite_float(self.estimate, "estimate")
        if estimate != condition.mean - reference.mean:
            raise ValueError("estimate must equal condition mean minus reference mean")
        standard_error = require_finite_float(self.standard_error, "standard_error")
        if standard_error <= 0.0:
            raise ValueError("standard_error must be positive")
        require_finite_float(self.statistic, "statistic")
        degrees = require_finite_float(self.degrees_of_freedom, "degrees_of_freedom")
        if degrees <= 0.0:
            raise ValueError("degrees_of_freedom must be positive")
        p_value = require_finite_float(self.p_value, "p_value")
        adjusted = require_finite_float(self.adjusted_p_value, "adjusted_p_value")
        if not 0.0 <= p_value <= 1.0 or not 0.0 <= adjusted <= 1.0:
            raise ValueError("p-values must lie in [0, 1]")
        if adjusted < p_value:
            raise ValueError("adjusted_p_value cannot be smaller than p_value")
        if len(self.confidence_interval) != 2:
            raise ValueError("confidence_interval must contain two bounds")
        low = require_finite_float(self.confidence_interval[0], "confidence_interval low")
        high = require_finite_float(self.confidence_interval[1], "confidence_interval high")
        if low > estimate or estimate > high:
            raise ValueError("confidence_interval must contain the estimate")
        object.__setattr__(self, "estimate", estimate)
        object.__setattr__(self, "standard_error", standard_error)
        object.__setattr__(self, "degrees_of_freedom", degrees)
        object.__setattr__(self, "p_value", p_value)
        object.__setattr__(self, "adjusted_p_value", adjusted)
        object.__setattr__(self, "confidence_interval", (low, high))
        object.__setattr__(self, "method", require_text(self.method, "method"))
        _set_clipping_bounds(self, estimate, "estimate")
        if self.clipping_bound_low is not None and (
            math.isinf(self.clipping_bound_low) or math.isinf(self.clipping_bound_high)
        ):
            raise ValueError("an unbounded difference is not tested")


@dataclass(frozen=True)
class DescriptiveOnlyResult:
    """Finite group estimates without an inferential claim.

    Attributes
    ----------
    context : AnalysisResultContext
        Specification, member and evidence.
    groups : tuple[GroupEstimate, GroupEstimate]
        Reference group, then the compared condition.
    estimate : float
        Exactly the condition mean minus the reference mean.
    reason_code, detail : str
        Why no test was reported.
    clipping_bound_low, clipping_bound_high : float or None
        For a detector-unit intensity, the least and the most the difference
        could be were no pixel clipped (``-inf`` / ``inf`` when unbounded);
        not confidence limits.
    """

    context: AnalysisResultContext
    groups: tuple[GroupEstimate, GroupEstimate]
    estimate: float
    reason_code: str
    detail: str
    clipping_bound_low: float | None = None
    clipping_bound_high: float | None = None

    @property
    def status(self) -> Literal["descriptive_only"]:
        return "descriptive_only"

    @property
    def method(self) -> str:
        return canonical_method_label(self.context.specification)

    def __post_init__(self) -> None:
        if not isinstance(self.context, AnalysisResultContext):
            raise TypeError("context must be an AnalysisResultContext")
        reference, condition = _validate_groups(self.context, self.groups)
        object.__setattr__(self, "groups", (reference, condition))
        estimate = require_finite_float(self.estimate, "estimate")
        if estimate != condition.mean - reference.mean:
            raise ValueError("estimate must equal condition mean minus reference mean")
        reason, detail = _require_reason(self.reason_code, self.detail)
        object.__setattr__(self, "estimate", estimate)
        object.__setattr__(self, "reason_code", reason)
        object.__setattr__(self, "detail", detail)
        _set_clipping_bounds(self, estimate, "estimate")


@dataclass(frozen=True)
class RefusedResult:
    """A declared design that requires a different model.

    Attributes
    ----------
    context : AnalysisResultContext
        Analysis specification and family member.
    reason_code : str
        Machine-readable reason.
    detail : str
        Explanation for the reader.

    Raises
    ------
    TypeError
        If the context has the wrong type or either reason field is not text.
    ValueError
        If either reason field is blank.
    """

    context: AnalysisResultContext
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["refused"]:
        return "refused"

    @property
    def method(self) -> str:
        return canonical_method_label(self.context.specification)

    def __post_init__(self) -> None:
        if not isinstance(self.context, AnalysisResultContext):
            raise TypeError("context must be an AnalysisResultContext")
        reason, detail = _require_reason(self.reason_code, self.detail)
        object.__setattr__(self, "reason_code", reason)
        object.__setattr__(self, "detail", detail)


@dataclass(frozen=True)
class InvalidResult:
    """Malformed input that cannot support a scientific result.

    Attributes
    ----------
    context : AnalysisResultContext
        Analysis specification and family member.
    reason_code : str
        Machine-readable reason.
    detail : str
        Explanation for the reader.

    Raises
    ------
    TypeError
        If the context has the wrong type or either reason field is not text.
    ValueError
        If either reason field is blank.
    """

    context: AnalysisResultContext
    reason_code: str
    detail: str

    @property
    def status(self) -> Literal["invalid"]:
        return "invalid"

    @property
    def method(self) -> str:
        return canonical_method_label(self.context.specification)

    def __post_init__(self) -> None:
        if not isinstance(self.context, AnalysisResultContext):
            raise TypeError("context must be an AnalysisResultContext")
        reason, detail = _require_reason(self.reason_code, self.detail)
        object.__setattr__(self, "reason_code", reason)
        object.__setattr__(self, "detail", detail)


CanonicalResult = InferentialResult | DescriptiveOnlyResult | RefusedResult | InvalidResult
