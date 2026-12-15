"""Typed per-quantity outcomes and producer property summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from .validators import reject_unknown_fields, require_int, require_mapping, require_text

MeasurementStatus = Literal["ok", "skipped", "failed_input", "failed_computation"]
MeasurementReasonCode = Literal[
    "not_requested",
    "missing_required_input",
    "missing_path",
    "missing_geometry",
    "missing_marker",
    "missing_channel",
    "orientation_unavailable",
    "orientation_determined",
    "missing_calibration",
    "missing_provenance",
    "missing_denominator",
    "unresolved_parent_link_provenance",
    "quality_refused",
    "usable_range_refused",
    "incompatible_recipe",
    "incompatible_contract",
    "base_not_determined",
    "estimator_failure",
    "ring_empty",
    "non_positive_denominator",
    "local_background_unavailable",
    "shorter_than_four_end_windows",
    "shaft_not_sampled",
    "signal_not_above_background",
]

MEASUREMENT_STATUS_VALUES = frozenset(
    {"ok", "skipped", "failed_input", "failed_computation"}
)
MEASUREMENT_REASON_CODES = frozenset(
    {
        "not_requested",
        "missing_required_input",
        "missing_path",
        "missing_geometry",
        "missing_marker",
        "missing_channel",
        "orientation_unavailable",
        "orientation_determined",
        "missing_calibration",
        "missing_provenance",
        "missing_denominator",
        "unresolved_parent_link_provenance",
        "quality_refused",
        "usable_range_refused",
        "incompatible_recipe",
        "incompatible_contract",
        "base_not_determined",
        "estimator_failure",
        "ring_empty",
        "non_positive_denominator",
        "local_background_unavailable",
        "shorter_than_four_end_windows",
        "shaft_not_sampled",
        "signal_not_above_background",
    }
)
# Reasons a requested computation ran on valid inputs and could not produce
# a value. ``estimator_failure`` is an estimator that raised. The other two
# are definitions that leave a value undefined: a local background whose ring
# held no pixel clear of every cilium (``ring_empty``), and a ratio whose
# denominator, the cilium marker's background-subtracted total, is zero or
# negative (``non_positive_denominator``).
COMPUTATION_FAILURE_REASONS: frozenset[MeasurementReasonCode] = frozenset(
    {"estimator_failure", "ring_empty", "non_positive_denominator"}
)
# Reasons that place an observation outside an endpoint's scope rather than
# recording a failed measurement. The value was measured and is in the
# table; the endpoint refuses to let it stand for the quantity under
# comparison, as a nucleus cut by the field-of-view boundary has a correctly
# measured visible region that is not the whole nucleus. They are counted
# apart from failed inputs so a field carrying some of each is not refused
# wholesale: a failed input casts doubt on the run, while an ineligible
# observation is the eligibility rule working.
#
# Four of them belong to the ratios read from a background-subtracted
# intensity profile, which are defined only for a cilium with a local
# background (``local_background_unavailable``), long enough to hold a base
# window, a shaft, a neck and a tip window (``shorter_than_four_end_windows``),
# sampled finely enough that a profile sample falls in the shaft
# (``shaft_not_sampled``), and brighter than its background in both regions
# the ratio compares (``signal_not_above_background``).
ELIGIBILITY_REASONS: frozenset[MeasurementReasonCode] = frozenset(
    {
        "usable_range_refused",
        "orientation_unavailable",
        "orientation_determined",
        "local_background_unavailable",
        "shorter_than_four_end_windows",
        "shaft_not_sampled",
        "signal_not_above_background",
    }
)
_FAILED_INPUT_REASONS = (
    MEASUREMENT_REASON_CODES
    - {"not_requested"}
    - COMPUTATION_FAILURE_REASONS
    - ELIGIBILITY_REASONS
)


@dataclass(frozen=True)
class MeasurementQuantityStatus:
    """Outcome of one requested producer quantity for one observation.

    Attributes
    ----------
    status : MeasurementStatus
        ``ok`` (a value was produced), ``skipped`` (the quantity was not
        requested), ``failed_input`` (an input the quantity needs was missing
        or unusable) or ``failed_computation`` (the computation ran on valid
        inputs and produced no value).
    reason_code : MeasurementReasonCode | None
        Typed reason, so a failure is machine-readable. ``None`` exactly for
        ``ok``; ``not_requested`` for ``skipped``; a reason in
        :data:`COMPUTATION_FAILURE_REASONS` for ``failed_computation``; any
        other reason outside :data:`ELIGIBILITY_REASONS` for
        ``failed_input``.
    error : str | None
        Human-readable detail. Required for both failure statuses and
        refused for ``ok`` and ``skipped``.
    """

    status: MeasurementStatus
    reason_code: MeasurementReasonCode | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in MEASUREMENT_STATUS_VALUES:
            raise ValueError(
                f"status must be one of {sorted(MEASUREMENT_STATUS_VALUES)}, "
                f"got {self.status!r}"
            )
        if self.reason_code is not None and self.reason_code not in MEASUREMENT_REASON_CODES:
            raise ValueError(f"unknown measurement reason {self.reason_code!r}")
        if self.error is not None:
            require_text(self.error, "error")

        if self.status == "ok":
            if self.reason_code is not None or self.error is not None:
                raise ValueError("ok status carries neither reason nor error")
            return
        if self.status == "skipped":
            if self.reason_code != "not_requested" or self.error is not None:
                raise ValueError(
                    "skipped status requires not_requested reason and no error"
                )
            return
        if self.status == "failed_input":
            if self.reason_code not in _FAILED_INPUT_REASONS:
                raise ValueError("failed_input requires a typed input reason")
            if self.error is None:
                raise ValueError("failed_input requires non-empty detail")
            return
        if self.reason_code not in COMPUTATION_FAILURE_REASONS:
            raise ValueError(
                "failed_computation requires a computation failure reason "
                f"{sorted(COMPUTATION_FAILURE_REASONS)}"
            )
        if self.error is None:
            raise ValueError("failed_computation requires non-empty detail")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"status": self.status}
        if self.reason_code is not None:
            payload["reason_code"] = self.reason_code
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class MeasurementPropertySummary:
    """Aggregate producer outcome for one property and capability variant.

    Every expected observation falls in exactly one outcome count, and the
    reason counts add up to the non-successful outcomes; construction refuses
    a summary whose counts do not balance.

    Attributes
    ----------
    property_id, capability_variant : str
        The property and variant summarized; together they form :attr:`key`.
    requested : bool
        Whether the measurement profile requested the property. An
        unrequested property classifies every expected observation as
        ``not_requested``; a requested one has none.
    producer_quantity_id : str | None
        The producer quantity behind the property, when it has one.
    producer_id, producer_version : str
        The producer that wrote the values and its version.
    source_table_role : str
        The output table the values are in.
    expected_observation_count : int
        Observations the property was expected to cover.
    emitted_row_count : int
        Rows written; never more than ``expected_observation_count``.
    successful_observation_count, skipped_observation_count : int
        Observations with a value, and observations not requested.
    failed_input_count, failed_computation_count : int
        Observations whose status is ``failed_input`` or
        ``failed_computation``.
    reason_counts : Mapping[MeasurementReasonCode, int]
        Positive count per reason over the non-successful observations.
    ineligible_observation_count : int
        Observations the endpoint's own eligibility contract places outside
        its scope (reasons in :data:`ELIGIBILITY_REASONS`). They were
        measured and are in the table; they are not observations of this
        endpoint. Zero by default, because most properties admit every
        object they measure.
    """

    property_id: str
    capability_variant: str
    requested: bool
    producer_quantity_id: str | None
    producer_id: str
    producer_version: str
    source_table_role: str
    expected_observation_count: int
    emitted_row_count: int
    successful_observation_count: int
    skipped_observation_count: int
    failed_input_count: int
    failed_computation_count: int
    reason_counts: Mapping[MeasurementReasonCode, int]
    ineligible_observation_count: int = 0

    def __post_init__(self) -> None:
        for field_name in (
            "property_id",
            "capability_variant",
            "producer_id",
            "producer_version",
            "source_table_role",
        ):
            object.__setattr__(
                self,
                field_name,
                require_text(getattr(self, field_name), field_name),
            )
        if self.producer_quantity_id is not None:
            object.__setattr__(
                self,
                "producer_quantity_id",
                require_text(self.producer_quantity_id, "producer_quantity_id"),
            )
        if not isinstance(self.requested, bool):
            raise TypeError("requested must be a bool")

        count_names = (
            "expected_observation_count",
            "emitted_row_count",
            "successful_observation_count",
            "skipped_observation_count",
            "failed_input_count",
            "failed_computation_count",
            "ineligible_observation_count",
        )
        for field_name in count_names:
            value = getattr(self, field_name)
            require_int(value, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.emitted_row_count > self.expected_observation_count:
            raise ValueError("emitted_row_count cannot exceed expected observations")

        outcome_total = (
            self.successful_observation_count
            + self.skipped_observation_count
            + self.failed_input_count
            + self.failed_computation_count
            + self.ineligible_observation_count
        )
        if outcome_total != self.expected_observation_count:
            raise ValueError(
                "property outcome counts must equal expected_observation_count"
            )

        raw_reasons = require_mapping(self.reason_counts, "reason_counts")
        normalized_reasons: dict[MeasurementReasonCode, int] = {}
        for reason, count in raw_reasons.items():
            if reason not in MEASUREMENT_REASON_CODES:
                raise ValueError(f"unknown reason_counts key {reason!r}")
            require_int(count, f"reason_counts[{reason!r}]")
            if count <= 0:
                raise ValueError("reason_counts values must be positive")
            normalized_reasons[reason] = count
        reason_total = sum(normalized_reasons.values())
        non_success_total = (
            self.skipped_observation_count
            + self.failed_input_count
            + self.failed_computation_count
            + self.ineligible_observation_count
        )
        if reason_total != non_success_total:
            raise ValueError(
                "reason_counts total must equal skipped, failed, and ineligible "
                "outcome counts"
            )
        eligibility_reason_total = sum(
            count for reason, count in normalized_reasons.items() if reason in ELIGIBILITY_REASONS
        )
        if eligibility_reason_total != self.ineligible_observation_count:
            raise ValueError(
                "eligibility reason counts must equal ineligible_observation_count"
            )
        if normalized_reasons.get("not_requested", 0) != self.skipped_observation_count:
            raise ValueError(
                "not_requested reason count must equal skipped_observation_count"
            )
        computation_reason_total = sum(
            count
            for reason, count in normalized_reasons.items()
            if reason in COMPUTATION_FAILURE_REASONS
        )
        if computation_reason_total != self.failed_computation_count:
            raise ValueError(
                "computation failure reason counts must equal failed_computation_count"
            )
        input_reason_total = sum(
            count
            for reason, count in normalized_reasons.items()
            if reason in _FAILED_INPUT_REASONS
        )
        if input_reason_total != self.failed_input_count:
            raise ValueError(
                "typed input reason counts must equal failed_input_count"
            )
        if self.requested and self.skipped_observation_count:
            raise ValueError("a requested property cannot contain not_requested rows")
        if not self.requested:
            if (
                self.successful_observation_count
                or self.failed_input_count
                or self.failed_computation_count
                or self.ineligible_observation_count
                or self.skipped_observation_count != self.expected_observation_count
            ):
                raise ValueError(
                    "an unrequested property must classify every expected observation "
                    "as not_requested"
                )
        object.__setattr__(
            self,
            "reason_counts",
            MappingProxyType(dict(sorted(normalized_reasons.items()))),
        )

    @property
    def key(self) -> tuple[str, str]:
        return (self.property_id, self.capability_variant)

    @property
    def is_valid_empty(self) -> bool:
        return (
            self.requested
            and self.expected_observation_count == 0
            and self.emitted_row_count == 0
            and not self.reason_counts
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "property_id": self.property_id,
            "capability_variant": self.capability_variant,
            "requested": self.requested,
            "producer_quantity_id": self.producer_quantity_id,
            "producer_id": self.producer_id,
            "producer_version": self.producer_version,
            "source_table_role": self.source_table_role,
            "expected_observation_count": self.expected_observation_count,
            "emitted_row_count": self.emitted_row_count,
            "successful_observation_count": self.successful_observation_count,
            "skipped_observation_count": self.skipped_observation_count,
            "failed_input_count": self.failed_input_count,
            "failed_computation_count": self.failed_computation_count,
            "ineligible_observation_count": self.ineligible_observation_count,
            "reason_counts": dict(self.reason_counts),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MeasurementPropertySummary:
        allowed = {
            "property_id",
            "capability_variant",
            "requested",
            "producer_quantity_id",
            "producer_id",
            "producer_version",
            "source_table_role",
            "expected_observation_count",
            "emitted_row_count",
            "successful_observation_count",
            "skipped_observation_count",
            "failed_input_count",
            "failed_computation_count",
            "ineligible_observation_count",
            "reason_counts",
        }
        reject_unknown_fields(payload, allowed, "measurement property summary")
        missing = allowed - set(payload)
        if missing:
            raise ValueError(
                f"measurement property summary missing required fields {sorted(missing)}"
            )
        return cls(**payload)  # type: ignore[arg-type]


__all__ = [
    "ELIGIBILITY_REASONS",
    "MEASUREMENT_REASON_CODES",
    "MEASUREMENT_STATUS_VALUES",
    "MeasurementPropertySummary",
    "MeasurementQuantityStatus",
    "MeasurementReasonCode",
    "MeasurementStatus",
]
