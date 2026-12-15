"""Immutable scientific declarations for canonical cohort analysis.

A canonical analysis compares two conditions over independent randomized
units, one or more endpoints at a time, inside one predeclared multiplicity
family with a fixed confidence level. Each endpoint has a *contract*, the
triple ``(reducer_id, unit_value_scale, contrast_scale)``: how a unit's
objects are reduced to one value, the scale that value is on, and the scale
the between-condition contrast is reported on. A specification must restate
its endpoints' contracts exactly; the reducer ids are recorded in every
serialized specification and its fingerprint.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, cast

from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.contracts.validators import require_exact_keys, require_text
from ciliascope.contracts.analysis_endpoints import (
    EndpointCapabilityRequest,
    get_analysis_endpoint_declaration,
)
from ciliascope.contracts.signal_scalars import parse_signal_scalar_column
from ciliascope.contracts.within_mask_scalars import (
    WITHIN_MASK_INTENSITY_IDS,
    parse_within_mask_scalar_column,
)
from ciliascope.contracts.background_subtracted_scalars import (
    PER_UM_ID,
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    parse_background_subtracted_column,
)

CanonicalEndpointId = Literal[
    "tip_to_tip_length_um", "length_um", "percent_ciliated", "nucleus_visible_area_um2",
    "nucleus_axis_major_length_um", "nucleus_axis_minor_length_um",
    "nucleus_eccentricity", "nucleus_solidity", "cilia_per_100_nuclei",
    "tip_to_base_ratio", "intensity_end_disparity_ratio", "intensity_cv",
    "tip_to_shaft_ratio", "base_to_shaft_ratio", "tip_to_neck_ratio",
]
# A ratio's unit value is the mean of the logs (the log of the geometric
# mean) and a difference of two such values is a log fold change, so the
# contrast is reported as a fold change once exponentiated.
UnitValueScale = Literal[
    "micrometers", "proportion", "square_micrometers", "dimensionless",
    "cilia_per_100_nuclei", "log_ratio", "arbitrary_units",
    "arbitrary_units_per_micrometer", "arbitrary_unit_micrometers",
]
ContrastScale = Literal[
    "micrometers", "percentage_points", "square_micrometers", "dimensionless",
    "cilia_per_100_nuclei", "fold_change", "arbitrary_units",
    "arbitrary_units_per_micrometer", "arbitrary_unit_micrometers",
]
AdjustmentMethod = Literal["holm", "bonferroni", "bh", "by"]
ConfidenceAlternative = Literal["two_sided"]

_ADJUSTMENT_METHODS = frozenset({"holm", "bonferroni", "bh", "by"})
# The cilium's length, tip to tip, and its centerline length are both
# arclengths of one cilium and share an estimand: the mean over a unit's
# measured cilia, compared as a difference in micrometres.
_CILIUM_LENGTH_CONTRACT = (
    "randomized-unit-direct-cilium-mean-v1",
    "micrometers",
    "micrometers",
)
_ENDPOINT_CONTRACTS: dict[str, tuple[str, str, str]] = {
    "tip_to_tip_length_um": _CILIUM_LENGTH_CONTRACT,
    "length_um": _CILIUM_LENGTH_CONTRACT,
    "percent_ciliated": (
        "randomized-unit-direct-ciliation-rate-v1",
        "proportion",
        "percentage_points",
    ),
    "nucleus_visible_area_um2": (
        "randomized-unit-direct-nucleus-mean-v1",
        "square_micrometers",
        "square_micrometers",
    ),
    "nucleus_axis_major_length_um": (
        "randomized-unit-direct-nucleus-mean-v1",
        "micrometers",
        "micrometers",
    ),
    "nucleus_axis_minor_length_um": (
        "randomized-unit-direct-nucleus-mean-v1",
        "micrometers",
        "micrometers",
    ),
    "nucleus_eccentricity": (
        "randomized-unit-direct-nucleus-mean-v1",
        "dimensionless",
        "dimensionless",
    ),
    "nucleus_solidity": (
        "randomized-unit-direct-nucleus-mean-v1",
        "dimensionless",
        "dimensionless",
    ),
    "cilia_per_100_nuclei": (
        "randomized-unit-direct-cilia-per-100-nuclei-v1",
        "cilia_per_100_nuclei",
        "cilia_per_100_nuclei",
    ),
}

LOG_MEAN_REDUCER_ID = "randomized-unit-log-mean-v1"
_RATIO_CONTRACT = (LOG_MEAN_REDUCER_ID, "log_ratio", "fold_change")
_DIMENSIONLESS_MEAN_CONTRACT = (
    "randomized-unit-direct-cilium-mean-v1",
    "dimensionless",
    "dimensionless",
)
# The scale-free intensity scalars, by scalar id. The segmentation channel's
# unsuffixed column and any marker-suffixed column share one contract.
#
# The tip-to-base ratio and the three end ratios (tip over shaft, base over
# shaft, tip over neck) are multiplicative quantities with their null at
# one, which is what the log scale is for. Each is written only when both
# of its regions read above the local background, so every value is
# positive and has a logarithm. The end-disparity ratio is
# |tip - base| over the profile mean: a folded difference whose null is zero
# and which a flat profile makes exactly zero, so it is averaged as it is.
# The coefficient of variation is also averaged on its original scale.
_SIGNAL_SCALAR_CONTRACTS: dict[str, tuple[str, str, str]] = {
    "tip_to_base_ratio": _RATIO_CONTRACT,
    "intensity_end_disparity_ratio": _DIMENSIONLESS_MEAN_CONTRACT,
    "intensity_cv": _DIMENSIONLESS_MEAN_CONTRACT,
    "tip_to_shaft_ratio": _RATIO_CONTRACT,
    "base_to_shaft_ratio": _RATIO_CONTRACT,
    "tip_to_neck_ratio": _RATIO_CONTRACT,
}
_ENDPOINT_CONTRACTS.update(_SIGNAL_SCALAR_CONTRACTS)

MEDIAN_REDUCER_ID = "randomized-unit-direct-cilium-median-v1"
"""Each randomized unit's value is the median over its cilia, sign kept."""

# A detector-unit intensity, of the cilium marker or of a declared marker:
# each unit's value is the median over its cilia and the contrast is a
# difference in detector units. The value can be compared between groups
# only when every field was imaged with the same acquisition settings, the
# assumption the comparison family states beside each result.
#
# The median rather than the mean, because a pixel at the channel's clip
# value has a true value at or above it. A clipped cilium's true intensity is
# unbounded above, so one clipped cilium leaves a replicate's mean with no
# upper bound, while the median stays bounded until half of the replicate's
# cilia are clipped; it also keeps a negative background-subtracted value in
# the ordering, where the cilium reads below its surroundings.
_DETECTOR_UNIT_MEDIAN_CONTRACT = (
    MEDIAN_REDUCER_ID,
    "arbitrary_units",
    "arbitrary_units",
)


# A background-subtracted intensity is summarized the same way, in detector
# units or, for the total per micrometre of cilium, detector units per
# micrometre.
_DETECTOR_UNIT_PER_UM_MEDIAN_CONTRACT = (
    MEDIAN_REDUCER_ID,
    "arbitrary_units_per_micrometer",
    "arbitrary_units_per_micrometer",
)

# The segmentation channel's intensity along the centerline: its mean is in
# detector units and its integral over the centerline's arclength in
# detector units times micrometres, each summarized over cilia the same way.
_DETECTOR_UNIT_MICROMETER_MEDIAN_CONTRACT = (
    MEDIAN_REDUCER_ID,
    "arbitrary_unit_micrometers",
    "arbitrary_unit_micrometers",
)
_CENTERLINE_INTENSITY_CONTRACTS: dict[str, tuple[str, str, str]] = {
    "mean_intensity_on_centerline_au": _DETECTOR_UNIT_MEDIAN_CONTRACT,
    "integrated_intensity_on_centerline_au_um": _DETECTOR_UNIT_MICROMETER_MEDIAN_CONTRACT,
}
CENTERLINE_INTENSITY_IDS: tuple[str, ...] = tuple(_CENTERLINE_INTENSITY_CONTRACTS)

# The ratio of a marker's subtracted total to the cilium channel's is
# summarized per replicate by the median as well. A cilium whose
# cilium-channel subtracted total is small and positive gives an unbounded
# ratio, and the median is not moved by a few near-zero denominators. It is
# taken on the ratio itself rather than its log, since the numerator is
# negative wherever the marker reads below its background and a log would
# drop those cilia.
_SIGNED_RATIO_MEDIAN_CONTRACT = (
    MEDIAN_REDUCER_ID,
    "dimensionless",
    "dimensionless",
)


# The within-mask reductions that are levels of the detector values, for the
# segmentation channel's unsuffixed columns and every marker's suffixed ones
# alike; each is compared between groups as the detector-unit median above.
# The standard deviation is a spread, not a level, and is not among them:
# photon noise makes the spread within a cilium grow with its brightness, so
# a difference in it between groups is confounded with a difference in
# level. It is shown, not tested.
WITHIN_MASK_SPREAD_ID = "std_intensity_within_mask_au"
WITHIN_MASK_LEVEL_IDS: tuple[str, ...] = tuple(
    scalar_id for scalar_id in WITHIN_MASK_INTENSITY_IDS if scalar_id != WITHIN_MASK_SPREAD_ID
)


def _background_subtracted_contract(scalar_id: str) -> tuple[str, str, str] | None:
    if scalar_id == PER_UM_ID:
        return _DETECTOR_UNIT_PER_UM_MEDIAN_CONTRACT
    if scalar_id == RATIO_ID:
        return _SIGNED_RATIO_MEDIAN_CONTRACT
    if scalar_id in SUBTRACTED_INTENSITY_IDS:
        return _DETECTOR_UNIT_MEDIAN_CONTRACT
    return None


def _detector_unit_contract(endpoint_id: str) -> tuple[str, str, str] | None:
    """The contract of an intensity summarized over cilia with its sign kept, else ``None``.

    The endpoints covered are those listed by
    :func:`is_detector_unit_intensity_endpoint`
    (:data:`WITHIN_MASK_LEVEL_IDS`, :data:`CENTERLINE_INTENSITY_IDS`, the
    background-subtracted ids, and their marker-suffixed columns).
    """

    if endpoint_id in _CENTERLINE_INTENSITY_CONTRACTS:
        return _CENTERLINE_INTENSITY_CONTRACTS[endpoint_id]
    if endpoint_id in WITHIN_MASK_LEVEL_IDS:
        return _DETECTOR_UNIT_MEDIAN_CONTRACT
    parsed = parse_within_mask_scalar_column(endpoint_id)
    if parsed is not None and parsed[0] in WITHIN_MASK_LEVEL_IDS:
        return _DETECTOR_UNIT_MEDIAN_CONTRACT
    if endpoint_id in SUBTRACTED_INTENSITY_IDS:
        return _background_subtracted_contract(endpoint_id)
    background = parse_background_subtracted_column(endpoint_id)
    if background is not None:
        return _background_subtracted_contract(background[0])
    return None


def is_detector_unit_intensity_endpoint(endpoint_id: str) -> bool:
    """Whether ``endpoint_id`` is summarized over cilia per unit with its sign kept.

    Parameters
    ----------
    endpoint_id : str
        An endpoint or measurement column name.

    Returns
    -------
    bool
        True for every channel's within-mask intensity levels and
        background-subtracted intensities, each marker's ratio to the
        segmentation channel, and the segmentation channel's intensities
        along the centerline. Each takes the median over cilia,
        :data:`MEDIAN_REDUCER_ID`.
    """

    return _detector_unit_contract(endpoint_id) is not None


CANONICAL_ENDPOINT_IDS: frozenset[str] = frozenset(_ENDPOINT_CONTRACTS)
"""The statically declared canonical endpoints.

A marker-suffixed scale-free scalar is canonical too, under its scalar's
contract, and so is every within-mask intensity level and every
background-subtracted intensity, under the detector-unit median; the
suffixed ones are known only from a run's manifest, so test membership with
:func:`is_canonical_endpoint` rather than this set.
"""


def is_canonical_endpoint(endpoint_id: str) -> bool:
    """Whether the canonical estimand is declared for ``endpoint_id``.

    Parameters
    ----------
    endpoint_id : str
        An endpoint or measurement column name.

    Returns
    -------
    bool
        True for the statically declared endpoints
        (:data:`CANONICAL_ENDPOINT_IDS`), marker-suffixed scale-free signal
        scalars, and the detector-unit intensities.
    """

    return (
        endpoint_id in _ENDPOINT_CONTRACTS
        or parse_signal_scalar_column(endpoint_id) is not None
        or _detector_unit_contract(endpoint_id) is not None
    )


def canonical_endpoint_contract(endpoint_id: str) -> tuple[str, str, str]:
    """The reducer and the two scales a declared endpoint is estimated on.

    Parameters
    ----------
    endpoint_id : str
        An endpoint or measurement column name.

    Returns
    -------
    tuple[str, str, str]
        ``(reducer_id, unit_value_scale, contrast_scale)``.

    Raises
    ------
    ValueError
        If no canonical estimand is declared for ``endpoint_id``.

    Notes
    -----
    Callers assemble a specification from this rather than restating the
    triple, so an endpoint that has not declared an estimand fails here by
    name instead of being averaged on whatever scale the caller assumed.
    """

    if endpoint_id in _ENDPOINT_CONTRACTS:
        return _ENDPOINT_CONTRACTS[endpoint_id]
    parsed = parse_signal_scalar_column(endpoint_id)
    if parsed is not None:
        return _SIGNAL_SCALAR_CONTRACTS[parsed[0]]
    detector_unit = _detector_unit_contract(endpoint_id)
    if detector_unit is not None:
        return detector_unit
    raise ValueError(
        f"canonical analysis does not declare endpoint {endpoint_id!r}; "
        f"declared endpoints are {sorted(_ENDPOINT_CONTRACTS)}, the "
        "marker-suffixed scale-free intensity scalars, the within-mask "
        "intensity levels and the background-subtracted intensities"
    )


@dataclass(frozen=True)
class EndpointAnalysisSpecification:
    """One verified endpoint and its fixed randomized-unit estimand.

    Attributes
    ----------
    endpoint_request : EndpointCapabilityRequest
        The endpoint and its edge policy, which determine the source columns.
    reducer_id : str
        How a unit's objects are reduced to one value.
    unit_value_scale : UnitValueScale
        The scale of a unit's value.
    contrast_scale : ContrastScale
        The scale the between-condition contrast is reported on.

    Raises
    ------
    TypeError
        If ``endpoint_request`` is not an ``EndpointCapabilityRequest`` or
        a reducer or scale is not text.
    ValueError
        If the triple differs from :func:`canonical_endpoint_contract` for
        the endpoint, a reducer or scale is blank, the endpoint has no
        canonical estimand, or its column check rejects the request.
    """

    endpoint_request: EndpointCapabilityRequest
    reducer_id: str
    unit_value_scale: UnitValueScale
    contrast_scale: ContrastScale

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint_request, EndpointCapabilityRequest):
            raise TypeError("endpoint_request must be an EndpointCapabilityRequest")
        endpoint_id = self.endpoint_request.endpoint_id
        expected = canonical_endpoint_contract(endpoint_id)
        get_analysis_endpoint_declaration(endpoint_id).required_columns_for(
            self.endpoint_request
        )
        actual = (
            require_text(self.reducer_id, "reducer_id"),
            require_text(self.unit_value_scale, "unit_value_scale"),
            require_text(self.contrast_scale, "contrast_scale"),
        )
        if actual != expected:
            raise ValueError(
                f"endpoint {endpoint_id!r} requires reducer, unit scale, and contrast "
                f"scale {expected!r}, got {actual!r}"
            )

    @property
    def endpoint_id(self) -> CanonicalEndpointId:
        return cast(CanonicalEndpointId, self.endpoint_request.endpoint_id)

    def to_dict(self) -> dict[str, object]:
        """Serialize the endpoint specification.

        Returns
        -------
        dict[str, object]
            Endpoint request, reducer and unit and contrast scales.
        """
        return {
            "endpoint_request": self.endpoint_request.to_dict(),
            "reducer_id": self.reducer_id,
            "unit_value_scale": self.unit_value_scale,
            "contrast_scale": self.contrast_scale,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
    ) -> EndpointAnalysisSpecification:
        """Read and validate the endpoint specification.

        Parameters
        ----------
        payload : Mapping[str, object]
            Endpoint request, reducer and unit and contrast scales.

        Returns
        -------
        EndpointAnalysisSpecification
            Reconstructed endpoint specification.

        Raises
        ------
        TypeError
            If the payload or request is not a mapping, or a field has the
            wrong type.
        ValueError
            If keys differ or the reducer, scales or requested variant disagree
            with the endpoint.
        """
        required = {
            "endpoint_request",
            "reducer_id",
            "unit_value_scale",
            "contrast_scale",
        }
        require_exact_keys(payload, required, "endpoint specification")
        request = payload["endpoint_request"]
        if not isinstance(request, Mapping):
            raise TypeError("endpoint_request must be a mapping")
        return cls(
            endpoint_request=EndpointCapabilityRequest.from_dict(request),
            reducer_id=cast(str, payload["reducer_id"]),
            unit_value_scale=cast(UnitValueScale, payload["unit_value_scale"]),
            contrast_scale=cast(ContrastScale, payload["contrast_scale"]),
        )


@dataclass(frozen=True)
class IndependentTwoGroupDesign:
    """One-factor comparison over independent declared randomized units.

    Attributes
    ----------
    randomized_unit : str
        The cohort-row field identifying the randomized unit.
    reference_condition : str
        The condition the contrast is taken against.
    condition : str
        The compared condition; must differ from ``reference_condition``.
    design_kind : {"independent_two_group"}
        Fixed tag written to the serialized design.
    """

    randomized_unit: str
    reference_condition: str
    condition: str
    design_kind: Literal["independent_two_group"] = field(
        init=False,
        default="independent_two_group",
    )

    def __post_init__(self) -> None:
        for name in ("randomized_unit", "reference_condition", "condition"):
            object.__setattr__(self, name, require_text(getattr(self, name), name))
        if self.reference_condition == self.condition:
            raise ValueError("reference_condition and condition must differ")

    def to_dict(self) -> dict[str, object]:
        """Serialize the two-group design.

        Returns
        -------
        dict[str, object]
            Design kind, randomized unit, reference and comparison conditions.
        """
        return {
            "design_kind": self.design_kind,
            "randomized_unit": self.randomized_unit,
            "reference_condition": self.reference_condition,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> IndependentTwoGroupDesign:
        """Read and validate the two-group design.

        Parameters
        ----------
        payload : Mapping[str, object]
            Design kind, randomized unit, reference and comparison conditions.

        Returns
        -------
        IndependentTwoGroupDesign
            Reconstructed two-group design.

        Raises
        ------
        TypeError
            If the payload is not a mapping or a name is not text.
        ValueError
            If keys differ or the design kind is not independent two-group,
            a name is blank or the conditions are identical.
        """
        required = {
            "design_kind",
            "randomized_unit",
            "reference_condition",
            "condition",
        }
        require_exact_keys(payload, required, "two-group design")
        if payload["design_kind"] != "independent_two_group":
            raise ValueError("design_kind must be 'independent_two_group'")
        return cls(
            randomized_unit=cast(str, payload["randomized_unit"]),
            reference_condition=cast(str, payload["reference_condition"]),
            condition=cast(str, payload["condition"]),
        )


@dataclass(frozen=True)
class ComparisonMember:
    """One predeclared endpoint comparison in a multiplicity family.

    Attributes
    ----------
    member_id : str
        The member's identifier within its family.
    endpoint_id : CanonicalEndpointId
        An endpoint for which :func:`is_canonical_endpoint` is true.
    """

    member_id: str
    endpoint_id: CanonicalEndpointId

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_id", require_text(self.member_id, "member_id"))
        endpoint_id = require_text(self.endpoint_id, "endpoint_id")
        if not is_canonical_endpoint(endpoint_id):
            raise ValueError(f"unknown canonical endpoint {endpoint_id!r}")

    def to_dict(self) -> dict[str, object]:
        """Serialize the comparison member.

        Returns
        -------
        dict[str, object]
            Member and endpoint identifiers.
        """
        return {"member_id": self.member_id, "endpoint_id": self.endpoint_id}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ComparisonMember:
        """Read and validate the comparison member.

        Parameters
        ----------
        payload : Mapping[str, object]
            Member and endpoint identifiers.

        Returns
        -------
        ComparisonMember
            Reconstructed comparison member.

        Raises
        ------
        TypeError
            If the payload is not a mapping or an identifier is not text.
        ValueError
            If keys differ or an identifier is blank or the endpoint is unknown.
        """
        require_exact_keys(payload, {"member_id", "endpoint_id"}, "comparison member")
        return cls(
            member_id=cast(str, payload["member_id"]),
            endpoint_id=cast(CanonicalEndpointId, payload["endpoint_id"]),
        )


@dataclass(frozen=True)
class ComparisonFamilySpecification:
    """The complete predeclared comparison family and correction rule.

    Attributes
    ----------
    family_id : str
        The family's identifier.
    members : tuple[ComparisonMember, ...]
        Non-empty; member ids and endpoint ids are each unique.
    adjustment_method : {"holm", "bonferroni", "bh", "by"}
        The multiple-comparison adjustment applied across the members.
    """

    family_id: str
    members: tuple[ComparisonMember, ...]
    adjustment_method: AdjustmentMethod

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", require_text(self.family_id, "family_id"))
        members = tuple(self.members)
        if not members:
            raise ValueError("comparison family members must be non-empty")
        if any(not isinstance(member, ComparisonMember) for member in members):
            raise TypeError("comparison family members must be ComparisonMember values")
        member_ids = tuple(member.member_id for member in members)
        if len(member_ids) != len(set(member_ids)):
            raise ValueError("comparison family has duplicate member_id values")
        endpoint_ids = tuple(member.endpoint_id for member in members)
        if len(endpoint_ids) != len(set(endpoint_ids)):
            raise ValueError("two-group family has duplicate endpoint_id values")
        adjustment = require_text(self.adjustment_method, "adjustment_method")
        if adjustment not in _ADJUSTMENT_METHODS:
            raise ValueError(
                f"adjustment_method must be one of {sorted(_ADJUSTMENT_METHODS)}"
            )
        object.__setattr__(self, "members", members)

    @property
    def member_ids(self) -> tuple[str, ...]:
        return tuple(member.member_id for member in self.members)

    def require_member(self, member_id: str) -> ComparisonMember:
        """Look up a comparison by its family member identifier.

        Parameters
        ----------
        member_id : str
            Identifier declared in the comparison family.

        Returns
        -------
        ComparisonMember
            Member declaring the corresponding endpoint.

        Raises
        ------
        ValueError
            If the family has no member with this identifier.
        """
        for member in self.members:
            if member.member_id == member_id:
                return member
        raise ValueError(f"comparison member {member_id!r} is not declared")

    def to_dict(self) -> dict[str, object]:
        """Serialize the comparison family.

        Returns
        -------
        dict[str, object]
            Family identifier, ordered members and adjustment method.
        """
        return {
            "family_id": self.family_id,
            "members": [member.to_dict() for member in self.members],
            "adjustment_method": self.adjustment_method,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ComparisonFamilySpecification:
        """Read and validate the comparison family.

        Parameters
        ----------
        payload : Mapping[str, object]
            Family identifier, ordered members and adjustment method.

        Returns
        -------
        ComparisonFamilySpecification
            Reconstructed comparison family.

        Raises
        ------
        TypeError
            If the payload is not a mapping, members are not a list or tuple
            of mappings, or a text field has the wrong type.
        ValueError
            If keys differ or the family is empty, a name is blank, members or
            endpoints repeat, or an endpoint or adjustment is unknown.
        """
        require_exact_keys(
            payload,
            {"family_id", "members", "adjustment_method"},
            "comparison family",
        )
        members = payload["members"]
        if not isinstance(members, (list, tuple)):
            raise TypeError("comparison family members must be a list")
        parsed: list[ComparisonMember] = []
        for member in members:
            if not isinstance(member, Mapping):
                raise TypeError("comparison family member must be a mapping")
            parsed.append(ComparisonMember.from_dict(member))
        return cls(
            family_id=cast(str, payload["family_id"]),
            members=tuple(parsed),
            adjustment_method=cast(AdjustmentMethod, payload["adjustment_method"]),
        )


@dataclass(frozen=True)
class ConfidenceSpecification:
    """The predeclared confidence level and sidedness.

    Attributes
    ----------
    level : float
        Confidence level, finite and strictly between 0 and 1; 0.95 by
        default.
    alternative : {"two_sided"}
        Only two-sided intervals are accepted.
    """

    level: float = 0.95
    alternative: ConfidenceAlternative = "two_sided"

    def __post_init__(self) -> None:
        if isinstance(self.level, bool) or not isinstance(self.level, (int, float)):
            raise TypeError("confidence level must be a real number")
        level = float(self.level)
        if not math.isfinite(level) or not 0.0 < level < 1.0:
            raise ValueError("confidence level must be finite and lie in (0, 1)")
        if self.alternative != "two_sided":
            raise ValueError("canonical analysis requires a two_sided alternative")
        object.__setattr__(self, "level", level)

    def to_dict(self) -> dict[str, object]:
        """Serialize the confidence specification.

        Returns
        -------
        dict[str, object]
            Confidence level and alternative hypothesis.
        """
        return {"level": self.level, "alternative": self.alternative}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ConfidenceSpecification:
        """Read and validate the confidence specification.

        Parameters
        ----------
        payload : Mapping[str, object]
            Confidence level and alternative hypothesis.

        Returns
        -------
        ConfidenceSpecification
            Reconstructed confidence specification.

        Raises
        ------
        TypeError
            If the payload is not a mapping or the confidence level is not
            a real number.
        ValueError
            If keys differ or the level is nonfinite or outside (0, 1), or the
            alternative is not two-sided.
        """
        require_exact_keys(payload, {"level", "alternative"}, "confidence specification")
        return cls(
            level=cast(float, payload["level"]),
            alternative=cast(ConfidenceAlternative, payload["alternative"]),
        )


@dataclass(frozen=True)
class CanonicalAnalysisSpecification:
    """The complete endpoint, design, family, and confidence declaration.

    Attributes
    ----------
    endpoints : tuple[EndpointAnalysisSpecification, ...]
        Non-empty, one per endpoint.
    design : IndependentTwoGroupDesign
        The two-condition design.
    family : ComparisonFamilySpecification
        The multiplicity family; its members name exactly the declared
        endpoints.
    confidence : ConfidenceSpecification
        The confidence level and sidedness.
    """

    endpoints: tuple[EndpointAnalysisSpecification, ...]
    design: IndependentTwoGroupDesign
    family: ComparisonFamilySpecification
    confidence: ConfidenceSpecification

    def __post_init__(self) -> None:
        endpoints = tuple(self.endpoints)
        if not endpoints:
            raise ValueError("canonical analysis endpoints must be non-empty")
        if any(not isinstance(endpoint, EndpointAnalysisSpecification) for endpoint in endpoints):
            raise TypeError("endpoints must contain EndpointAnalysisSpecification values")
        endpoint_ids = tuple(endpoint.endpoint_id for endpoint in endpoints)
        if len(endpoint_ids) != len(set(endpoint_ids)):
            raise ValueError("canonical analysis has duplicate endpoint declarations")
        if not isinstance(self.design, IndependentTwoGroupDesign):
            raise TypeError("design must be an IndependentTwoGroupDesign")
        if not isinstance(self.family, ComparisonFamilySpecification):
            raise TypeError("family must be a ComparisonFamilySpecification")
        if not isinstance(self.confidence, ConfidenceSpecification):
            raise TypeError("confidence must be a ConfidenceSpecification")
        undeclared = {
            member.endpoint_id for member in self.family.members
        } - set(endpoint_ids)
        if undeclared:
            raise ValueError(
                f"comparison family endpoint(s) not declared: {sorted(undeclared)}"
            )
        missing_members = set(endpoint_ids) - {
            member.endpoint_id for member in self.family.members
        }
        if missing_members:
            raise ValueError(
                "comparison family is missing declared endpoint(s): "
                f"{sorted(missing_members)}"
            )
        object.__setattr__(self, "endpoints", endpoints)

    @property
    def family_size(self) -> int:
        return len(self.family.members)

    def endpoint_for_member(self, member_id: str) -> EndpointAnalysisSpecification:
        """Find the endpoint analyzed for a family member.

        Parameters
        ----------
        member_id : str
            Identifier declared in the comparison family.

        Returns
        -------
        EndpointAnalysisSpecification
            Endpoint request, reducer and scales of the member.

        Raises
        ------
        ValueError
            If the family has no member with this identifier.
        RuntimeError
            If the validated member has no corresponding endpoint.
        """
        member = self.family.require_member(member_id)
        for endpoint in self.endpoints:
            if endpoint.endpoint_id == member.endpoint_id:
                return endpoint
        raise RuntimeError("validated comparison member has no endpoint specification")

    def to_dict(self) -> dict[str, object]:
        """Serialize the analysis specification.

        Returns
        -------
        dict[str, object]
            Ordered endpoints, two-group design, family and confidence level.
        """
        return {
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
            "design": self.design.to_dict(),
            "family": self.family.to_dict(),
            "confidence": self.confidence.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> CanonicalAnalysisSpecification:
        """Read and validate the analysis specification.

        Parameters
        ----------
        payload : Mapping[str, object]
            Ordered endpoints, two-group design, family and confidence level.

        Returns
        -------
        CanonicalAnalysisSpecification
            Reconstructed analysis specification.

        Raises
        ------
        TypeError
            If the payload or a nested declaration is not a mapping, endpoints
            are not a list or tuple of mappings, or a field has the wrong type.
        ValueError
            If keys differ or a nested declaration fails validation or the
            endpoint set disagrees with the family.
        """
        require_exact_keys(
            payload,
            {"endpoints", "design", "family", "confidence"},
            "canonical analysis specification",
        )
        endpoints = payload["endpoints"]
        if not isinstance(endpoints, (list, tuple)):
            raise TypeError("endpoints must be a list")
        parsed_endpoints: list[EndpointAnalysisSpecification] = []
        for endpoint in endpoints:
            if not isinstance(endpoint, Mapping):
                raise TypeError("endpoint specification must be a mapping")
            parsed_endpoints.append(EndpointAnalysisSpecification.from_dict(endpoint))
        design = payload["design"]
        family = payload["family"]
        confidence = payload["confidence"]
        for value, name in (
            (design, "design"),
            (family, "family"),
            (confidence, "confidence"),
        ):
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
        return cls(
            endpoints=tuple(parsed_endpoints),
            design=IndependentTwoGroupDesign.from_dict(cast(Mapping[str, object], design)),
            family=ComparisonFamilySpecification.from_dict(
                cast(Mapping[str, object], family)
            ),
            confidence=ConfidenceSpecification.from_dict(
                cast(Mapping[str, object], confidence)
            ),
        )

    def fingerprint(self) -> str:
        """Identify the complete two-group analysis specification.

        Returns
        -------
        str
            SHA-256 hex digest of the canonical serialized specification.
        """
        return fingerprint_payload(self.to_dict())
