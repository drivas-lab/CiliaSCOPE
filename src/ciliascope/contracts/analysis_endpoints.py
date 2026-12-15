"""Executable endpoint declarations for verified cohort analysis.

Analysis families describe multiplicity and intent.  This module separately
declares the producer evidence needed to execute one endpoint, so adding a
verified-loading catalog does not narrow the properties that an
``AnalysisFamily`` may declare.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from .serde import fingerprint_payload
from .validators import require_text
from .signal_scalars import parse_signal_scalar_column
from .within_mask_scalars import WITHIN_MASK_INTENSITY_IDS, parse_within_mask_scalar_column
from .background_subtracted_scalars import (
    PER_UM_ID,
    RATIO_ID,
    SUBTRACTED_INTENSITY_IDS,
    parse_background_subtracted_column,
)

CiliationEdgePolicy = Literal[
    "include_edge_touching_nuclei",
    "exclude_edge_touching_nuclei",
]
EndpointEvidenceRequirement = Literal[
    "calibration",
    "source_provenance",
    "parent_link_provenance",
    "nucleus_denominator",
]
SourceTableRole = Literal["per_cilium", "per_field_summary", "per_nucleus"]

_SOURCE_TABLE_ROLES = frozenset({"per_cilium", "per_field_summary", "per_nucleus"})
_CILIATION_EDGE_POLICIES = frozenset(
    {"include_edge_touching_nuclei", "exclude_edge_touching_nuclei"}
)
_EVIDENCE_REQUIREMENTS = frozenset(
    {
        "calibration",
        "source_provenance",
        "parent_link_provenance",
        "nucleus_denominator",
    }
)


@dataclass(frozen=True)
class EndpointCapabilityRequest:
    """One exact executable endpoint and its scientific policy choices."""

    endpoint_id: str
    ciliation_edge_policy: CiliationEdgePolicy | None = None

    def __post_init__(self) -> None:
        endpoint_id = require_text(self.endpoint_id, "endpoint_id")
        object.__setattr__(self, "endpoint_id", endpoint_id)
        policy = self.ciliation_edge_policy
        if policy is not None and policy not in _CILIATION_EDGE_POLICIES:
            raise ValueError(
                "ciliation_edge_policy must be one of "
                f"{sorted(_CILIATION_EDGE_POLICIES)}, got {policy!r}"
            )
        # Whether an endpoint takes an edge policy follows from what it
        # declares, not from its name. An endpoint offering the
        # unconditional ``default`` variant is measured the same way
        # however the edge policy is set, so naming one would claim a
        # choice that does not exist; an endpoint offering only edge
        # variants cannot be resolved without one. An endpoint absent from
        # the catalog is refused a policy here and fails closed at
        # declaration lookup.
        if _endpoint_requires_edge_policy(endpoint_id):
            if policy is None:
                raise ValueError(f"{endpoint_id} requires an edge policy")
        elif policy is not None:
            raise ValueError(f"{endpoint_id} does not accept a ciliation edge policy")

    def to_dict(self) -> dict[str, object]:
        """Serialize the complete executable request identity."""

        return {
            "endpoint_id": self.endpoint_id,
            "ciliation_edge_policy": self.ciliation_edge_policy,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> EndpointCapabilityRequest:
        """Materialize one request while refusing missing or unknown fields."""

        required = {"endpoint_id", "ciliation_edge_policy"}
        unknown = set(payload) - required
        if unknown:
            raise ValueError(
                f"endpoint capability request has unknown field(s): {sorted(unknown)}"
            )
        missing = required - set(payload)
        if missing:
            raise ValueError(
                f"endpoint capability request is missing field(s): {sorted(missing)}"
            )
        return cls(
            endpoint_id=payload["endpoint_id"],  # type: ignore[arg-type]
            ciliation_edge_policy=payload["ciliation_edge_policy"],  # type: ignore[arg-type]
        )

    def fingerprint(self) -> str:
        """Return the deterministic identity of this exact request."""

        return fingerprint_payload(self.to_dict())


@dataclass(frozen=True)
class RowEligibility:
    """Which source rows an endpoint may read, named by the column that decides.

    Object-level endpoints differ in which rows are real measurements of the
    quantity, and they do not all differ along the same axis. A nucleus shape is
    invalid when the nucleus meets the frame, because the shape measured is a
    truncated one. A fixed-radius neighbour count is invalid when the centroid
    lies nearer the frame than the counting radius, because part of the counting
    disc is outside the imaged field -- a different column, and the opposite
    sense. Naming both here keeps the rule with the endpoint that owns it
    instead of in a reader that has to know which endpoints are which.
    """

    column: str
    eligible_when: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "column", require_text(self.column, "column"))
        if not isinstance(self.eligible_when, bool):
            raise TypeError("eligible_when must be a bool")

    def to_dict(self) -> dict[str, object]:
        return {"column": self.column, "eligible_when": self.eligible_when}


@dataclass(frozen=True)
class AnalysisEndpointDeclaration:
    """Producer and table evidence required to execute one endpoint."""

    endpoint_id: str
    contract_version: str
    source_table_role: SourceTableRole
    producer_property_id: str
    required_columns_by_variant: tuple[tuple[str, tuple[str, ...]], ...]
    valid_empty: bool
    required_evidence: tuple[EndpointEvidenceRequirement, ...]
    # Absent for endpoints whose every source row is a valid observation --
    # a per-cilium scalar, or a per-field summary whose row is the field.
    row_eligibility: RowEligibility | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint_id", require_text(self.endpoint_id, "endpoint_id"))
        object.__setattr__(
            self,
            "contract_version",
            require_text(self.contract_version, "contract_version"),
        )
        object.__setattr__(
            self,
            "producer_property_id",
            require_text(self.producer_property_id, "producer_property_id"),
        )
        if self.source_table_role not in _SOURCE_TABLE_ROLES:
            raise ValueError(
                f"source_table_role must be one of {sorted(_SOURCE_TABLE_ROLES)}, "
                f"got {self.source_table_role!r}"
            )
        if not isinstance(self.valid_empty, bool):
            raise TypeError("valid_empty must be a bool")

        normalized_variants: list[tuple[str, tuple[str, ...]]] = []
        seen_variants: set[str] = set()
        for raw_variant, raw_columns in self.required_columns_by_variant:
            variant = require_text(raw_variant, "capability variant")
            if variant in seen_variants:
                raise ValueError(f"duplicate capability variant {variant!r}")
            columns = tuple(raw_columns)
            if not columns:
                raise ValueError(f"capability variant {variant!r} requires columns")
            for index, column in enumerate(columns):
                require_text(column, f"required_columns[{variant!r}][{index}]")
            seen_variants.add(variant)
            normalized_variants.append((variant, columns))
        if not normalized_variants:
            raise ValueError("required_columns_by_variant must be non-empty")
        object.__setattr__(self, "required_columns_by_variant", tuple(normalized_variants))

        evidence = tuple(self.required_evidence)
        if len(evidence) != len(set(evidence)):
            raise ValueError("required_evidence must not contain duplicates")
        unknown_evidence = set(evidence) - _EVIDENCE_REQUIREMENTS
        if unknown_evidence:
            raise ValueError(
                f"unknown endpoint evidence requirements: {sorted(unknown_evidence)}"
            )
        object.__setattr__(self, "required_evidence", evidence)

        if self.row_eligibility is not None:
            if not isinstance(self.row_eligibility, RowEligibility):
                raise TypeError("row_eligibility must be a RowEligibility")
            # The deciding column has to be one the variant already requires, or
            # a run could satisfy the declaration and still arrive without the
            # column the filter reads.
            declared_columns = {
                column for _variant, columns in self.required_columns_by_variant for column in columns
            }
            if self.row_eligibility.column not in declared_columns:
                raise ValueError(
                    f"row_eligibility column {self.row_eligibility.column!r} must appear "
                    "in every capability variant's required columns"
                )
            for variant, columns in self.required_columns_by_variant:
                if self.row_eligibility.column not in columns:
                    raise ValueError(
                        f"capability variant {variant!r} omits row_eligibility column "
                        f"{self.row_eligibility.column!r}"
                    )

    @property
    def contract_fingerprint(self) -> str:
        """Return a deterministic fingerprint of the executable declaration."""

        return fingerprint_payload(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "endpoint_id": self.endpoint_id,
            "contract_version": self.contract_version,
            "source_table_role": self.source_table_role,
            "producer_property_id": self.producer_property_id,
            "required_columns_by_variant": {
                variant: list(columns)
                for variant, columns in self.required_columns_by_variant
            },
            "valid_empty": self.valid_empty,
            "required_evidence": list(self.required_evidence),
            "row_eligibility": (
                None if self.row_eligibility is None else self.row_eligibility.to_dict()
            ),
        }

    def capability_variant_for(self, request: EndpointCapabilityRequest) -> str:
        self._require_matching_request(request)
        policy = request.ciliation_edge_policy
        if policy == "include_edge_touching_nuclei":
            variant = "edge_included"
        elif policy == "exclude_edge_touching_nuclei":
            variant = "edge_excluded"
        else:
            variant = "default"
        if variant not in dict(self.required_columns_by_variant):
            raise ValueError(
                f"endpoint {self.endpoint_id!r} does not declare capability variant "
                f"{variant!r}"
            )
        return variant

    def required_columns_for(
        self,
        request: EndpointCapabilityRequest,
    ) -> tuple[str, ...]:
        variant = self.capability_variant_for(request)
        return dict(self.required_columns_by_variant)[variant]

    def _require_matching_request(self, request: EndpointCapabilityRequest) -> None:
        if request.endpoint_id != self.endpoint_id:
            raise ValueError(
                f"request endpoint {request.endpoint_id!r} does not match declaration "
                f"{self.endpoint_id!r}"
            )


@dataclass(frozen=True)
class EndpointValueLabel:
    """The name and physical unit one endpoint's values are reported under.

    The label names the axis of every figure drawn from the endpoint and is
    written into the exported analysis record; the unit symbol is what a
    reported difference or confidence interval is expressed in. Without them
    a reader cannot tell an arclength from a detector sum.

    ``unit_symbol`` is ``None`` for a dimensionless quantity and is never a
    placeholder string: a ratio of two lengths has no unit, which is not the
    same as an unknown one.
    """

    endpoint_id: str
    value_label: str
    unit_symbol: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint_id", require_text(self.endpoint_id, "endpoint_id"))
        object.__setattr__(self, "value_label", require_text(self.value_label, "value_label"))
        if self.unit_symbol is not None:
            object.__setattr__(
                self,
                "unit_symbol",
                require_text(self.unit_symbol, "unit_symbol"),
            )


# The per-cilium scalars a cohort comparison may take as an endpoint, each
# paired with the label and unit its values are reported under and with
# whether the quantity carries micrometres.
#
# Each is one column of ``per_cilium.csv`` produced by one estimator, so
# they share a table role, a single unconditional capability variant, and
# the same tolerance for a sample in which no cilium was measured.
# Dimension decides the evidence: a value expressed in micrometres is
# meaningless without a pixel-size calibration, while one in detector units
# or a ratio of two lengths is not. None of them consults parent links or a
# nucleus denominator.
#
# Two intensity quantities here carry micrometres:
# ``integrated_intensity_on_centerline_au_um`` integrates over the
# centerline's physical arclength, and the background-subtracted total per
# micrometre divides by the cilium's physical length. The within-mask
# reductions sum or average detector values over mask pixels and carry no
# length.
#
# The background-subtracted intensities take a local background off before
# reducing, so a field-to-field change of additive offset does not move them.
# Apart from the total per micrometre they are in detector units.
#
# Unit symbol and calibration evidence restate each other, and a test holds
# them to it: a unit naming micrometres must require a calibration, and one
# that does not must not.
#
# A cilium has two lengths. The tip-to-tip length runs from one edge of the
# mask to the other, the extent a line drawn by hand over the visible signal
# covers, and is reported as the cilium's length. The centerline length is
# the arclength of the traced centre line alone, which ends inside the mask
# about half its width short of each end; it is reported under its own name
# so the two are never read as one quantity.
TIP_TO_TIP_LENGTH_ENDPOINT_ID = "tip_to_tip_length_um"
CENTERLINE_LENGTH_ENDPOINT_ID = "length_um"
CILIUM_LENGTH_ENDPOINT_IDS: tuple[str, ...] = (
    TIP_TO_TIP_LENGTH_ENDPOINT_ID,
    CENTERLINE_LENGTH_ENDPOINT_ID,
)
"""The per-cilium lengths a comparison may take as an endpoint, the cilium's length first."""

_PER_CILIUM_SCALAR_ENDPOINTS: tuple[tuple[str, str, str | None, bool], ...] = (
    (TIP_TO_TIP_LENGTH_ENDPOINT_ID, "Cilium length (µm)", "µm", True),
    (CENTERLINE_LENGTH_ENDPOINT_ID, "Centerline length (µm)", "µm", True),
    ("straightness_dimensionless", "Straightness", None, False),
    ("mean_intensity_on_centerline_au", "Centerline mean intensity (AU)", "AU", False),
    (
        "integrated_intensity_on_centerline_au_um",
        "Centerline integral (AU·µm)",
        "AU·µm",
        True,
    ),
    ("min_intensity_within_mask_au", "Mask minimum intensity (AU)", "AU", False),
    ("max_intensity_within_mask_au", "Mask maximum intensity (AU)", "AU", False),
    ("mean_intensity_within_mask_au", "Mask mean intensity (AU)", "AU", False),
    ("median_intensity_within_mask_au", "Mask median intensity (AU)", "AU", False),
    ("std_intensity_within_mask_au", "Mask intensity SD (AU)", "AU", False),
    ("integrated_intensity_au", "Mask integrated intensity (AU)", "AU", False),
    ("top_10pct_mean_intensity_au", "Mask top-decile mean (AU)", "AU", False),
    (
        "total_intensity_grown_region_subtracted_au",
        "Background-subtracted total (AU)",
        "AU",
        False,
    ),
    (
        "total_intensity_subtracted_per_um_au_per_um",
        "Background-subtracted total per µm (AU/µm)",
        "AU/µm",
        True,
    ),
    (
        "mean_intensity_within_mask_subtracted_au",
        "Background-subtracted mask mean (AU)",
        "AU",
        False,
    ),
    (
        "median_intensity_within_mask_subtracted_au",
        "Background-subtracted mask median (AU)",
        "AU",
        False,
    ),
    (
        "max_intensity_within_mask_subtracted_au",
        "Background-subtracted mask maximum (AU)",
        "AU",
        False,
    ),
    # The scale-free intensity scalars divide out detector gain, so a value
    # is comparable across acquisitions without normalization. Each ratio is
    # named for the quotient it holds, numerator first, and is taken on the
    # signal above the cilium's local background: the tip-window mean over
    # the base-window mean, and the end windows of fixed length over the
    # shaft median or the neck window beside the tip.
    ("tip_to_base_ratio", "Tip-to-base intensity ratio", None, False),
    ("intensity_end_disparity_ratio", "End-disparity intensity ratio", None, False),
    ("intensity_cv", "Intensity coefficient of variation", None, False),
    ("tip_to_shaft_ratio", "Tip ÷ shaft intensity", None, False),
    ("base_to_shaft_ratio", "Base ÷ shaft intensity", None, False),
    ("tip_to_neck_ratio", "Tip ÷ neck intensity", None, False),
)

# The per-object nucleus morphology scalars a cohort comparison may take as
# an endpoint. Each is one column of ``per_nucleus.csv`` describing the shape
# of a single nucleus, so they share a table role and a reducer.
#
# All five are computed on the nucleus's *visible* region, so a nucleus
# meeting the field-of-view boundary yields a truncated shape: its area is
# the in-frame part, its second-moment axes are the truncated region's, and
# its solidity is biased toward 1 because a shape cut by a straight boundary
# is more convex than the whole nucleus. That bias is not a constant a
# comparison differences away -- the fraction of nuclei meeting the boundary
# rises with nucleus size relative to field size, so it varies with the very
# quantity under test. These endpoints therefore declare only the
# edge-excluded variant, filtering rows on the ``nucleus_touches_image_edge``
# column every row carries, and a request naming
# ``include_edge_touching_nuclei`` has no variant to resolve to.
#
# Dimension decides the evidence as for the per-cilium scalars: an area in
# square micrometres and an axis length in micrometres are meaningless
# without a pixel size, while eccentricity and solidity are ratios of like
# quantities. Neither parent links nor a nucleus denominator is consulted.
_NUCLEUS_MORPHOLOGY_ENDPOINTS: tuple[tuple[str, str, str | None, bool], ...] = (
    ("nucleus_visible_area_um2", "Nucleus visible area (µm²)", "µm²", True),
    ("nucleus_axis_major_length_um", "Nucleus major axis (µm)", "µm", True),
    ("nucleus_axis_minor_length_um", "Nucleus minor axis (µm)", "µm", True),
    ("nucleus_eccentricity", "Nucleus eccentricity", None, False),
    ("nucleus_solidity", "Nucleus solidity", None, False),
)

# The row column whose value decides whether a nucleus is wholly in frame.
NUCLEUS_EDGE_CONTACT_COLUMN = "nucleus_touches_image_edge"

# The row column marking a fixed-radius neighbour count whose counting disc was
# wholly inside the imaged field.
LOCAL_COUNT_BORDER_ELIGIBLE_COLUMN = "local_nucleus_count_border_eligible"

# The two spatial nucleus quantities are not independent per-object properties:
# each depends on where the other nuclei are, including nuclei outside the
# imaged field, and excluding edge-touching nuclei repairs neither, because a
# nucleus wholly in frame can still have its nearest neighbour just outside it.
#
# The fixed-radius count admits an exact rule. A nucleus whose centroid lies at
# least the counting radius from the frame encloses its whole counting disc, so
# the count equals the one a wider field would report. Eligibility depends on
# position alone, never on the count, so restricting to eligible nuclei does not
# select on the quantity being compared. Only that variant is declared.
#
# The nearest-neighbour distance admits no such per-nucleus rule. The condition
# that marks a distance correct -- that the nearest visible neighbour is closer
# than the frame -- selects on the distance being measured, discarding the large
# values, so averaging the survivors understates the mean. The correction is a
# field-level survival estimate over all the nuclei, so the endpoint reads from
# the per-field summary. The uncorrected per-nucleus column remains in the
# export as a measured value; it is not an endpoint.
_LOCAL_NUCLEUS_COUNT_VALUE_LABEL = EndpointValueLabel(
    endpoint_id="local_nucleus_count_within_radius",
    value_label="Neighbouring nuclei within radius",
    unit_symbol=None,
)

_EDGE_CORRECTED_NEIGHBOUR_DISTANCE_VALUE_LABEL = EndpointValueLabel(
    endpoint_id="edge_corrected_mean_nearest_neighbour_nucleus_distance_um",
    value_label="Nearest-neighbour nucleus distance (µm)",
    unit_symbol="µm",
)

_PERCENT_CILIATED_VALUE_LABEL = EndpointValueLabel(
    endpoint_id="percent_ciliated",
    value_label="Ciliated nuclei (%)",
    unit_symbol="%",
)

_CILIA_PER_100_NUCLEI_VALUE_LABEL = EndpointValueLabel(
    endpoint_id="cilia_per_100_nuclei",
    value_label="Cilia per 100 nuclei",
    unit_symbol=None,
)


def _per_cilium_scalar_declaration(
    endpoint_id: str,
    *,
    carries_micrometres: bool,
) -> AnalysisEndpointDeclaration:
    """Declare one per-cilium scalar endpoint, its evidence set by dimension."""

    evidence: tuple[EndpointEvidenceRequirement, ...] = (
        ("calibration", "source_provenance") if carries_micrometres else ("source_provenance",)
    )
    return AnalysisEndpointDeclaration(
        endpoint_id=endpoint_id,
        contract_version="1.0.0",
        source_table_role="per_cilium",
        producer_property_id=endpoint_id,
        required_columns_by_variant=(("default", (endpoint_id,)),),
        valid_empty=True,
        required_evidence=evidence,
    )


def _nucleus_morphology_declaration(
    endpoint_id: str,
    *,
    carries_micrometres: bool,
) -> AnalysisEndpointDeclaration:
    """Declare one nucleus morphology endpoint, edge-excluded only.

    The single declared variant is what refuses a truncated shape: with no
    ``default`` and no ``edge_included`` entry, a request that does not
    exclude edge-touching nuclei has no variant to resolve to.
    """

    evidence: tuple[EndpointEvidenceRequirement, ...] = (
        ("calibration", "source_provenance") if carries_micrometres else ("source_provenance",)
    )
    return AnalysisEndpointDeclaration(
        endpoint_id=endpoint_id,
        contract_version="1.0.0",
        source_table_role="per_nucleus",
        producer_property_id=endpoint_id,
        required_columns_by_variant=(
            ("edge_excluded", (endpoint_id, NUCLEUS_EDGE_CONTACT_COLUMN)),
        ),
        valid_empty=True,
        required_evidence=evidence,
        row_eligibility=RowEligibility(
            column=NUCLEUS_EDGE_CONTACT_COLUMN,
            eligible_when=False,
        ),
    )


_ENDPOINT_DECLARATIONS = (
    *(
        _per_cilium_scalar_declaration(
            endpoint_id,
            carries_micrometres=carries_micrometres,
        )
        for endpoint_id, _label, _unit, carries_micrometres in _PER_CILIUM_SCALAR_ENDPOINTS
    ),
    *(
        _nucleus_morphology_declaration(
            endpoint_id,
            carries_micrometres=carries_micrometres,
        )
        for endpoint_id, _label, _unit, carries_micrometres in _NUCLEUS_MORPHOLOGY_ENDPOINTS
    ),
    AnalysisEndpointDeclaration(
        endpoint_id="local_nucleus_count_within_radius",
        contract_version="1.0.0",
        source_table_role="per_nucleus",
        producer_property_id="local_nucleus_count_within_radius",
        # One unconditional variant, not a pair the caller chooses between. The
        # border rule is not a policy with a defensible alternative: a count
        # taken nearer the frame than its own radius is measured over a
        # truncated disc, so there is nothing for a user to select.
        required_columns_by_variant=(
            (
                "default",
                (
                    "local_nucleus_count_within_radius",
                    LOCAL_COUNT_BORDER_ELIGIBLE_COLUMN,
                ),
            ),
        ),
        row_eligibility=RowEligibility(
            column=LOCAL_COUNT_BORDER_ELIGIBLE_COLUMN,
            eligible_when=True,
        ),
        valid_empty=True,
        # A count is a dimensionless tally, so no pixel size is needed to
        # interpret it -- but the radius that defines it is a physical length,
        # and a count taken at one radius is not comparable with a count taken
        # at another. Calibration is required for that reason rather than for
        # the count's own unit.
        required_evidence=("calibration", "source_provenance"),
    ),
    AnalysisEndpointDeclaration(
        endpoint_id="edge_corrected_mean_nearest_neighbour_nucleus_distance_um",
        contract_version="1.0.0",
        source_table_role="per_field_summary",
        producer_property_id=(
            "edge_corrected_mean_nearest_neighbour_nucleus_distance_um"
        ),
        required_columns_by_variant=(
            (
                "default",
                (
                    "edge_corrected_mean_nearest_neighbour_nucleus_distance_um",
                    "edge_corrected_neighbour_distance_complete_count",
                    "edge_corrected_neighbour_distance_censored_count",
                ),
            ),
        ),
        valid_empty=True,
        required_evidence=("calibration", "source_provenance"),
    ),
    AnalysisEndpointDeclaration(
        endpoint_id="percent_ciliated",
        contract_version="1.0.0",
        source_table_role="per_field_summary",
        producer_property_id="percent_ciliated",
        required_columns_by_variant=(
            (
                "edge_included",
                (
                    "ciliated_nucleus_count_edge_included",
                    "total_nuclei_edge_included",
                ),
            ),
            (
                "edge_excluded",
                (
                    "ciliated_nucleus_count_edge_excluded",
                    "total_nuclei_edge_excluded",
                ),
            ),
        ),
        valid_empty=True,
        required_evidence=(
            "source_provenance",
            "parent_link_provenance",
            "nucleus_denominator",
        ),
    ),
    AnalysisEndpointDeclaration(
        endpoint_id="cilia_per_100_nuclei",
        contract_version="1.0.0",
        source_table_role="per_field_summary",
        producer_property_id="cilia_per_100_nuclei",
        required_columns_by_variant=(("default", ("cilia_included", "total_nuclei")),),
        valid_empty=True,
        required_evidence=("source_provenance", "nucleus_denominator"),
    ),
)

ANALYSIS_ENDPOINT_CATALOG: Mapping[str, AnalysisEndpointDeclaration] = MappingProxyType(
    {declaration.endpoint_id: declaration for declaration in _ENDPOINT_DECLARATIONS}
)

# Reporting labels for exactly the endpoints the catalog declares. Both
# mappings are built from the same literals above, so an endpoint can
# never become executable without a name and a unit to report it under.
ANALYSIS_ENDPOINT_VALUE_LABELS: Mapping[str, EndpointValueLabel] = MappingProxyType(
    {
        label.endpoint_id: label
        for label in (
            *(
                EndpointValueLabel(
                    endpoint_id=endpoint_id,
                    value_label=value_label,
                    unit_symbol=unit_symbol,
                )
                for endpoint_id, value_label, unit_symbol, _calibrated in (
                    *_PER_CILIUM_SCALAR_ENDPOINTS,
                    *_NUCLEUS_MORPHOLOGY_ENDPOINTS,
                )
            ),
            _PERCENT_CILIATED_VALUE_LABEL,
            _CILIA_PER_100_NUCLEI_VALUE_LABEL,
            _LOCAL_NUCLEUS_COUNT_VALUE_LABEL,
            _EDGE_CORRECTED_NEIGHBOUR_DISTANCE_VALUE_LABEL,
        )
    }
)


def is_signal_marker_endpoint(endpoint_id: str) -> bool:
    """Whether ``endpoint_id`` is a scale-free scalar of a declared signal marker.

    The segmentation channel's own three scalars are static catalog entries.
    A further marker profiled along the same centerline writes the same three
    under a marker-suffixed column, and a run's manifest names which markers
    it profiled, so those endpoints are declared on demand rather than listed.
    """

    return parse_signal_scalar_column(endpoint_id) is not None


def _signal_marker_declaration(endpoint_id: str) -> AnalysisEndpointDeclaration:
    return _per_cilium_scalar_declaration(endpoint_id, carries_micrometres=False)


def _signal_marker_value_label(endpoint_id: str) -> EndpointValueLabel:
    # Local import: the marker library reads YAML from the knowledge package
    # and is not a contract this module should load at import time.
    from ciliascope.knowledge.markers import load_marker_library

    parsed = parse_signal_scalar_column(endpoint_id)
    if parsed is None:
        raise KeyError(f"analysis endpoint {endpoint_id!r} has no reporting label")
    scalar_id, marker_id = parsed
    entry = load_marker_library().get(marker_id)
    marker_name = marker_id if entry is None else entry.display_name
    base = ANALYSIS_ENDPOINT_VALUE_LABELS[scalar_id]
    return EndpointValueLabel(
        endpoint_id=endpoint_id,
        value_label=f"{base.value_label} ({marker_name})",
        unit_symbol=None,
    )


def is_marker_within_mask_endpoint(endpoint_id: str) -> bool:
    """Whether ``endpoint_id`` is a within-mask intensity reduction of a declared marker.

    The segmentation channel's own reductions are static catalog entries. A
    further marker reduced over the same mask writes the same reductions
    under a marker-suffixed column, declared on demand like the scale-free
    scalars of a marker profiled along the centerline. The clip value
    and the saturated fraction qualify those reductions and are not
    endpoints.
    """

    parsed = parse_within_mask_scalar_column(endpoint_id)
    return parsed is not None and parsed[0] in WITHIN_MASK_INTENSITY_IDS


def _marker_within_mask_value_label(endpoint_id: str) -> EndpointValueLabel:
    # Local import: the marker library reads YAML from the knowledge package
    # and is not a contract this module should load at import time.
    from ciliascope.knowledge.markers import load_marker_library

    parsed = parse_within_mask_scalar_column(endpoint_id)
    if parsed is None or parsed[0] not in WITHIN_MASK_INTENSITY_IDS:
        raise KeyError(f"analysis endpoint {endpoint_id!r} has no reporting label")
    scalar_id, marker_id = parsed
    entry = load_marker_library().get(marker_id)
    marker_name = marker_id if entry is None else entry.display_name
    base = ANALYSIS_ENDPOINT_VALUE_LABELS[scalar_id]
    return EndpointValueLabel(
        endpoint_id=endpoint_id,
        value_label=f"{base.value_label} ({marker_name})",
        unit_symbol=base.unit_symbol,
    )


# The reporting label of a marker's subtracted total over the segmentation
# channel's, before the marker is named. It has no unsuffixed form: the
# segmentation channel's ratio to itself is one.
_RATIO_VALUE_LABEL = "Background-subtracted total over the cilium channel's"


def is_marker_background_subtracted_endpoint(endpoint_id: str) -> bool:
    """Whether ``endpoint_id`` is a declared marker's subtracted intensity or ratio.

    The segmentation channel's subtracted intensities are static catalog
    entries. A marker writes the same columns under a marker-suffixed name,
    and the ratio of its subtracted total to the segmentation channel's,
    declared on demand like the marker's mask reductions. The background
    statistics, pixel counts, edge fractions and saturated fraction qualify
    those values and are not endpoints, and neither is the raw grown-region
    total.
    """

    parsed = parse_background_subtracted_column(endpoint_id)
    return parsed is not None and (parsed[0] in SUBTRACTED_INTENSITY_IDS or parsed[0] == RATIO_ID)


def _marker_background_subtracted_value_label(endpoint_id: str) -> EndpointValueLabel:
    # Local import: the marker library reads YAML from the knowledge package
    # and is not a contract this module should load at import time.
    from ciliascope.knowledge.markers import load_marker_library

    if not is_marker_background_subtracted_endpoint(endpoint_id):
        raise KeyError(f"analysis endpoint {endpoint_id!r} has no reporting label")
    scalar_id, marker_id = parse_background_subtracted_column(endpoint_id)  # type: ignore[misc]
    entry = load_marker_library().get(marker_id)
    marker_name = marker_id if entry is None else entry.display_name
    if scalar_id == RATIO_ID:
        return EndpointValueLabel(
            endpoint_id=endpoint_id,
            value_label=f"{_RATIO_VALUE_LABEL} ({marker_name})",
            unit_symbol=None,
        )
    base = ANALYSIS_ENDPOINT_VALUE_LABELS[scalar_id]
    return EndpointValueLabel(
        endpoint_id=endpoint_id,
        value_label=f"{base.value_label} ({marker_name})",
        unit_symbol=base.unit_symbol,
    )


def get_analysis_endpoint_declaration(endpoint_id: str) -> AnalysisEndpointDeclaration:
    """Return one executable declaration or fail closed for an unknown endpoint."""

    normalized = require_text(endpoint_id, "endpoint_id")
    if normalized in ANALYSIS_ENDPOINT_CATALOG:
        return ANALYSIS_ENDPOINT_CATALOG[normalized]
    if is_signal_marker_endpoint(normalized):
        return _signal_marker_declaration(normalized)
    if is_marker_within_mask_endpoint(normalized):
        # Detector units carry no length, so no calibration is required.
        return _per_cilium_scalar_declaration(normalized, carries_micrometres=False)
    if is_marker_background_subtracted_endpoint(normalized):
        # Only the total per micrometre carries a length.
        parsed = parse_background_subtracted_column(normalized)
        return _per_cilium_scalar_declaration(
            normalized, carries_micrometres=parsed is not None and parsed[0] == PER_UM_ID
        )
    raise KeyError(f"analysis endpoint {normalized!r} is not executable")


def get_analysis_endpoint_value_label(endpoint_id: str) -> EndpointValueLabel:
    """Return one endpoint's reporting label or fail closed for an unknown one."""

    normalized = require_text(endpoint_id, "endpoint_id")
    if normalized in ANALYSIS_ENDPOINT_VALUE_LABELS:
        return ANALYSIS_ENDPOINT_VALUE_LABELS[normalized]
    if is_signal_marker_endpoint(normalized):
        return _signal_marker_value_label(normalized)
    if is_marker_within_mask_endpoint(normalized):
        return _marker_within_mask_value_label(normalized)
    if is_marker_background_subtracted_endpoint(normalized):
        return _marker_background_subtracted_value_label(normalized)
    raise KeyError(f"analysis endpoint {normalized!r} has no reporting label")


def _endpoint_requires_edge_policy(endpoint_id: str) -> bool:
    """Whether one endpoint can only be resolved with an edge policy named.

    True exactly when the endpoint declares no unconditional ``default``
    variant. An endpoint the catalog does not declare returns False, so a
    request naming a policy for it is refused here rather than accepted and
    then failing at lookup.
    """

    try:
        declaration = get_analysis_endpoint_declaration(endpoint_id)
    except (KeyError, TypeError, ValueError):
        return False
    return not any(variant == "default" for variant, _ in declaration.required_columns_by_variant)


def sole_request_for_endpoint(endpoint_id: str) -> EndpointCapabilityRequest:
    """The one request an endpoint can be run under, when there is only one.

    Most endpoints admit exactly one: a per-cilium scalar takes no edge
    policy, and a nucleus shape declares only the edge-excluded variant, so
    in both cases the request is determined by the declaration rather than
    chosen by a caller. ``percent_ciliated`` declares both edge variants and
    therefore has no sole request; asking for one is refused so a caller
    cannot silently get one policy when the user picks the other.
    """

    declaration = get_analysis_endpoint_declaration(endpoint_id)
    variants = {variant for variant, _ in declaration.required_columns_by_variant}
    if "default" in variants:
        return EndpointCapabilityRequest(endpoint_id=declaration.endpoint_id)
    if variants == {"edge_excluded"}:
        return EndpointCapabilityRequest(
            endpoint_id=declaration.endpoint_id,
            ciliation_edge_policy="exclude_edge_touching_nuclei",
        )
    raise ValueError(
        f"endpoint {endpoint_id!r} declares capability variants {sorted(variants)} "
        "and so has no sole request"
    )


def per_nucleus_scalar_endpoint_ids() -> tuple[str, ...]:
    """The declared per-nucleus scalar endpoints, in catalog order.

    Every endpoint reading ``per_nucleus.csv``, whatever eligibility rule it
    declares. A caller that means the shape descriptors specifically -- the
    ones sharing the edge-excluded contract -- wants
    :func:`nucleus_morphology_endpoint_ids` instead.
    """

    return tuple(
        endpoint_id
        for endpoint_id, declaration in ANALYSIS_ENDPOINT_CATALOG.items()
        if declaration.source_table_role == "per_nucleus"
    )


def nucleus_morphology_endpoint_ids() -> tuple[str, ...]:
    """The per-nucleus shape descriptors, in catalog order.

    These five share one contract: each is computed on the nucleus's visible
    region, so each is invalid for exactly the same rows and declares the
    edge-excluded variant alone. A fixed-radius neighbour count also reads
    ``per_nucleus.csv`` but is not a shape and is gated on a different column,
    so it is not one of these.
    """

    return tuple(endpoint_id for endpoint_id, _label, _unit, _um in _NUCLEUS_MORPHOLOGY_ENDPOINTS)


__all__ = [
    "ANALYSIS_ENDPOINT_CATALOG",
    "ANALYSIS_ENDPOINT_VALUE_LABELS",
    "CENTERLINE_LENGTH_ENDPOINT_ID",
    "CILIUM_LENGTH_ENDPOINT_IDS",
    "LOCAL_COUNT_BORDER_ELIGIBLE_COLUMN",
    "NUCLEUS_EDGE_CONTACT_COLUMN",
    "AnalysisEndpointDeclaration",
    "CiliationEdgePolicy",
    "EndpointCapabilityRequest",
    "EndpointEvidenceRequirement",
    "EndpointValueLabel",
    "RowEligibility",
    "SourceTableRole",
    "TIP_TO_TIP_LENGTH_ENDPOINT_ID",
    "get_analysis_endpoint_declaration",
    "get_analysis_endpoint_value_label",
    "is_marker_background_subtracted_endpoint",
    "is_marker_within_mask_endpoint",
    "is_signal_marker_endpoint",
    "nucleus_morphology_endpoint_ids",
    "per_nucleus_scalar_endpoint_ids",
    "sole_request_for_endpoint",
]
