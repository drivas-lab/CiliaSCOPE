"""Contracts for measurement estimators and profiles.

A measurement profile is one complete choice of estimator for each of the
17 measurable quantities that define a cilium in the output table.
`MeasurementEstimator` is the declarative binding (estimator id, parameter
payload, and semantic version) for a single quantity. `MeasurementProfile`
holds exactly one estimator per quantity and serializes to YAML as a
fingerprintable scientific record.

Unit conventions follow the project's measurement semantics: `_um` for
lengths, `_um2` for areas, `_per_um` for curvatures, `_deg` for angles,
`_px` for pixel-space coordinates, `_au` for detector-intensity
arbitrary units, and no suffix for dimensionless quantities. Per-cilium
CSV rows are profile-derived runtime products assembled in
`ciliascope.measurement.sample_measurement`, not a fixed dataclass contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from dataclasses import dataclass, field, replace
from typing import Literal

from .serde import (
    ContractMixin,
    fingerprint_payload,
)
from .validators import (
    require_finite,
    require_non_empty_text,
    require_real_number,
)
from .measurement_roles import (
    MeasurementRoleBinding,
    refuse_unread_profile_settings,
    validate_role_binding_shape,
)
from .sample_package import PARENT_LINK_ASSIGNMENT_SOURCES

Quantity = Literal[
    "skeleton_path",
    "length",
    "curvature",
    "width",
    "tangent",
    "intensity_profile",
    "tip_base",
    "orientation",
    "distribution_shape",
    "area_um2",
    "perimeter_um",
    "form_factor",
    "eccentricity",
    "axis_major_length_um",
    "axis_minor_length_um",
    "intensity_within_mask",
    "background_subtracted_intensity",
]


# The estimator id a profile uses to declare that it does not measure a
# quantity at all. Its builder raises if the runtime ever tries to run it.
NOT_MEASURED_ESTIMATOR_ID = "not_measured"


ALL_QUANTITIES: tuple[str, ...] = (
    "skeleton_path",
    "length",
    "curvature",
    "width",
    "tangent",
    "intensity_profile",
    "tip_base",
    "orientation",
    "distribution_shape",
    "area_um2",
    "perimeter_um",
    "form_factor",
    "eccentricity",
    "axis_major_length_um",
    "axis_minor_length_um",
    "intensity_within_mask",
    "background_subtracted_intensity",
)

# Per-coordinate profile properties: measurements summarized as a value at
# each arclength coordinate along the cilium rather than as one scalar per
# cilium. A pointwise-profile analysis family compares these along the
# arclength axis and corrects across coordinates; a scalar family compares
# one value per cilium. This is the single source of truth for which
# measurement properties carry a profile shape; both the cohort-manifest
# analysis_shape validation and the profile-comparison figure read it.
PROFILE_METRIC_PROPERTIES: frozenset[str] = frozenset(
    {
        "intensity_along_arclength",
        "curvature_along_arclength",
        "width_along_arclength",
    }
)

PARENT_ASSIGNMENT_SOURCES: tuple[str, ...] = tuple(
    sorted(PARENT_LINK_ASSIGNMENT_SOURCES)
)
"""Every parent-assignment source a measurement profile may name.

Derived from the ``ParentLink`` contract's own set rather than restated, so a
source added there is immediately nameable by a profile. Order is alphabetical
and carries no meaning; consumers test membership.
"""

CiliationUnresolvedParentPolicy = Literal["excluded_from_numerator"]
CiliationMultiplePerNucleusPolicy = Literal["numerator_once"]


@dataclass(frozen=True)
class CiliationEligibilityPolicy:
    """Profile-owned rules for reducing cilium parentage to ciliated nuclei.

    The same policy decides the field's ``percent_ciliated`` and each nucleus
    row's ``ciliation_state``.

    Attributes
    ----------
    accepted_parent_assignment_sources : tuple[str, ...]
        The parent-assignment sources whose links count; a source not named
        here is not eligible. A ``proximity_predicted`` link additionally
        requires its explicit prediction-confidence value. Non-empty, unique, drawn
        from :data:`PARENT_ASSIGNMENT_SOURCES`. ``model_cascade`` and
        ``model_cascade_demoted`` are named together or not at all, and
        ``proximity_predicted_demoted`` only with ``proximity_predicted``.
    unresolved_parent_policy : CiliationUnresolvedParentPolicy
        Always ``excluded_from_numerator``: a cilium whose parentage cannot
        be resolved links no nucleus and is counted apart from the rate.
    multiple_cilia_per_nucleus_policy : CiliationMultiplePerNucleusPolicy
        Always ``numerator_once``: several eligible cilia linked to one
        nucleus contribute one numerator count.
    """

    accepted_parent_assignment_sources: tuple[str, ...]
    unresolved_parent_policy: CiliationUnresolvedParentPolicy
    multiple_cilia_per_nucleus_policy: CiliationMultiplePerNucleusPolicy

    def __post_init__(self) -> None:
        sources = tuple(self.accepted_parent_assignment_sources)
        if not sources:
            raise ValueError("accepted_parent_assignment_sources must contain at least one source")
        if any(not isinstance(source, str) or not source.strip() for source in sources):
            raise TypeError("accepted_parent_assignment_sources must contain non-empty strings")
        duplicate_sources = sorted(source for source in set(sources) if sources.count(source) > 1)
        if duplicate_sources:
            raise ValueError(
                f"accepted_parent_assignment_sources contains duplicates: {duplicate_sources}"
            )
        unknown_sources = sorted(set(sources) - set(PARENT_ASSIGNMENT_SOURCES))
        if unknown_sources:
            raise ValueError(
                f"accepted_parent_assignment_sources contains unknown sources: {unknown_sources}"
            )
        # The solitary-cilium rule withdraws the parent of every duplicate
        # cilium on a shared nucleus, marking it model_cascade_demoted. A
        # withdrawal is the shadow of a surviving assignment, so the two are
        # one cardinality outcome and must be accepted or excluded together:
        # naming the assignment alone blanks the rate on every confluent
        # field, and naming the withdrawal alone counts it while its
        # surviving links go uncounted.
        cascade_pair = frozenset({"model_cascade", "model_cascade_demoted"})
        present_cascade = cascade_pair & set(sources)
        if present_cascade and present_cascade != cascade_pair:
            named = next(iter(present_cascade))
            missing = next(iter(cascade_pair - present_cascade))
            raise ValueError(
                f"accepted_parent_assignment_sources names '{named}' without its cardinality "
                f"partner '{missing}'; a cascade assignment and the duplicate the "
                "solitary-cilium rule withdrew must be accepted together"
            )
        # The proximity pair is one-directional. A withdrawn proximity parent
        # is the shadow of a surviving proximity assignment, so admitting the
        # withdrawal without the assignment would count a cilium whose partner
        # goes uncounted. The other direction is a legitimate choice: a profile
        # naming only ``proximity_predicted`` treats a withdrawn parent as
        # unresolved, which leaves the numerator and enters the field's
        # unresolved share rather than misstating the rate.
        if (
            "proximity_predicted_demoted" in sources
            and "proximity_predicted" not in sources
        ):
            raise ValueError(
                "accepted_parent_assignment_sources names 'proximity_predicted_demoted' "
                "without 'proximity_predicted'; a withdrawn proximity parent cannot be "
                "accepted without the assignments it was withdrawn from"
            )
        if self.unresolved_parent_policy != "excluded_from_numerator":
            raise ValueError("unresolved_parent_policy must be 'excluded_from_numerator'")
        if self.multiple_cilia_per_nucleus_policy != "numerator_once":
            raise ValueError("multiple_cilia_per_nucleus_policy must be 'numerator_once'")
        object.__setattr__(self, "accepted_parent_assignment_sources", sources)

    @classmethod
    def workflow_default(cls) -> CiliationEligibilityPolicy:
        """Return the default policy for profiles that do not state one.

        Admits the two reviewed sources, the proximity prediction at either
        confidence, the cascade's own assignment, and a cascade assignment the
        solitary-cilium rule withdrew. ``model_cascade`` is admitted because a
        package built straight from a cascade run carries no other parent
        source, so excluding it would blank ``percent_ciliated`` on every
        unreviewed predicted package whose parentage was in fact fully
        resolved; the source stays on each per-cilium row, so a reader can
        still tell which rate rests on machine assignment.
        ``model_cascade_demoted`` is admitted for the same reason, and it
        contributes nothing to the numerator, so it cannot inflate a rate.

        ``proximity_assigned`` and ``model`` stay out: both are carried
        through from a surface that records what was assigned elsewhere, so
        their presence does not establish that the field's parentage was
        accounted for.
        """

        return cls(
            accepted_parent_assignment_sources=(
                "annotator",
                "orphan",
                "proximity_predicted",
                "proximity_predicted_demoted",
                "model_cascade",
                "model_cascade_demoted",
            ),
            unresolved_parent_policy="excluded_from_numerator",
            multiple_cilia_per_nucleus_policy="numerator_once",
        )

    def require_compatible_with(self, object_cardinality: str) -> None:
        """Refuse an object type this numerator rule would under-count.

        ``object_cardinality`` is the declaration the sample package carries.
        ``numerator_once`` counts each ciliated nucleus once, giving the
        fraction of nuclei bearing a cilium: meaningful for solitary primary
        cilia and bounded by 100%. On material declared multiciliated it still
        returns a number, silently dropping every cilium after the first on
        each nucleus, and a column labelled ``percent_ciliated`` would carry
        that into a figure with nothing marking the loss. The check is
        one-directional because ``numerator_once`` is the only numerator rule;
        no policy over-counts solitary cilia.
        """

        if (
            object_cardinality == "multiple_per_nucleus"
            and self.multiple_cilia_per_nucleus_policy == "numerator_once"
        ):
            raise ValueError(
                "measurement profile declares "
                "ciliation_eligibility.multiple_cilia_per_nucleus_policy="
                "'numerator_once', which counts each ciliated nucleus once, "
                "but the sample package declares object_cardinality="
                "'multiple_per_nucleus'. Counting once over multiciliated "
                "material would drop every cilium after the first on each "
                "nucleus and report the result as percent_ciliated. No "
                "numerator rule for multiciliated material exists yet, so "
                "this combination has no correct answer and is refused."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted_parent_assignment_sources": list(self.accepted_parent_assignment_sources),
            "unresolved_parent_policy": self.unresolved_parent_policy,
            "multiple_cilia_per_nucleus_policy": (self.multiple_cilia_per_nucleus_policy),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> CiliationEligibilityPolicy:
        required = {
            "accepted_parent_assignment_sources",
            "unresolved_parent_policy",
            "multiple_cilia_per_nucleus_policy",
        }
        actual = set(payload)
        if actual != required:
            missing = sorted(required - actual)
            extra = sorted(actual - required)
            raise ValueError(
                "ciliation_eligibility must contain exactly "
                f"{sorted(required)}; missing={missing}, extra={extra}"
            )
        raw_sources = payload["accepted_parent_assignment_sources"]
        if not isinstance(raw_sources, (list, tuple)):
            raise TypeError(
                "ciliation_eligibility.accepted_parent_assignment_sources must be a list"
            )
        return cls(
            accepted_parent_assignment_sources=tuple(raw_sources),
            unresolved_parent_policy=payload["unresolved_parent_policy"],  # type: ignore[arg-type]
            multiple_cilia_per_nucleus_policy=payload["multiple_cilia_per_nucleus_policy"],  # type: ignore[arg-type]
        )


# How the base end of a cilium was determined, recorded once per cilium. Each
# value names the evidence, never the estimator that happened to supply it:
#
# - basal_body: a basal-body point a person placed or accepted. The basal body
#   is the cilium's base, so the end nearer it is the base by observation.
# - model: a base point a trained base head predicted from the cilium and
#   nucleus channels, which no person has reviewed. It is read from the
#   specimen's image, so it determines the base from the specimen, but it is a
#   model's reading and can be wrong where an accepted point would not be.
# - nucleus: the end nearer the parent nucleus, inferred from the convention
#   that the basal body docks at the nucleus's apical pole.
# - fallback_lex: neither end was told apart, and the coordinate order chose.
#
# Two estimators reaching the same conclusion from the same evidence record the
# same value, so the column stays comparable across profiles that requested
# different quantities, and a reader who wants only reviewed orientations keeps
# the basal_body rows.
BASE_DESIGNATION_SOURCES: tuple[str, ...] = (
    "nucleus",
    "basal_body",
    "model",
    "fallback_lex",
)

# The one source that does not determine the base from the specimen. It is a
# deterministic tie-break on coordinate order, used when the registered
# tip/base estimator could not discriminate the two centerline endpoints.
FALLBACK_BASE_DESIGNATION_SOURCE = "fallback_lex"

# Every source that does determine the base from the specimen. Quantities that
# depend on which endpoint is the base (the base-to-tip direction, and any
# distance measured from the base) are interpretable only over these. Derived
# here rather than restated per call site, so a source added above joins the
# biological set in one edit.
BIOLOGICAL_BASE_DESIGNATION_SOURCES: frozenset[str] = frozenset(
    BASE_DESIGNATION_SOURCES
) - frozenset({FALLBACK_BASE_DESIGNATION_SOURCE})


# Profile-independent per-row outlier-filter columns. When present in a
# per-cilium CSV, the readers that compare or summarize measured objects (the
# analysis comparison step, the Compare engine's reducers and the measurement
# results view) drop rows whose outlier_status is anything other than "ok"; a
# table without the column is read whole. No stage of this tool writes these
# columns: a CSV carrying them was flagged elsewhere, in this form.
#
# outlier_status values:
#   "ok"                  -- not flagged
#   "outlier:<axis>"      -- flagged by exactly one axis criterion
#   "outlier:multi"       -- flagged by two or more axis criteria
#
# outlier_distances is a YAML-encoded mapping axis -> signed distance from
# the median in scaled-MAD units. The literal string "{}" (or any empty
# mapping) means no axis evaluated; the row was either not subject to a
# criterion or its transformed value was non-finite.
OUTLIER_STATUS_COLUMN = "outlier_status"
OUTLIER_DISTANCES_COLUMN = "outlier_distances"

# The row-exclusion column every per-cilium and per-nucleus table carries. A
# row stays in the table whatever happens to it; this cell says whether the
# row's object is left out of every statistic computed over the table, and
# why. Empty means included. Otherwise it holds one or more reasons joined by
# EXCLUSION_REASON_SEPARATOR, each "<kind>:<detail>":
#
#   "edge:top", "edge:bottom", "edge:left", "edge:right"
#       the object touches an image edge the measurement profile excludes
#       (field_aggregator.excluded_edges); an object touching two excluded
#       edges carries both, in that order
#   "size:below_minimum_nucleus_diameter"
#       a nucleus smaller than the profile's minimum nucleus diameter
#       (field_aggregator.minimum_nucleus_diameter_um), which the field does
#       not count as a cell
#   "size:below_minimum_cilium_length"
#       a cilium whose measured length_um is under the profile's minimum
#       cilium length (field_aggregator.minimum_cilium_length_um), which the
#       field does not count as a cilium
#   "size:cilium_length_not_measured"
#       a cilium the profile's minimum cilium length could not judge, because
#       its length was not measured (an untraceable centerline, a failed
#       length estimate); without a length it cannot be shown to reach the
#       minimum, so the field does not count it either
#
# Every reason kind shares this one cell rather than taking a column of its
# own, so a reader has one place to look. A table without the column reads as
# every row included.
EXCLUDED_BY_COLUMN = "excluded_by"
EXCLUSION_REASON_SEPARATOR = ";"
BELOW_MINIMUM_NUCLEUS_DIAMETER_REASON = "size:below_minimum_nucleus_diameter"
BELOW_MINIMUM_CILIUM_LENGTH_REASON = "size:below_minimum_cilium_length"
CILIUM_LENGTH_NOT_MEASURED_REASON = "size:cilium_length_not_measured"
# The reasons that say an object is not counted as a cilium at all, as opposed
# to a counted cilium whose measurements are left out (an excluded image edge,
# an outlier flag). A cilium carrying one of these ciliates no nucleus.
NOT_A_COUNTED_CILIUM_REASONS: frozenset[str] = frozenset(
    {BELOW_MINIMUM_CILIUM_LENGTH_REASON, CILIUM_LENGTH_NOT_MEASURED_REASON}
)

STABLE_MEASUREMENT_COLUMNS: frozenset[str] = frozenset(
    {
        OUTLIER_STATUS_COLUMN,
        OUTLIER_DISTANCES_COLUMN,
        EXCLUDED_BY_COLUMN,
    }
)

# The four sides of the image, in the order an exclusion names them.
IMAGE_EDGES: tuple[str, ...] = ("top", "bottom", "left", "right")


def edge_exclusion_reasons(
    touched_edges: Mapping[str, bool], excluded_edges: tuple[str, ...]
) -> str | None:
    """The ``excluded_by`` value for an object touching ``touched_edges``.

    ``touched_edges`` maps each side in ``IMAGE_EDGES`` to whether the object
    reaches it. ``None`` (an empty cell, included) when the object touches
    none of ``excluded_edges``.
    """

    reasons = [
        f"edge:{edge}"
        for edge in IMAGE_EDGES
        if edge in excluded_edges and bool(touched_edges[edge])
    ]
    return EXCLUSION_REASON_SEPARATOR.join(reasons) if reasons else None


def cilium_length_exclusion_reason(
    length_um: object, minimum_cilium_length_um: float
) -> str | None:
    """The ``excluded_by`` reason the minimum cilium length gives a cilium.

    ``length_um`` is the cilium's ``length_um`` as its per-cilium row reports
    it, or ``None`` when the length was not measured. ``None`` (included)
    when the minimum is zero, which keeps every cilium, or when the length
    reaches it: a cilium of exactly the minimum counts, as a nucleus of
    exactly the minimum diameter does. A length that is absent or not a
    finite real number (any ``numbers.Real``, so a NumPy float counts; a
    boolean does not) cannot be judged against a positive minimum and is
    named as not measured.
    """

    if not minimum_cilium_length_um > 0.0:
        return None
    if (
        length_um is None
        or isinstance(length_um, bool)
        or not isinstance(length_um, Real)
        or not math.isfinite(float(length_um))
    ):
        return CILIUM_LENGTH_NOT_MEASURED_REASON
    if float(length_um) < float(minimum_cilium_length_um):
        return BELOW_MINIMUM_CILIUM_LENGTH_REASON
    return None


def joined_exclusion_reasons(*reasons: str | None) -> str | None:
    """Join ``excluded_by`` values in order, skipping empty ones."""

    present = [reason for reason in reasons if reason]
    return EXCLUSION_REASON_SEPARATOR.join(present) if present else None


def cilium_row_is_counted(row: Mapping[str, object]) -> bool:
    """Whether a per-cilium row describes an object the field counts as a cilium.

    False when its ``excluded_by`` names a reason in
    ``NOT_A_COUNTED_CILIUM_REASONS`` (the cilium is under the profile's
    minimum length, or its length could not be judged). Such a cilium enters
    no statistic and ciliates no nucleus. A cilium left out only for an
    excluded image edge or an outlier flag is still counted: its
    measurements are wrong or suspect, its existence is not.
    """

    excluded_by = row.get(EXCLUDED_BY_COLUMN)
    if excluded_by is None:
        return True
    reasons = {
        reason.strip() for reason in str(excluded_by).split(EXCLUSION_REASON_SEPARATOR)
    }
    return not (reasons & NOT_A_COUNTED_CILIUM_REASONS)


def row_exclusion(row: Mapping[str, object]) -> str | None:
    """Why a measured row is left out of statistics, or ``None`` when it is not.

    Reads ``excluded_by`` and the ``outlier_status`` flag together, so every
    reader that summarizes measured objects applies both with one call. A row
    whose ``outlier_status`` is present and not ``"ok"`` is excluded for it;
    an absent column excludes nothing.
    """

    reasons: list[str] = []
    excluded_by = row.get(EXCLUDED_BY_COLUMN)
    if excluded_by is not None and str(excluded_by).strip():
        reasons.append(str(excluded_by).strip())
    if OUTLIER_STATUS_COLUMN in row:
        status = row.get(OUTLIER_STATUS_COLUMN)
        status_text = "" if status is None else str(status).strip()
        if status_text != "ok":
            reasons.append(status_text or OUTLIER_STATUS_COLUMN)
    return EXCLUSION_REASON_SEPARATOR.join(reasons) if reasons else None


def row_is_excluded(row: Mapping[str, object]) -> bool:
    """Whether a measured row is left out of every statistic over its table."""

    return row_exclusion(row) is not None

LocalNucleusDistanceMode = Literal[
    "centroid_to_centroid",
    "boundary_to_boundary",
]

LOCAL_NUCLEUS_DISTANCE_MODES: tuple[str, ...] = (
    "centroid_to_centroid",
    "boundary_to_boundary",
)

# The field-aggregator keys a profile may carry, each of which the reader acts
# on. Any other key is refused rather than dropped: a dropped key that said
# which nuclei count would leave the profile counting every nucleus, and every
# denominator would change without a word.
FIELD_AGGREGATOR_KEYS = frozenset(
    {
        "excluded_edges",
        "minimum_visible_arc_fraction",
        "minimum_nucleus_diameter_um",
        "confluence_area",
        "minimum_cilium_length_um",
    }
)

# The top-level keys a profile may carry. ``preset`` describes a packaged
# preset for the person choosing it and sets nothing that is measured; a
# preset file is itself a profile, so its description is read beside it.
PROFILE_KEYS = frozenset(
    {
        "profile_id",
        "estimators",
        "field_aggregator",
        "ciliation_eligibility",
        "local_nucleus_density",
        "role_bindings",
        "preset",
    }
)

ConfluenceAreaMode = Literal[
    "all_nucleus_foreground",
    "nuclei_meeting_minimum_diameter",
]

CONFLUENCE_AREA_MODES: tuple[str, ...] = (
    "all_nucleus_foreground",
    "nuclei_meeting_minimum_diameter",
)


@dataclass(frozen=True)
class MeasurementEstimator:
    """Declarative binding of one estimator to one measurable quantity.

    Attributes
    ----------
    estimator_id : str
        A builder registered in :mod:`ciliascope.measurement.registry`, or
        :data:`NOT_MEASURED_ESTIMATOR_ID`.
    quantity : Quantity
        The quantity measured; one of :data:`ALL_QUANTITIES`.
    parameters : dict[str, object]
        The exact dict the builder receives, string-keyed. Copied at
        construction so later mutation of the caller's dict cannot silently
        change the estimator's identity.
    version : str
        A semver-like string bumped whenever the estimator's numerical
        contract changes. It has no default because a silent default would
        hide a missing bump.
    """

    estimator_id: str
    quantity: Quantity
    parameters: dict[str, object]
    version: str

    def __post_init__(self) -> None:
        require_non_empty_text(self.estimator_id, "estimator_id")
        require_non_empty_text(self.version, "version")
        if self.quantity not in ALL_QUANTITIES:
            raise ValueError(
                f"quantity must be one of {ALL_QUANTITIES}, got {self.quantity!r}"
            )
        if not isinstance(self.parameters, dict):
            raise TypeError(
                f"parameters must be a dict, got {type(self.parameters).__name__}"
            )
        for key in self.parameters:
            if not isinstance(key, str):
                raise TypeError(
                    f"parameters keys must be str, got {type(key).__name__}"
                )
        object.__setattr__(self, "parameters", dict(self.parameters))

    def to_dict(self) -> dict[str, object]:
        return {
            "estimator_id": self.estimator_id,
            "quantity": self.quantity,
            "parameters": dict(self.parameters),
            "version": self.version,
        }

    def fingerprint(self) -> str:
        return fingerprint_payload(self.to_dict())


def validated_minimum_cilium_length_um(value: object) -> float:
    """``value`` as a minimum cilium length in micrometres, refusing a bad one.

    A real number that is finite and zero or more; zero keeps every cilium.
    Raises ``TypeError`` for a non-number (``bool`` included) and
    ``ValueError`` for a negative or non-finite one.
    """

    require_real_number(value, "minimum_cilium_length_um")
    length_um = float(value)  # type: ignore[arg-type]
    require_finite(length_um, "minimum_cilium_length_um")
    if length_um < 0.0:
        raise ValueError(
            f"minimum_cilium_length_um must be zero or more, got {length_um}"
        )
    return length_um


@dataclass(frozen=True)
class FieldAggregatorSettings:
    """Dataset-level policy for the objects a field's statistics count.

    Left-out objects keep their rows in the tables, named in ``excluded_by``.
    None of these settings changes a mask or the detection bounds the package
    was predicted under; each acts on what a field's statistics count.

    Attributes
    ----------
    excluded_edges : tuple[str, ...]
        Image edges (top, bottom, left, right) whose touching objects are
        left out; held in :data:`IMAGE_EDGES` order. Each count follows its
        own object: a nucleus touching an excluded edge leaves the nucleus
        counts, density, nearest-neighbour distance and every ciliation
        denominator; a cilium touching one leaves every per-cilium statistic
        and the numerator of cilia per 100 nuclei. A counted nucleus is still
        ciliated by a linked cilium the frame cuts, and an interior cilium
        still enters the per-cilium statistics when its parent nucleus
        touches an excluded edge. Empty by default: every object counts.
    minimum_visible_arc_fraction : float | None
        Rescues a nucleus on an excluded edge whose circular boundary is
        still visible over at least this fraction of a full turn (the
        boundary fit recorded per nucleus): it counts, and its row is not
        excluded. A nucleus whose visible arc cannot be fitted is not
        rescued, and no cilium is. In (0, 1], valid only with an excluded
        edge, and with no scientific default. Confluence stays based on the
        visible mask pixels.
    minimum_nucleus_diameter_um : float | None
        The smallest equivalent diameter, in micrometres, an instance may
        have and still count as a cell; positive when stated. Its scope
        matches the excluded edges' (instance counts, density,
        nearest-neighbour distance). It has no default because no diameter is
        right for every cell line, and a default would put an unstated size
        judgment into every rate the profile produces. ``None`` does not mean
        "count everything": the package reader applies no size floor, so a
        field with nucleus instances is refused under a profile stating no
        minimum (:meth:`require_minimum_nucleus_diameter_um`).
    confluence_area : ConfluenceAreaMode
        Which nucleus pixels ``confluence_nuclei_area_fraction`` counts.
        ``all_nucleus_foreground``, the default, counts every foreground
        pixel of the nucleus mask, debris included, because confluence
        reports how much of the field the nucleus channel covers rather than
        a tally of cells. ``nuclei_meeting_minimum_diameter`` counts only the
        pixels of objects the minimum diameter keeps, judged by the rule
        that decides which instances count as cells. It needs a stated
        minimum to act on; the effective profile of a run that states none
        records ``all_nucleus_foreground``, because that is what such a run
        measures (see
        :func:`ciliascope.measurement.effective_profile.effective_measurement_profile`).
    minimum_cilium_length_um : float
        The shortest a cilium may be, in micrometres, and still count as
        one, compared against the ``length_um`` its per-cilium row reports:
        the centerline arclength under the profile's own length estimator,
        the number every length statistic of the run is computed from, so a
        cilium is kept or left out on the length a reader of the table
        sees. Zero, the default, keeps every cilium the detection admitted.
        A cilium under a positive minimum, or one whose length was not
        measured and so cannot be shown to reach it, keeps its row and its
        measurements, is named in ``excluded_by``, and is not counted at
        all: it enters no per-cilium statistic, no cilium count and no
        ciliation, so a nucleus whose only cilia fall under the minimum is
        unciliated. It acts after measurement.
    """

    excluded_edges: tuple[str, ...] = ()
    minimum_visible_arc_fraction: float | None = None
    minimum_nucleus_diameter_um: float | None = None
    confluence_area: ConfluenceAreaMode = "all_nucleus_foreground"
    minimum_cilium_length_um: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_cilium_length_um",
            validated_minimum_cilium_length_um(self.minimum_cilium_length_um),
        )
        if isinstance(self.excluded_edges, str) or not isinstance(
            self.excluded_edges, (tuple, list, frozenset, set)
        ):
            raise TypeError(
                "excluded_edges must be a sequence of edge names, got "
                f"{type(self.excluded_edges).__name__}"
            )
        unknown = [edge for edge in self.excluded_edges if edge not in IMAGE_EDGES]
        if unknown:
            raise ValueError(
                f"excluded_edges must name edges among {IMAGE_EDGES}, got {unknown}"
            )
        object.__setattr__(
            self,
            "excluded_edges",
            tuple(edge for edge in IMAGE_EDGES if edge in self.excluded_edges),
        )
        if self.minimum_visible_arc_fraction is not None:
            if not self.excluded_edges:
                raise ValueError(
                    "minimum_visible_arc_fraction rescues nuclei on excluded "
                    "edges and must be absent when no edge is excluded"
                )
            require_real_number(
                self.minimum_visible_arc_fraction,
                "minimum_visible_arc_fraction",
            )
            fraction = float(self.minimum_visible_arc_fraction)
            require_finite(fraction, "minimum_visible_arc_fraction")
            if not 0.0 < fraction <= 1.0:
                raise ValueError(
                    "minimum_visible_arc_fraction must be in (0, 1], "
                    f"got {fraction}"
                )
            object.__setattr__(self, "minimum_visible_arc_fraction", fraction)
        if self.confluence_area not in CONFLUENCE_AREA_MODES:
            raise ValueError(
                "confluence_area must be one of "
                f"{CONFLUENCE_AREA_MODES}, got {self.confluence_area!r}"
            )
        if self.minimum_nucleus_diameter_um is None:
            return
        require_real_number(
            self.minimum_nucleus_diameter_um,
            "minimum_nucleus_diameter_um",
        )
        require_finite(
            float(self.minimum_nucleus_diameter_um),
            "minimum_nucleus_diameter_um",
        )
        if float(self.minimum_nucleus_diameter_um) <= 0.0:
            raise ValueError(
                "minimum_nucleus_diameter_um must be > 0, got "
                f"{self.minimum_nucleus_diameter_um}"
            )
        object.__setattr__(
            self,
            "minimum_nucleus_diameter_um",
            float(self.minimum_nucleus_diameter_um),
        )

    def require_minimum_nucleus_diameter_um(self) -> float:
        """Return the stated minimum nucleus diameter, refusing when absent.

        The per-nucleus measurement calls this only where a field's nucleus
        instances are about to be counted, so a profile without a minimum
        still measures material that has no nucleus instances to judge. The
        refusal cannot be softened into a permissive default: the package
        reader applies no size floor, so every speck segmentation gave its own
        id arrives here as an instance, and counting them would put objects
        orders of magnitude below a nucleus into the ``percent_ciliated``
        denominator as cells.
        """

        if self.minimum_nucleus_diameter_um is None:
            raise ValueError(
                "the measurement profile states no "
                "field_aggregator.minimum_nucleus_diameter_um, so the "
                "smallest object this field's nucleus instances may be and "
                "still count as a cell is undeclared. Reading a package "
                "applies no size floor, so sub-nucleus debris arrives here "
                "as instances and would enter the percent_ciliated "
                "denominator. State the minimum diameter, in micrometres, "
                "for the cells being imaged."
            )
        return float(self.minimum_nucleus_diameter_um)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        if self.minimum_visible_arc_fraction is not None:
            payload["minimum_visible_arc_fraction"] = (
                self.minimum_visible_arc_fraction
            )
        # Omitted when absent so a profile that states no minimum keeps one
        # identity. A profile that states one measures a different thing: the
        # same field yields a different denominator and a different
        # percent_ciliated, so it takes a different fingerprint.
        if self.minimum_nucleus_diameter_um is not None:
            payload["minimum_nucleus_diameter_um"] = float(
                self.minimum_nucleus_diameter_um
            )
        # Omitted at the default for the same reason, so a profile at the
        # default keeps one identity; a profile counting only nuclei that meet
        # the minimum reports a different confluence and takes a different
        # fingerprint.
        if self.confluence_area != "all_nucleus_foreground":
            payload["confluence_area"] = self.confluence_area
        # Omitted when no edge is excluded, the default, which leaves every
        # object in; excluding an edge leaves objects out of every statistic
        # and takes a different fingerprint.
        if self.excluded_edges:
            payload["excluded_edges"] = list(self.excluded_edges)
        # Omitted at zero, which keeps every cilium, so a profile stating no
        # minimum keeps its identity; a positive minimum changes the cilium
        # counts and percent_ciliated and takes a different fingerprint.
        if self.minimum_cilium_length_um > 0.0:
            payload["minimum_cilium_length_um"] = self.minimum_cilium_length_um
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> FieldAggregatorSettings:
        refuse_unread_profile_settings(
            payload, FIELD_AGGREGATOR_KEYS, named="field_aggregator.{key}"
        )
        raw_minimum = payload.get("minimum_nucleus_diameter_um")
        if raw_minimum is not None:
            # Checked here rather than left to float(), which would read the
            # string "5.0" as a stated threshold and silently accept a YAML
            # value that was quoted by accident.
            if isinstance(raw_minimum, bool) or not isinstance(
                raw_minimum, (int, float)
            ):
                raise TypeError(
                    "minimum_nucleus_diameter_um must be a number, got "
                    f"{type(raw_minimum).__name__}"
                )
            raw_minimum = float(raw_minimum)
        raw_confluence = payload.get("confluence_area", "all_nucleus_foreground")
        if not isinstance(raw_confluence, str):
            raise TypeError(
                "confluence_area must be a str, got "
                f"{type(raw_confluence).__name__}"
            )
        raw_edges = payload.get("excluded_edges", ())
        if not isinstance(raw_edges, (list, tuple)) or not all(
            isinstance(edge, str) for edge in raw_edges
        ):
            raise TypeError("excluded_edges must be a list of edge names")
        if len(set(raw_edges)) != len(raw_edges):
            raise ValueError(f"excluded_edges names an edge twice: {list(raw_edges)}")
        raw_cilium_minimum = payload.get("minimum_cilium_length_um", 0.0)
        if isinstance(raw_cilium_minimum, bool) or not isinstance(
            raw_cilium_minimum, (int, float)
        ):
            raise TypeError(
                "minimum_cilium_length_um must be a number, got "
                f"{type(raw_cilium_minimum).__name__}"
            )
        return cls(
            excluded_edges=tuple(raw_edges),
            minimum_visible_arc_fraction=payload.get("minimum_visible_arc_fraction"),
            minimum_nucleus_diameter_um=raw_minimum,
            confluence_area=raw_confluence,  # type: ignore[arg-type]
            minimum_cilium_length_um=float(raw_cilium_minimum),
        )


@dataclass(frozen=True)
class LocalNucleusDensitySettings:
    """Profile-owned local neighbourhood policy for per-nucleus rows.

    Disabled by default so no profile silently acquires a hardcoded radius.
    When enabled, every neighbourhood term is explicit and fingerprinted with
    the measurement profile; when disabled, none may be given.

    Attributes
    ----------
    enabled : bool
        Whether per-nucleus rows carry a local nucleus count.
    radius_um : float | None
        Neighbourhood radius in micrometres, zero or more; required when
        enabled.
    distance_mode : LocalNucleusDistanceMode | None
        ``centroid_to_centroid`` or ``boundary_to_boundary``; required when
        enabled.
    include_self : bool | None
        Whether a nucleus counts itself; required when enabled.
    """

    enabled: bool = False
    radius_um: float | None = None
    distance_mode: LocalNucleusDistanceMode | None = None
    include_self: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"enabled must be a bool, got {type(self.enabled).__name__}"
            )
        if not self.enabled:
            if (
                self.radius_um is not None
                or self.distance_mode is not None
                or self.include_self is not None
            ):
                raise ValueError(
                    "disabled local_nucleus_density must not carry radius_um, "
                    "distance_mode, or include_self"
                )
            return
        if self.radius_um is None:
            raise ValueError("local_nucleus_density.radius_um is required when enabled")
        require_real_number(self.radius_um, "local_nucleus_density.radius_um")
        require_finite(float(self.radius_um), "local_nucleus_density.radius_um")
        if float(self.radius_um) < 0.0:
            raise ValueError(
                "local_nucleus_density.radius_um must be >= 0, "
                f"got {self.radius_um}"
            )
        object.__setattr__(self, "radius_um", float(self.radius_um))
        if self.distance_mode is None:
            raise ValueError(
                "local_nucleus_density.distance_mode is required when enabled"
            )
        if self.distance_mode not in LOCAL_NUCLEUS_DISTANCE_MODES:
            raise ValueError(
                "local_nucleus_density.distance_mode must be one of "
                f"{LOCAL_NUCLEUS_DISTANCE_MODES}, got {self.distance_mode!r}"
            )
        if self.include_self is None:
            raise ValueError(
                "local_nucleus_density.include_self is required when enabled"
            )
        if not isinstance(self.include_self, bool):
            raise TypeError(
                "local_nucleus_density.include_self must be a bool, got "
                f"{type(self.include_self).__name__}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "radius_um": self.radius_um,
            "distance_mode": self.distance_mode,
            "include_self": self.include_self,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> LocalNucleusDensitySettings:
        refuse_unread_profile_settings(
            payload,
            ("enabled", "radius_um", "distance_mode", "include_self"),
            named="local_nucleus_density.{key}",
        )
        raw_enabled = payload.get("enabled", False)
        if not isinstance(raw_enabled, bool):
            raise TypeError(
                "local_nucleus_density.enabled must be a bool, got "
                f"{type(raw_enabled).__name__}"
            )
        return cls(
            enabled=raw_enabled,
            radius_um=payload.get("radius_um"),
            distance_mode=payload.get("distance_mode"),  # type: ignore[arg-type]
            include_self=payload.get("include_self"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class MeasurementProfile(ContractMixin):
    """One complete choice of estimator per measurable quantity.

    The fingerprint is computed over the canonical dict form
    (:meth:`fingerprint_payload_dict`), whose keys are sorted so it does not
    depend on insertion order. A profile that states a positive minimum
    cilium length must measure length.

    Attributes
    ----------
    profile_id : str
        The profile's name.
    estimators : dict[str, MeasurementEstimator]
        Exactly one estimator per key of :data:`ALL_QUANTITIES`, each
        declaring the quantity it is filed under.
    field_aggregator : FieldAggregatorSettings
        The per-field aggregator's policies.
    ciliation_eligibility : CiliationEligibilityPolicy
        The accepted parent-assignment sources, unresolved-parent
        disposition and unique-nucleus numerator rule used to derive
        ``percent_ciliated``. Held in the fingerprinted profile so that
        field-level endpoint is as reproducible as the per-cilium
        estimators.
    local_nucleus_density : LocalNucleusDensitySettings
        The local neighbourhood policy for per-nucleus rows.
    role_bindings : tuple[MeasurementRoleBinding, ...]
        The per-channel measurement-role layer: each binding declares that a
        channel (selected by marker) plays a measurement role against a
        target geometry. Empty by default and omitted from ``to_dict`` when
        empty, so an unused role layer adds no fingerprint payload.
    """

    profile_id: str
    estimators: dict[str, MeasurementEstimator]
    field_aggregator: FieldAggregatorSettings = field(
        default_factory=FieldAggregatorSettings
    )
    ciliation_eligibility: CiliationEligibilityPolicy = field(
        default_factory=CiliationEligibilityPolicy.workflow_default
    )
    local_nucleus_density: LocalNucleusDensitySettings = field(
        default_factory=LocalNucleusDensitySettings
    )
    role_bindings: tuple[MeasurementRoleBinding, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_text(self.profile_id, "profile_id")
        if not isinstance(self.role_bindings, tuple):
            raise TypeError(
                "role_bindings must be a tuple, got "
                f"{type(self.role_bindings).__name__}"
            )
        for binding in self.role_bindings:
            if not isinstance(binding, MeasurementRoleBinding):
                raise TypeError(
                    "role_bindings entries must be MeasurementRoleBinding, "
                    f"got {type(binding).__name__}"
                )
            # The marker a binding names is checked against the library the
            # sample is read with, which holds the lab's own markers and those
            # its package carries; a profile holds no sample.
            validate_role_binding_shape(binding)
        if not isinstance(self.field_aggregator, FieldAggregatorSettings):
            raise TypeError(
                "field_aggregator must be a FieldAggregatorSettings, got "
                f"{type(self.field_aggregator).__name__}"
            )
        if not isinstance(self.ciliation_eligibility, CiliationEligibilityPolicy):
            raise TypeError(
                "ciliation_eligibility must be a CiliationEligibilityPolicy, got "
                f"{type(self.ciliation_eligibility).__name__}"
            )
        if not isinstance(self.local_nucleus_density, LocalNucleusDensitySettings):
            raise TypeError(
                "local_nucleus_density must be a LocalNucleusDensitySettings, got "
                f"{type(self.local_nucleus_density).__name__}"
            )
        object.__setattr__(self, "estimators", dict(self.estimators))
        expected = set(ALL_QUANTITIES)
        actual = set(self.estimators.keys())
        missing = expected - actual
        extra = actual - expected
        if missing:
            raise ValueError(
                f"MeasurementProfile is missing estimators for quantities: "
                f"{sorted(missing)}"
            )
        if extra:
            raise ValueError(
                f"MeasurementProfile contains unknown quantity keys: "
                f"{sorted(extra)}"
            )
        for key, estimator in self.estimators.items():
            if not isinstance(estimator, MeasurementEstimator):
                raise TypeError(
                    f"estimators[{key!r}] must be a MeasurementEstimator, "
                    f"got {type(estimator).__name__}"
                )
            if estimator.quantity != key:
                raise ValueError(
                    f"estimator under key {key!r} declares quantity "
                    f"{estimator.quantity!r}; key and quantity must match"
                )
        if (
            self.field_aggregator.minimum_cilium_length_um > 0.0
            and self.estimators["length"].estimator_id == NOT_MEASURED_ESTIMATOR_ID
        ):
            # Every cilium would be left out as of unmeasured length.
            raise ValueError(
                "a minimum cilium length is judged on each cilium's measured "
                "length, but this profile does not measure length; measure "
                "length or state no minimum cilium length"
            )

    def stating_minimum_nucleus_diameter_um(
        self, diameter_um: float
    ) -> MeasurementProfile:
        """Return this profile with the stated minimum nucleus diameter.

        The packaged presets state no minimum, because no diameter is right
        for every cell line, which leaves them unable to measure any field
        carrying nucleus instances until a caller supplies one. This is the
        only supported way to supply it: reaching inside ``field_aggregator``
        directly would re-derive profile identity outside the contract that
        owns it.

        Parameters
        ----------
        diameter_um : float
            The minimum equivalent nucleus diameter, in micrometres.

        Returns
        -------
        MeasurementProfile
            The profile with the minimum stated. Its fingerprint differs by
            design: the same field measured under two minima yields two
            ``percent_ciliated`` denominators, so the two runs must not
            present under one identity.

        Raises
        ------
        TypeError
            If ``diameter_um`` is not a real number.
        ValueError
            If ``diameter_um`` is not finite and positive, or the profile
            already states a minimum. Silently replacing it
            would let a run report a rate the profile it names would not
            produce; change the value by editing that profile instead.
        """

        require_real_number(diameter_um, "minimum_nucleus_diameter_um")
        stated = self.field_aggregator.minimum_nucleus_diameter_um
        if stated is not None:
            raise ValueError(
                "measurement profile "
                f"{self.profile_id!r} already states "
                f"field_aggregator.minimum_nucleus_diameter_um {stated}; "
                f"refusing to replace it with {float(diameter_um)}. Edit the "
                "profile to change the stated minimum, so the change is "
                "visible in the profile that the measurement names."
            )
        return replace(
            self,
            field_aggregator=replace(
                self.field_aggregator,
                minimum_nucleus_diameter_um=float(diameter_um),
            ),
        )

    def stating_confluence_area(self, mode: str) -> MeasurementProfile:
        """Return this profile with the stated confluence area.

        The packaged presets leave ``confluence_area`` at
        ``all_nucleus_foreground``; a run that wants confluence to count only
        nuclei meeting the minimum diameter states it here, at the point of
        use, the way it states the minimum itself.

        Parameters
        ----------
        mode : str
            One of :data:`CONFLUENCE_AREA_MODES`.

        Returns
        -------
        MeasurementProfile
            The profile with ``mode`` stated, or this profile when it already
            states it. The fingerprint differs whenever the mode is not the
            default, so runs that report confluence two ways do not share an
            identity.

        Raises
        ------
        ValueError
            If ``mode`` is not a known mode, or the profile already states a
            mode other than the default and ``mode`` differs from it:
            silently replacing it would let a run report a confluence the
            profile it names would not produce.
        """

        if mode not in CONFLUENCE_AREA_MODES:
            raise ValueError(
                "confluence_area must be one of "
                f"{CONFLUENCE_AREA_MODES}, got {mode!r}"
            )
        stated = self.field_aggregator.confluence_area
        if stated == mode:
            return self
        if stated != "all_nucleus_foreground":
            raise ValueError(
                "measurement profile "
                f"{self.profile_id!r} already states "
                f"field_aggregator.confluence_area {stated!r}; refusing to "
                f"replace it with {mode!r}. Edit the profile to change it, so "
                "the change is visible in the profile that the measurement "
                "names."
            )
        return replace(
            self,
            field_aggregator=replace(self.field_aggregator, confluence_area=mode),
        )

    def stating_minimum_cilium_length_um(self, length_um: float) -> MeasurementProfile:
        """Return this profile counting only cilia at least ``length_um`` long.

        The packaged presets state no minimum (zero, every cilium counts); a
        run that leaves out short cilia states one here, at the point of use,
        as it states the minimum nucleus diameter.

        Parameters
        ----------
        length_um : float
            The minimum cilium length in micrometres, finite and zero or
            more.

        Returns
        -------
        MeasurementProfile
            The profile with the minimum stated; this profile unchanged for
            zero or for the minimum it already states. A positive minimum
            carries a different fingerprint, since it changes the cilium
            counts and ``percent_ciliated``.

        Raises
        ------
        TypeError
            If ``length_um`` is not a real number.
        ValueError
            If ``length_um`` is negative or not finite, or the profile
            already states a different positive minimum: replacing it would
            let a run report counts the profile it names would not produce.
        """

        requested = validated_minimum_cilium_length_um(length_um)
        stated = self.field_aggregator.minimum_cilium_length_um
        if requested == 0.0 or requested == stated:
            return self
        if stated > 0.0:
            raise ValueError(
                "measurement profile "
                f"{self.profile_id!r} already states "
                f"field_aggregator.minimum_cilium_length_um {stated}; refusing "
                f"to replace it with {requested}. Edit the profile to change "
                "the stated minimum, so the change is visible in the profile "
                "that the measurement names."
            )
        return replace(
            self,
            field_aggregator=replace(
                self.field_aggregator, minimum_cilium_length_um=requested
            ),
        )

    def stating_excluded_edges(self, edges: tuple[str, ...]) -> MeasurementProfile:
        """Return this profile leaving out objects that touch ``edges``.

        The packaged presets exclude no edge; a run that leaves out cilia and
        nuclei touching chosen image edges states them here, at the point of
        use, as it states the minimum nucleus diameter.

        Parameters
        ----------
        edges : tuple[str, ...]
            Edges among :data:`IMAGE_EDGES`, in any order.

        Returns
        -------
        MeasurementProfile
            The profile with the edges excluded, or this profile when it
            already excludes exactly those. The fingerprint differs whenever
            an edge is excluded.

        Raises
        ------
        TypeError
            If ``edges`` is not iterable.
        ValueError
            If an edge is unknown, or the profile already excludes a
            different set of edges: replacing it would let a run report
            statistics the profile it names would not produce.
        """

        requested = FieldAggregatorSettings(excluded_edges=tuple(edges)).excluded_edges
        stated = self.field_aggregator.excluded_edges
        if stated == requested:
            return self
        if stated:
            raise ValueError(
                "measurement profile "
                f"{self.profile_id!r} already leaves out objects touching the "
                f"{', '.join(stated)} image edge(s); refusing to replace that with "
                f"{', '.join(requested) or 'no edge'}. Edit the profile to change "
                "it, so the change is visible in the profile that the measurement "
                "names."
            )
        return replace(
            self,
            field_aggregator=replace(self.field_aggregator, excluded_edges=requested),
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "profile_id": self.profile_id,
            "field_aggregator": self.field_aggregator.to_dict(),
            "ciliation_eligibility": self.ciliation_eligibility.to_dict(),
            "local_nucleus_density": self.local_nucleus_density.to_dict(),
            "estimators": {
                quantity: self.estimators[quantity].to_dict()
                for quantity in ALL_QUANTITIES
            },
        }
        # Omitted when empty so an unused role layer adds no fingerprint
        # payload.
        if self.role_bindings:
            payload["role_bindings"] = [
                binding.to_dict() for binding in self.role_bindings
            ]
        return payload

    def fingerprint_payload_dict(self) -> dict[str, object]:
        """Return the reduced payload the profile fingerprint is taken over.

        Identical to :meth:`to_dict` except that quantities the profile
        declares ``not_measured`` are dropped. A profile's fingerprint
        identifies the measurements it actually produces, so two profiles that
        measure the same quantities the same way share a fingerprint whatever
        further quantities either one declines. Extending ``ALL_QUANTITIES``
        therefore leaves every existing profile's identity intact, including
        profiles bound to concluded validation studies.

        ``to_dict`` stays complete, so the serialized YAML still declares
        every quantity explicitly and round-trips through ``from_dict``.
        """

        payload = self.to_dict()
        estimators = payload["estimators"]
        assert isinstance(estimators, dict)
        payload["estimators"] = {
            quantity: estimator
            for quantity, estimator in estimators.items()
            if estimator["estimator_id"] != NOT_MEASURED_ESTIMATOR_ID
        }
        return payload

    def fingerprint(self) -> str:
        return fingerprint_payload(self.fingerprint_payload_dict())

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> MeasurementProfile:
        raw_estimators = payload.get("estimators")
        if not isinstance(raw_estimators, dict):
            raise ValueError("MeasurementProfile payload must contain an 'estimators' mapping")
        # After the estimators check: a file with no estimators is not a
        # profile at all, and is refused as that rather than by its keys.
        refuse_unread_profile_settings(payload, PROFILE_KEYS)
        estimators: dict[str, MeasurementEstimator] = {}
        for quantity, estimator_payload in raw_estimators.items():
            if not isinstance(estimator_payload, dict):
                raise ValueError(
                    f"estimators[{quantity!r}] must be a mapping"
                )
            refuse_unread_profile_settings(
                estimator_payload,
                ("estimator_id", "quantity", "parameters", "version"),
                named=f"estimators.{quantity}.{{key}}",
            )
            raw_parameters = estimator_payload.get("parameters", {})
            if not isinstance(raw_parameters, dict):
                raise TypeError(
                    f"estimators[{quantity!r}].parameters must be a dict, "
                    f"got {type(raw_parameters).__name__}"
                )
            estimators[str(quantity)] = MeasurementEstimator(
                estimator_id=str(estimator_payload["estimator_id"]),
                quantity=str(estimator_payload["quantity"]),
                parameters=dict(raw_parameters),
                version=str(estimator_payload["version"]),
            )
        raw_aggregator = payload.get("field_aggregator", {})
        if not isinstance(raw_aggregator, Mapping):
            raise TypeError(
                "field_aggregator must be a mapping, got "
                f"{type(raw_aggregator).__name__}"
            )
        raw_local_density = payload.get("local_nucleus_density", {})
        if not isinstance(raw_local_density, Mapping):
            raise TypeError(
                "local_nucleus_density must be a mapping, got "
                f"{type(raw_local_density).__name__}"
            )
        if "ciliation_eligibility" not in payload:
            raise ValueError("measurement profile must declare ciliation_eligibility")
        raw_ciliation_eligibility = payload["ciliation_eligibility"]
        if not isinstance(raw_ciliation_eligibility, Mapping):
            raise TypeError(
                "ciliation_eligibility must be a mapping, got "
                f"{type(raw_ciliation_eligibility).__name__}"
            )
        ciliation_eligibility = CiliationEligibilityPolicy.from_dict(raw_ciliation_eligibility)
        raw_role_bindings = payload.get("role_bindings", ())
        if not isinstance(raw_role_bindings, (list, tuple)):
            raise TypeError(
                "role_bindings must be a list, got "
                f"{type(raw_role_bindings).__name__}"
            )
        role_bindings = tuple(
            MeasurementRoleBinding.from_dict(entry) for entry in raw_role_bindings
        )
        return cls(
            profile_id=str(payload["profile_id"]),
            estimators=estimators,
            field_aggregator=FieldAggregatorSettings.from_dict(raw_aggregator),
            ciliation_eligibility=ciliation_eligibility,
            local_nucleus_density=LocalNucleusDensitySettings.from_dict(
                raw_local_density
            ),
            role_bindings=role_bindings,
        )
