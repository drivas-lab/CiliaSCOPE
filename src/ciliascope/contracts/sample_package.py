"""Per-sample annotation and package schema.

The canonical sample-package dataclass family: the primary mask entry,
cilium centerlines, per-object cilium and nucleus records, parent-nucleus
links, basal-body annotations, and the :class:`SamplePackage` manifest that
binds them with provenance, together with the schema-version, parent-link,
basal-body, object-review and projection-policy constants they validate
against.

Notes
-----
Manifests of ``package_schema_version`` 4 through 21
(:data:`KNOWN_PACKAGE_SCHEMA_VERSIONS`) are read, and every manifest is
written at :data:`CURRENT_PACKAGE_SCHEMA_VERSION`. A manifest stating no
version, a non-integer or any other integer is refused with
:class:`PackageSchemaVersionError`; nothing converts it, and the package is
exported again from its source annotations.

An optional field a manifest does not carry reads as the attribute's default
on :class:`SamplePackage` (``None``, empty or ``False``), whose meaning the
attribute's description gives, whatever the manifest's version. Four rules
depend on the version; a refusal under them is a ``ValueError``, not a
:class:`PackageSchemaVersionError`:

- ``object_cardinality`` is required from version 9; below it a missing
  value reads as ``one_per_nucleus``.
- From version 7, every role in ``prediction_source_model_ids`` needs an
  entry in ``prediction_source_model_identities``, and from version 8 every
  imported-prediction companion mask an entry in
  ``imported_prediction_sources``. Both are checked whenever a
  :class:`SamplePackage` is constructed, not only when a manifest is read,
  and writing a package requires both, whatever version it was read at.
- Below version 18, a ``cilium_length_bounds`` record without
  ``cilium_length_bounds_objects_edited_by_hand`` reads as not edited by
  hand.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

from .serde import (
    ContractMixin,
    fingerprint_payload,
    parse_path,
    stringify_path,
)
from ciliascope.io.yaml_files import write_yaml
from .validators import (
    ALL_METADATA_FIELDS,
    ALLOWED_PIXEL_SIZE_SOURCES,
    COHORT_METADATA_FIELDS,
    NUMERIC_COHORT_FIELDS,
    READABLE_METADATA_SOURCES,
    RECIPE_ATTRIBUTABLE_METADATA_FIELDS,
    SOURCE_ALWAYS_RECORDED_METADATA_FIELDS,
    extract_cohort_metadata_kwargs,
    extract_top_level_metadata_source_kwargs,
    require_annotation_layer_status,
    require_iso_date,
    require_member,
    require_nonnegative_finite_coordinate,
    validate_pixel_size_cross_check_fields,
    validated_pixel_size_cross_check_stated_values,
    pixel_size_stated_by_channel_fingerprint_form,
    validated_pixel_size_stated_by_channel,
    validated_sample_payload_path,
    optional_provenance_text,
    provenance_text,
    require_finite,
    require_int,
    require_non_empty_text,
    require_positive_float,
    require_real_number,
    require_sha256,
    require_text,
    validate_metadata_sources_block,
)
from .basal_body_prediction_recipes import is_model_predicted_base_recipe
from .channels import ChannelAssignment, SampleChannels, SpecOverrides
from ciliascope.knowledge.markers import MarkerLibraryEntry, marker_library_entry_from_dict
from ciliascope.name_lists import some_names
from .cilium_detection_bounds import CiliumLengthBoundsReport
from .nucleus_size_filter import NucleusSizeFilterRecord
from .experiment_metadata import MetadataValue
from .provenance import (
    METADATA_SOURCE_VALUES,
    METADATA_SOURCES_REQUIRING_RECIPE_ID,
    METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID,
    AnnotationLayerStatus,
    MetadataSource,
    PixelSizeSource,
)
from .sample_package_errors import (
    ManifestValueRefused,
    PackageSchemaVersionError,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)

BasalBodyStatus = Literal[
    "annotated",
    "not_visible",
    "predicted",
]
ObjectCardinality = Literal["one_per_nucleus", "multiple_per_nucleus"]
"""How many cilia one nucleus may parent in the material this package holds.

Solitary primary cilia are ``one_per_nucleus``: a cell grows at most one,
so two parent links claiming the same nucleus contradict the biology.
A multiciliated object type is ``multiple_per_nucleus``, where the same
two links are ordinary.

This is a property of the material, not of the operator's settings, so it
is recorded on the package rather than left to whichever preference file
is in force when a later stage reads it. Linking, returned-
package QC, and the ciliation numerator all read the declaration from
here, so the three cannot disagree about it.
"""

OBJECT_CARDINALITIES: tuple[str, ...] = ("one_per_nucleus", "multiple_per_nucleus")


def object_cardinality_for_multiciliated(allow_multiple: bool) -> ObjectCardinality:
    """Translate the multiciliated toggle into the declaration it means.

    The annotation surface holds the operator's object type as a boolean (the
    Settings checkbox that also governs how linking resolves two cilia
    claiming one nucleus), while export writes it as the package's
    declaration. Keeping the translation here rather than in the widget stops
    the two spellings of one fact from drifting apart, and lets the mapping be
    exercised without a Qt event loop.
    """

    return "multiple_per_nucleus" if allow_multiple else "one_per_nucleus"


CURRENT_PACKAGE_SCHEMA_VERSION: int = 21
"""The schema version stamped into every written sample manifest.

``SamplePackage.to_dict`` / ``write_yaml`` always emit this version,
whatever the in-memory ``package_schema_version`` attribute holds, which
keeps the integer read from disk. The read and refusal policy is in the
module Notes.
"""

KNOWN_PACKAGE_SCHEMA_VERSIONS: frozenset[int] = frozenset(
    {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}
)
"""Integer values this engine accepts in ``package_schema_version``.

Any other version is refused (``code: package_schema_predates_versioning``
on the command line); the module Notes set out that policy and the rules
the reader gates on the version. A package older than every
version here cannot be checked, because its recorded payload fingerprint
covers fields its manifest does not hold.

The version rises whenever a manifest gains a field or an enum member that an
older engine would misread rather than reject, so the older engine refuses on
the version instead of failing on an unrecognised member or dropping an
unknown key when it saves the package again.
"""

_PREDICTED_COMPANION_TARGET_ROLES = {
    "nucleus_predicted": "nucleus",
    "cilium_predicted": "cilium",
}

_IMPORTED_COMPANION_TARGET_ROLES = {
    "nucleus_imported_from_prediction": "nucleus",
    "cilium_imported_from_prediction": "cilium",
}

def _target_role_for_predicted_companion_role(role: str) -> str:
    try:
        return _PREDICTED_COMPANION_TARGET_ROLES[role]
    except KeyError as err:
        raise ValueError(
            "no target-role mapping is registered for predicted companion "
            f"role {role!r}"
        ) from err


def _target_role_for_imported_companion_role(role: str) -> str:
    try:
        return _IMPORTED_COMPANION_TARGET_ROLES[role]
    except KeyError as err:
        raise ValueError(
            "no target-role mapping is registered for imported prediction "
            f"companion role {role!r}"
        ) from err


_ALLOWED_PARENT_LINK_SCOPES = {"none", "ephemeral", "persistent"}
PARENT_LINK_SCOPES: frozenset[str] = frozenset(_ALLOWED_PARENT_LINK_SCOPES)
"""Scope values accepted for parent-link provenance records."""
LINK_VERB_SCOPES: tuple[str, ...] = ("ephemeral", "persistent")
"""Parent-link scopes a caller can request when computing an assignment.

The ``link`` verb accepts these on its command line and the capabilities
manifest advertises them as ``parent_link_scopes``. ``none`` is a valid
recorded scope but not one an assignment run can request.
"""
_ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES = {
    "proximity_assigned",
    "proximity_predicted",
    "proximity_predicted_demoted",
    "annotator",
    "orphan",
    "model",
    "model_cascade",
    "model_cascade_demoted",
}
PARENT_LINK_ASSIGNMENT_SOURCES: frozenset[str] = frozenset(
    _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES
)
"""Assignment sources accepted on parent-link provenance records.

The single source of truth for the vocabulary. The measurement-profile
contract derives its own list from this one so a source added here is
immediately nameable by a ciliation-eligibility policy.
"""

PREDICTED_CONFIDENCE_VALUES: frozenset[str] = frozenset({"auto_confirmed", "flagged"})
"""Confidence labels carried by ``proximity_predicted`` parent-link records.

``auto_confirmed`` means the bootstrap classifier judged the proximity
assignment a clear winner under the best-vs-second-best margin rule, so
the Link tab treats the record as settled and does not ask about it.
``flagged`` means the classifier saw ambiguity (near-tied second-best,
no candidate, near the distance cap, or no second candidate in cap), so
the Link tab offers the record for a person to look at. Neither label
decides whether the record may be exported or trained on.
"""
PredictedConfidence = Literal["auto_confirmed", "flagged"]

REVIEWED_ASSIGNMENT_SOURCES: frozenset[str] = frozenset({"annotator", "orphan"})
"""Parent-assignment sources that represent an explicit human act.

``annotator`` is a positive parent-nucleus click; ``orphan`` is an
explicit claim that no in-frame parent exists. ``proximity_assigned``
(bulk nearest-nucleus), ``proximity_predicted`` (automatic nearest-
nucleus suggestion), ``model`` (carried-through inference), and
``model_cascade`` (raw cascade output) are not reviewed and must not feed
any summary that claims human-confirmed truth, such as training labels.
Whether a source counts toward field-level ciliation is decided per
measurement profile by its ciliation-eligibility policy; the bundled
presets count machine-assigned parentage and every exported row names
its source.
"""

MACHINE_PARENT_ASSIGNMENT_SOURCES: frozenset[str] = frozenset(
    {
        "proximity_assigned",
        "proximity_predicted",
        "model",
        "model_cascade",
        "model_cascade_demoted",
    }
)
"""Parent-assignment sources produced by the machine, not the annotator.

These are the complement of ``REVIEWED_ASSIGNMENT_SOURCES``: bulk
nearest-nucleus assignment, the automatic nearest-nucleus prediction,
carried-through model inference, the raw cascade assignment, and a
cascade assignment the solitary-cilium rule withdrew. A record carrying
one of these sources is a machine suggestion. It can still be a
sufficient positive resolution for export, but it is never
human-reviewed truth.
"""

REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES: frozenset[str] = frozenset(
    {
        "proximity_predicted",
        "proximity_predicted_demoted",
        "proximity_assigned",
        "model",
        "model_cascade_demoted",
    }
)
"""Sources of records that stand only until the masks are looked at again.

Every record the proximity rule writes (a parent, no nucleus in range, a
withdrawn parent), ``proximity_assigned`` and ``model``, which no reader
treats as a person's decision (a ``model`` record is an inference an
annotator let stand, not a parent they chose), and a parent the cascade
model withdrew. A mask edit that
touches the cilium or its parent nucleus clears such a record, and a
rerun of the proximity rule over the whole image replaces it. A person's
link or orphan mark is not in this set and is never replaced by a rule.

A cascade model's withdrawn parent is here because it names neither the
nucleus it lost nor the cilium that holds it, so whether its reason still
holds cannot be checked once the masks or links change; the proximity
rule's record replaces it. A cascade model's link to a parent, or its
claim that a cilium has none, is kept: a different rule produced it and
it states something that can still be true.
"""

CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES: frozenset[str] = frozenset(
    {"model_cascade_demoted", "proximity_predicted_demoted"}
)
"""Sources whose null parent means "we withdrew it", not "none exists".

A primary cilium is solitary, so a nucleus parents at most one. When more
than one cilium is assigned the same nucleus, the nearest keeps it and the
surplus claims are withdrawn, whether the cascade's offset head or the
mask-proximity rule made the original assignment. Such a cilium is a real
object whose parent is *undetermined*: not a
``MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES`` record, since no head asserted
absence and the offset head was simply overruled, and not an unresolved gap
either, since the parentage was positively decided to be unavailable.

Field summaries therefore count these cilia as accounted, so the field's
parentage is fully resolved and its ciliation rate computable, while they
contribute to neither the ciliated-nucleus numerator nor the orphan count.
Merging them into the orphan count would report the resolver's own
uncertainty as a biological claim about cilia with no parent in frame.
"""

RECIPE_BEARING_ASSIGNMENT_SOURCES: frozenset[str] = frozenset(
    {
        "proximity_predicted",
        "proximity_predicted_demoted",
        "model_cascade",
        "model_cascade_demoted",
    }
)
"""Assignment sources that must name the rule that produced them.

Each is an automatic assignment with more than one possible rule behind it,
so the record is traceable only if it says which one ran. The reviewed
sources need no recipe (a person is the rule), and ``proximity_assigned``
and ``model`` are carried through from a surface that already records its
own provenance.
"""

MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES: frozenset[str] = frozenset({"model_cascade"})
"""Machine sources whose ``parent_nucleus_id = None`` is a positive claim.

A cascade emits no-parent from a head trained to answer exactly that
question, so ``None`` on a ``model_cascade`` record asserts that this
model found no in-frame parent: a resolved answer, not a gap. On a
``proximity_predicted`` record ``None`` means instead that the proximity
search found no candidate inside its distance cap, leaving the cilium's
parentage open.

The distinction matters to the ciliation numerator: a resolved machine
no-parent claim leaves the field fully accounted, so a rate can be
computed, while an open prediction must blank the rate. The claim keeps
its model source; ``is_explicit_parent_absence`` stays a person's orphan
mark, and ``is_claimed_parent_absence`` covers both. A claimed absence
resolves its cilium for finalization and supervises the no-parent answer
in training.
"""

_ALLOWED_BASAL_BODY_STATUSES = {
    "annotated",
    "not_visible",
    "predicted",
}
BASAL_BODY_STATUSES_WITH_COORDINATES: frozenset[str] = frozenset({"annotated", "predicted"})
"""Basal-body statuses whose records carry ``row_px`` / ``col_px``.

``annotated`` is a human-placed point and ``predicted`` is a
machine-placed point; both require coordinates.
``not_visible`` records that the annotator could not place a point and
must not carry coordinates. Consumers that bounds-check or render
coordinates should filter through this predicate rather than hardcoding
``"annotated"``.
"""
NUCLEUS_OBJECT_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "accepted",
        "ambiguous",
        "excluded",
    }
)
"""Allowed review states for stored per-nucleus object masks.

``accepted`` objects are truth; ``ambiguous`` and ``excluded`` say the
object's content cannot be trusted and keep it out of training. None of them
says whether a person or a model drew the mask.
"""
ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS = "accepted"
NUCLEUS_OBJECT_PROJECTION_POLICY = "nucleus-object-lowest-id-wins-v1"
"""Deterministic policy for projecting overlapping nucleus objects to labels."""
CILIUM_OBJECT_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "accepted",
        "ambiguous",
        "excluded",
    }
)
"""Allowed review states for stored per-cilium object masks; see
``NUCLEUS_OBJECT_REVIEW_STATUSES``."""
ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS = "accepted"
CILIUM_OBJECT_PROJECTION_POLICY = "cilium-object-lowest-id-wins-v1"
"""Deterministic policy for projecting overlapping cilium objects to labels."""


@dataclass(frozen=True)
class MaskEntry:
    """One named instance mask stored alongside a sample's primary mask.

    A sample package carries one primary mask (addressed by the top-level
    ``mask_sha256`` / ``mask_schema`` fields on SamplePackage). Any further
    mask is stored as a companion MaskEntry, one per semantic role: the
    nucleus instance mask beside a cilium-instance primary, for instance, so
    the parent-nucleus linking tool has both id spaces available.

    Attributes
    ----------
    role : str
        A registered companion role.
    schema_id : str
        A registered mask schema whose classes match the role's; a predicted
        role requires exactly the role's schema.
    sha256 : str
        SHA-256 of the stored mask.
    payload_name : str
        The mask's name inside the package payload.
    """

    role: str
    schema_id: str
    sha256: str
    payload_name: str

    def __post_init__(self) -> None:
        require_non_empty_text(self.role, "role")
        require_non_empty_text(self.schema_id, "schema_id")
        require_non_empty_text(self.payload_name, "payload_name")
        from ciliascope.contracts.companion_roles import (
            get_companion_role,
            validate_mask_role,
        )
        from ciliascope.contracts.mask_schemas import get_mask_schema

        validate_mask_role(self.role)
        role = get_companion_role(self.role)
        try:
            schema = get_mask_schema(self.schema_id)
        except KeyError as err:
            raise ValueError(
                f"schema_id must be a registered mask schema, got {self.schema_id!r}"
            ) from err
        expected_schema = get_mask_schema(role.schema_id)
        if role.predicted and self.schema_id != role.schema_id:
            raise ValueError(
                f"predicted companion mask role {self.role!r} requires "
                f"schema_id {role.schema_id!r}, got {self.schema_id!r}"
            )
        if schema.class_names != expected_schema.class_names:
            raise ValueError(
                f"companion mask role {self.role!r} requires schema classes "
                f"{expected_schema.class_names!r}, got {schema.class_names!r}"
            )
        require_sha256(self.sha256, "sha256")

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "schema_id": self.schema_id,
            "sha256": self.sha256,
            "payload_name": self.payload_name,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> MaskEntry:
        return cls(
            role=str(payload["role"]),
            schema_id=str(payload["schema_id"]),
            sha256=str(payload["sha256"]),
            payload_name=str(payload["payload_name"]),
        )


@dataclass(frozen=True)
class CiliumPolyline:
    """Per-cilium ordered centerline plus width.

    Attributes
    ----------
    cilium_id : int
        The per-cilium primary key, ``>= 1``. Every per-cilium record in a
        SamplePackage keys on this id.
    label_id : int
        The foreign key into the cilium-instance integer-label mask, ``>= 1``.
        Several polylines may share one label when annotators have declared
        overlap on a connected component.
    points : tuple[tuple[float, float], ...]
        At least two ordered ``(row, col)`` coordinates in pixels, finite;
        sub-pixel positions are permitted.
    width_px : float
        The full cilium width in pixels, one constant per centerline. For a
        mask-derived centerline it is the widest tube that still fits inside
        the cilium mask, capped at the measured minimum width: a geometric
        lower bound, not the measured width (the width profile along
        arclength is reported in ``per_cilium_profiles.csv``).
    """

    cilium_id: int
    label_id: int
    points: tuple[tuple[float, float], ...]
    width_px: float

    def __post_init__(self) -> None:
        require_int(self.cilium_id, "cilium_id")
        if self.cilium_id < 1:
            raise ValueError(f"cilium_id must be >= 1 (0 is background), got {self.cilium_id}")
        require_int(self.label_id, "label_id")
        if self.label_id < 1:
            raise ValueError(f"label_id must be >= 1 (0 is background), got {self.label_id}")
        if not isinstance(self.points, tuple) or len(self.points) < 2:
            raise ValueError(
                f"points must be a tuple of at least two (row, col) pairs, got {self.points!r}"
            )
        normalized_points: list[tuple[float, float]] = []
        for index, point in enumerate(self.points):
            if not isinstance(point, tuple) or len(point) != 2:
                raise ValueError(f"points[{index}] must be a (row, col) tuple, got {point!r}")
            row, col = point
            require_real_number(row, f"points[{index}].row")
            require_finite(float(row), f"points[{index}].row")
            require_real_number(col, f"points[{index}].col")
            require_finite(float(col), f"points[{index}].col")
            normalized_points.append((float(row), float(col)))
        object.__setattr__(self, "points", tuple(normalized_points))
        require_positive_float(self.width_px, "width_px")
        object.__setattr__(self, "width_px", float(self.width_px))

    def to_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "label_id": int(self.label_id),
            "points": [[float(row), float(col)] for row, col in self.points],
            "width_px": float(self.width_px),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> CiliumPolyline:
        raw_points = payload.get("points")
        if not isinstance(raw_points, list):
            raise ValueError(
                f"CiliumPolyline payload 'points' must be a list, got {type(raw_points).__name__}"
            )
        points: list[tuple[float, float]] = []
        for index, pair in enumerate(raw_points):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    "CiliumPolyline payload 'points' entries must be "
                    f"(row, col) pairs; points[{index}]={pair!r}"
                )
            row = pair[0]
            col = pair[1]
            require_real_number(row, f"points[{index}].row")
            require_finite(float(row), f"points[{index}].row")
            require_real_number(col, f"points[{index}].col")
            require_finite(float(col), f"points[{index}].col")
            points.append((float(row), float(col)))
        return cls(
            cilium_id=payload["cilium_id"],
            label_id=payload["label_id"],
            points=tuple(points),
            width_px=payload["width_px"],
        )

    def to_manifest_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "label_id": int(self.label_id),
            "width_px": float(self.width_px),
            "points_sha256": self.points_sha256,
        }

    def to_payload_fingerprint_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "label_id": int(self.label_id),
            "width_px": float(self.width_px),
            "points_sha256": self.points_sha256,
        }

    @property
    def points_sha256(self) -> str:
        return hash_cilium_polyline_points(self.points)


@runtime_checkable
class ObjectRecord(Protocol):
    """Shared read surface of a per-object record (nucleus or cilium).

    Both :class:`NucleusObject` and :class:`CiliumObject` satisfy this. The
    overlap controller reads object-mask identity and review status through
    this protocol without branching on target. The per-target id field
    (``nucleus_id`` / ``cilium_id``) is the one field that differs, so it is
    absent here and read through the per-target id accessor.
    """

    mask_sha256: str
    review_status: str


def _validate_object_record(
    record: ObjectRecord,
    *,
    id_field: str,
    id_value: int,
    review_statuses: frozenset[str],
) -> None:
    """Validate and normalise the shared object-record fields in place.

    Both per-object dataclasses share the same mask-hash and review-status
    rules; only the id field name and the allowed review constant set differ.
    The normalised values are written back through ``object.__setattr__``
    because the records are frozen dataclasses.
    """

    require_int(id_value, id_field)
    if id_value < 1:
        raise ValueError(f"{id_field} must be >= 1 (0 is background), got {id_value}")
    require_sha256(record.mask_sha256, "mask_sha256")
    if record.mask_sha256 == "0" * 64:
        raise ValueError("mask_sha256 must identify a real object mask, got all-zero hash")

    review_status = require_text(record.review_status, "review_status")
    if review_status not in review_statuses:
        raise ValueError(
            "review_status must be one of "
            f"{sorted(review_statuses)}, got {review_status!r}"
        )
    object.__setattr__(record, "review_status", review_status)


@dataclass(frozen=True)
class NucleusObject:
    """Stable nucleus identity plus the hash of its stored object mask.

    Where these records exist, the ``labels/nucleus`` label projection is
    derived from the accepted object masks and is not the canonical truth.

    Attributes
    ----------
    nucleus_id : int
        The canonical object key, ``>= 1``, used by parent links and
        object-aware measurement.
    mask_sha256 : str
        SHA-256 of the boolean mask stored at
        ``nucleus_objects/<nucleus_id>/mask`` inside the package payload;
        never the all-zero hash.
    review_status : str
        Whether the geometry is accepted as truth; one of
        :data:`NUCLEUS_OBJECT_REVIEW_STATUSES`.
    """

    nucleus_id: int
    mask_sha256: str
    review_status: str

    def __post_init__(self) -> None:
        _validate_object_record(
            self,
            id_field="nucleus_id",
            id_value=self.nucleus_id,
            review_statuses=NUCLEUS_OBJECT_REVIEW_STATUSES,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "nucleus_id": int(self.nucleus_id),
            "mask_sha256": self.mask_sha256,
            "review_status": self.review_status,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> NucleusObject:
        return cls(
            nucleus_id=payload["nucleus_id"],
            mask_sha256=str(payload["mask_sha256"]),
            review_status=str(payload["review_status"]),
        )

    def to_payload_fingerprint_dict(self) -> dict[str, object]:
        return self.to_dict()


@dataclass(frozen=True)
class CiliumObject:
    """Stable cilium identity plus the hash of its stored object mask.

    The ``labels/mask`` label projection is derived from the accepted object
    masks plus the cilia that exist only as labels, and is not the canonical
    truth for cilia that have these records.

    Attributes
    ----------
    cilium_id : int
        The canonical object key, ``>= 1``, used by parent links,
        basal-body annotations, training targets and per-cilium measurement.
    mask_sha256 : str
        SHA-256 of the boolean mask stored at
        ``cilium_objects/<cilium_id>/mask`` inside the package payload;
        never the all-zero hash.
    review_status : str
        Whether the geometry is accepted as truth; one of
        :data:`CILIUM_OBJECT_REVIEW_STATUSES`.
    """

    cilium_id: int
    mask_sha256: str
    review_status: str

    def __post_init__(self) -> None:
        _validate_object_record(
            self,
            id_field="cilium_id",
            id_value=self.cilium_id,
            review_statuses=CILIUM_OBJECT_REVIEW_STATUSES,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "mask_sha256": self.mask_sha256,
            "review_status": self.review_status,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> CiliumObject:
        return cls(
            cilium_id=payload["cilium_id"],
            mask_sha256=str(payload["mask_sha256"]),
            review_status=str(payload["review_status"]),
        )

    def to_payload_fingerprint_dict(self) -> dict[str, object]:
        return self.to_dict()


@dataclass(frozen=True)
class ParentLink:
    """One per-cilium annotation record: parent-nucleus assignment, base
    endpoint coordinates, and the provenance for both.

    Absence from the package's ``parent_links`` is not an orphan: an omitted
    cilium is unannotated, while ``parent_nucleus_id = None`` is a positive
    claim about the field of view. The annotator who reviewed the package is
    recorded once on ``SamplePackage.annotator``, not per record.

    Attributes
    ----------
    cilium_id : int
        The per-cilium primary key, ``>= 1``. When the package's
        ``cilium_polylines`` is non-empty it matches a
        ``CiliumPolyline.cilium_id`` in the same package; otherwise it is the
        integer label in the cilium-instance mask.
    parent_nucleus_id : int | None
        The cilium's parent nucleus, ``>= 1``, or ``None`` when the cilium
        has no in-frame parent. It matches an accepted
        ``NucleusObject.nucleus_id`` when the package carries nucleus objects
        and otherwise the integer label in the companion nucleus mask.
        ``None`` is allowed only for ``orphan``, ``proximity_predicted``
        (``flagged`` only), ``model_cascade`` and the two demoted sources, and
        is required for ``orphan`` and the demoted sources.
    scope : str
        How the record entered the package: ``none`` for a model inference
        carried through unchanged, ``ephemeral`` for a record reported but
        not saved into the package, ``persistent`` when it is saved there.
        Reviewed, ``proximity_predicted``, ``model_cascade`` and demoted
        records are always ``persistent``. Persistent plus a reviewed source
        is saved ground truth; persistent plus ``proximity_predicted`` is a
        saved machine suggestion whose export eligibility turns on
        ``predicted_confidence``, not on ``scope``.
    base_inference_hash : str | None
        SHA-256 of the model whose prediction the record corrects, so the
        original inference can be reconstructed; ``None`` on a
        hand-annotated record.
    assignment_source : str
        How the parent assignment was produced:

        - ``annotator``: a hand-chosen parent click.
        - ``orphan``: an explicit claim that no in-frame parent exists.
        - ``proximity_assigned``: read but not written; a bulk
          nearest-nucleus pass with no distance limit and no
          one-cilium-per-nucleus step.
        - ``proximity_predicted``: the automatic nearest-nucleus suggestion.
        - ``model``: inference an annotator carried through without editing;
          it stays a machine suggestion, not a parent the annotator chose.
        - ``model_cascade``: the raw assignment a nucleus-then-cilium cascade
          emitted, which nobody has looked at.
        - ``model_cascade_demoted`` and ``proximity_predicted_demoted``: a
          cascade or mask-proximity assignment the solitary-cilium rule
          withdrew.

        ``model_cascade`` is separate from ``model`` because the two make
        different claims: ``model`` means an annotator saw the inference and
        let it stand, ``model_cascade`` that the cascade wrote it and no one
        has seen it; collapsing them would erase the distinction every
        unreviewed-export marking depends on. A ``model_cascade`` record's
        ``None`` parent is a positive no-parent claim from the cascade's
        orphan head (:data:`MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES`).

        The demoted sources record a parent that was assigned and then
        withdrawn when a second cilium claimed the same nucleus. No other
        source can state that: reusing ``model_cascade`` with a null parent
        would assert an absence no head claimed, and dropping the link would
        leave the cilium unaccounted and blank the field's ciliation rate
        (:data:`CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES`).
    base_row_px, base_col_px : float | None
        Reviewed base-endpoint coordinates in image pixel space. Valid only
        on reviewed links (``annotator`` or ``orphan``) and given as a pair,
        both ``None`` or both finite and ``>= 0``, so a half-specified point
        cannot silently degrade downstream geometry. Measurement reads them
        when the tip/base estimator is configured to trust reviewed
        designation over model inference. A machine base estimate is never
        written here, even where one exists (the conditioned cascade's base
        head emits a coordinate per cilium, carried on the cascade's own
        result): these fields feed base-endpoint training targets
        (``ciliascope.training.nnunet.aux_target_sidecar``), and a model
        prediction read back as ground truth would close an unmarked
        self-supervision loop.
    parent_assignment_recipe_id : str | None
        The rule that produced the assignment. Required on the four
        automatic sources (:data:`RECIPE_BEARING_ASSIGNMENT_SOURCES`) and
        refused on every other.
    predicted_confidence : PredictedConfidence | None
        Required on ``proximity_predicted`` records and refused on every
        other source; the cascade, for one, computes no
        best-versus-second-best margin. ``auto_confirmed`` marks a
        clear-winner proximity assignment, accepted by export and measurement
        policy and rendered as Auto-linked; ``flagged`` marks ambiguity (a
        near-tied second candidate, proximity to the distance cap, a sole
        candidate in cap, or no candidate at all). An orphan-candidate
        suggestion is ``flagged`` with ``parent_nucleus_id = None``, a
        combination permitted only at that confidence.
    """

    cilium_id: int
    parent_nucleus_id: int | None
    scope: str
    base_inference_hash: str | None
    assignment_source: str
    base_row_px: float | None = None
    base_col_px: float | None = None
    parent_assignment_recipe_id: str | None = None
    predicted_confidence: PredictedConfidence | None = None

    def __post_init__(self) -> None:
        require_int(self.cilium_id, "cilium_id")
        if self.cilium_id < 1:
            raise ValueError(f"cilium_id must be >= 1 (0 is background), got {self.cilium_id}")
        if self.parent_nucleus_id is not None:
            require_int(self.parent_nucleus_id, "parent_nucleus_id")
            if self.parent_nucleus_id < 1:
                raise ValueError(
                    f"parent_nucleus_id must be >= 1 (0 is background), got "
                    f"{self.parent_nucleus_id}"
                )
        object.__setattr__(self, "scope", require_text(self.scope, "scope"))
        if self.scope not in _ALLOWED_PARENT_LINK_SCOPES:
            raise ValueError(
                f"scope must be one of {sorted(_ALLOWED_PARENT_LINK_SCOPES)}, got {self.scope!r}"
            )
        if self.base_inference_hash is not None:
            require_sha256(self.base_inference_hash, "base_inference_hash")

        object.__setattr__(
            self,
            "assignment_source",
            require_text(self.assignment_source, "assignment_source"),
        )
        if self.assignment_source not in _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES:
            raise ValueError(
                "assignment_source must be one of "
                f"{sorted(_ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES)}, "
                f"got {self.assignment_source!r}"
            )
        object.__setattr__(
            self,
            "parent_assignment_recipe_id",
            (
                None
                if self.parent_assignment_recipe_id is None
                else require_text(
                    self.parent_assignment_recipe_id,
                    "parent_assignment_recipe_id",
                )
            ),
        )
        if self.assignment_source == "orphan" and self.parent_nucleus_id is not None:
            raise ValueError(
                "assignment_source='orphan' requires parent_nucleus_id=None, "
                f"got parent_nucleus_id={self.parent_nucleus_id!r}"
            )
        # Four sources may carry a null parent, each meaning something
        # different: a flagged proximity_predicted saw no nucleus in cap and
        # parentage is still open; a model_cascade is the orphan head's own
        # no-parent claim; a demoted record had a parent and lost it to the
        # solitary-cilium rule; an orphan is a person making the cascade's
        # claim. Per-source enforcement is in the blocks below; this one only
        # excludes every other source.
        if (
            self.assignment_source != "orphan"
            and self.assignment_source != "proximity_predicted"
            and self.assignment_source not in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
            and self.assignment_source not in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES
            and self.parent_nucleus_id is None
        ):
            raise ValueError(
                "non-orphan parent link requires parent_nucleus_id; "
                f"got assignment_source={self.assignment_source!r}"
            )
        if self.assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
            # The whole content of this source is that a parent was taken
            # away, so carrying one would contradict the record.
            if self.parent_nucleus_id is not None:
                raise ValueError(
                    f"assignment_source={self.assignment_source!r} requires "
                    "parent_nucleus_id=None; the source records that the "
                    "assigned parent was withdrawn, so a surviving "
                    f"parent contradicts it, got {self.parent_nucleus_id!r}"
                )
            if self.scope != "persistent":
                raise ValueError(
                    f"assignment_source={self.assignment_source!r} requires "
                    f"scope='persistent', got scope={self.scope!r}"
                )
            if self.parent_assignment_recipe_id is None:
                raise ValueError(
                    f"assignment_source={self.assignment_source!r} requires a "
                    "non-None parent_assignment_recipe_id naming the rule "
                    "whose cardinality constraint withdrew the parent"
                )
            if self.predicted_confidence is not None:
                raise ValueError(
                    "predicted_confidence is not valid for "
                    f"assignment_source={self.assignment_source!r}; a "
                    "withdrawn parent carries no margin verdict"
                )
        elif self.assignment_source == "model_cascade":
            if self.scope != "persistent":
                raise ValueError(
                    "assignment_source='model_cascade' requires "
                    f"scope='persistent', got scope={self.scope!r}"
                )
            if self.parent_assignment_recipe_id is None:
                raise ValueError(
                    "assignment_source='model_cascade' requires a non-None "
                    "parent_assignment_recipe_id naming the cascade's "
                    "assignment rule"
                )
            if self.predicted_confidence is not None:
                raise ValueError(
                    "predicted_confidence is not valid for "
                    "assignment_source='model_cascade'; the cascade computes "
                    "no best-vs-second-best margin verdict"
                )
        elif self.assignment_source == "proximity_predicted":
            if self.scope != "persistent":
                raise ValueError(
                    "assignment_source='proximity_predicted' requires "
                    f"scope='persistent', got scope={self.scope!r}"
                )
            if self.parent_assignment_recipe_id is None:
                raise ValueError(
                    "assignment_source='proximity_predicted' requires "
                    "a non-None parent_assignment_recipe_id"
                )
            if self.predicted_confidence not in PREDICTED_CONFIDENCE_VALUES:
                raise ValueError(
                    "assignment_source='proximity_predicted' requires "
                    f"predicted_confidence in {sorted(PREDICTED_CONFIDENCE_VALUES)}, "
                    f"got predicted_confidence={self.predicted_confidence!r}"
                )
            if self.parent_nucleus_id is None and self.predicted_confidence != "flagged":
                raise ValueError(
                    "assignment_source='proximity_predicted' requires either a "
                    "non-None parent_nucleus_id or predicted_confidence='flagged' "
                    "(orphan-candidate suggestion)"
                )
        else:
            if self.parent_assignment_recipe_id is not None:
                raise ValueError(
                    "parent_assignment_recipe_id is only valid for "
                    "assignment_source in "
                    f"{sorted(RECIPE_BEARING_ASSIGNMENT_SOURCES)}"
                )
            if self.predicted_confidence is not None:
                raise ValueError(
                    "predicted_confidence is only valid for "
                    "assignment_source='proximity_predicted', "
                    f"got assignment_source={self.assignment_source!r}, "
                    f"predicted_confidence={self.predicted_confidence!r}"
                )
        if (
            self.assignment_source in REVIEWED_ASSIGNMENT_SOURCES
            and self.scope != "persistent"
        ):
            raise ValueError(
                "reviewed parent link records require scope='persistent', "
                f"got scope={self.scope!r}"
            )

        has_row = self.base_row_px is not None
        has_col = self.base_col_px is not None
        if has_row != has_col:
            raise ValueError(
                "base_row_px and base_col_px must both be provided or both "
                f"be None, got base_row_px={self.base_row_px!r}, "
                f"base_col_px={self.base_col_px!r}"
            )
        if has_row:
            if self.assignment_source not in REVIEWED_ASSIGNMENT_SOURCES:
                raise ValueError(
                    "base_row_px/base_col_px require a reviewed parent link "
                    f"(assignment_source one of {sorted(REVIEWED_ASSIGNMENT_SOURCES)}), "
                    f"got assignment_source={self.assignment_source!r}"
                )
            require_real_number(self.base_row_px, "base_row_px")
            require_finite(float(self.base_row_px), "base_row_px")
            if float(self.base_row_px) < 0.0:
                raise ValueError(f"base_row_px must be >= 0, got {self.base_row_px}")
            require_real_number(self.base_col_px, "base_col_px")
            require_finite(float(self.base_col_px), "base_col_px")
            if float(self.base_col_px) < 0.0:
                raise ValueError(f"base_col_px must be >= 0, got {self.base_col_px}")

    def to_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "parent_nucleus_id": (
                None if self.parent_nucleus_id is None else int(self.parent_nucleus_id)
            ),
            "scope": self.scope,
            "base_inference_hash": self.base_inference_hash,
            "assignment_source": self.assignment_source,
            "base_row_px": (None if self.base_row_px is None else float(self.base_row_px)),
            "base_col_px": (None if self.base_col_px is None else float(self.base_col_px)),
            "parent_assignment_recipe_id": self.parent_assignment_recipe_id,
            "predicted_confidence": self.predicted_confidence,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ParentLink:
        base = payload.get("base_inference_hash")
        parent_nucleus_id_raw = payload.get("parent_nucleus_id")
        base_row_raw = payload.get("base_row_px")
        base_col_raw = payload.get("base_col_px")
        recipe = payload.get("parent_assignment_recipe_id")
        predicted_confidence_raw = payload.get("predicted_confidence")
        if "assignment_source" not in payload:
            raise ValueError("ParentLink payload missing required 'assignment_source' field")
        return cls(
            cilium_id=payload["cilium_id"],
            parent_nucleus_id=parent_nucleus_id_raw,
            scope=require_text(payload["scope"], "scope"),
            base_inference_hash=(
                None if base is None else require_text(base, "base_inference_hash")
            ),
            assignment_source=require_text(payload["assignment_source"], "assignment_source"),
            base_row_px=base_row_raw,
            base_col_px=base_col_raw,
            parent_assignment_recipe_id=(
                None if recipe is None else require_text(recipe, "parent_assignment_recipe_id")
            ),
            predicted_confidence=(
                None
                if predicted_confidence_raw is None
                else cast(PredictedConfidence, predicted_confidence_raw)
            ),
        )


def is_human_reviewed_parent_link(link: ParentLink) -> bool:
    """Return whether a parent link records an explicit human decision.

    True for an annotator positive click or an explicit orphan claim, both
    persistent. This is strictly stronger than export sufficiency: a
    machine-suggested positive can be sufficient for export without ever
    being human-reviewed (see ``is_export_sufficient_parent_link``).
    """

    if link.scope != "persistent":
        return False
    return link.assignment_source in REVIEWED_ASSIGNMENT_SOURCES


def is_decided_parent_assignment(
    assignment_source: str | None, predicted_confidence: str | None
) -> bool:
    """Return whether a parent assignment is settled rather than open for review.

    Settled are a person's decisions (``REVIEWED_ASSIGNMENT_SOURCES``) and a
    ``proximity_predicted`` link the margin rule auto-confirmed: its nucleus
    was the clear nearest winner, so no reviewer is asked about it again. The
    auto-confirmed link keeps its machine provenance; it is settled, not
    human-reviewed (see ``is_human_reviewed_parent_link``). Every other
    machine record is a suggestion still waiting on a person.

    Takes the two recorded fields rather than a ``ParentLink`` so the same
    rule reads a stored record and a row of the per-cilium CSV, which carries
    them as ``parent_assignment_source`` and
    ``parent_link_predicted_confidence``.
    """

    if assignment_source in REVIEWED_ASSIGNMENT_SOURCES:
        return True
    return (
        assignment_source == "proximity_predicted"
        and predicted_confidence == "auto_confirmed"
    )


def is_explicit_parent_absence(link: ParentLink) -> bool:
    """Return whether a parent link is an explicit human no-parent decision.

    True only for a persistent ``orphan`` record. A machine orphan-candidate
    suggestion (``proximity_predicted`` with ``parent_nucleus_id=None``) is
    not an explicit absence; it is an unresolved prediction that still needs
    an annotator's orphan confirmation.
    """

    if link.scope != "persistent":
        return False
    return link.assignment_source == "orphan" and link.parent_nucleus_id is None


def is_claimed_parent_absence(link: ParentLink) -> bool:
    """Return whether a parent link asserts that its cilium has no in-frame parent.

    True for a person's orphan mark (``is_explicit_parent_absence``) and for
    a cascade model's no-parent answer (a persistent
    ``MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES`` record naming no parent),
    which comes from a head trained to answer exactly that question. Both
    resolve the cilium, and both supervise the no-parent answer in training;
    the record's source still says which of the two it is. The proximity
    rule's "no nucleus in range" record is not a claim: it says the search
    found nothing within its distance cap, which leaves the parentage open.
    """

    if link.scope != "persistent" or link.parent_nucleus_id is not None:
        return False
    return (
        link.assignment_source == "orphan"
        or link.assignment_source in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
    )


def is_proximity_parent_absence(link: ParentLink) -> bool:
    """Return whether the proximity rule found no nucleus in range for this cilium.

    True for a ``proximity_predicted`` record with no parent: every
    nucleus lies beyond the distance cap. That is a suggestion that the
    cilium is an orphan, not a decision: a person confirms it with an
    orphan mark or links the cilium by hand, and until then finalization
    treats it as unresolved (see ``is_explicit_parent_absence``). A
    withdrawn parent is a different case (see
    ``is_withdrawn_parent_link``).
    """

    return link.assignment_source == "proximity_predicted" and link.parent_nucleus_id is None


def is_suggested_parent_absence(link: ParentLink) -> bool:
    """Return whether a rule or a model suggests this cilium has no parent.

    True for the proximity rule's "no nucleus in range" record
    (``is_proximity_parent_absence``) and for a cascade model's no-parent
    claim (a ``MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES`` record with no
    parent). The Link tab offers either for a person to confirm with an
    orphan mark or override with a hand link. Only the model's claim already
    resolves the cilium (``is_claimed_parent_absence``); the proximity record
    leaves it open. A withdrawn parent is not one (see
    ``is_withdrawn_parent_link``), and neither is a person's orphan mark,
    which is a decision.
    """

    if link.parent_nucleus_id is not None:
        return False
    return (
        link.assignment_source == "proximity_predicted"
        or link.assignment_source in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
    )


def is_withdrawn_parent_link(link: ParentLink) -> bool:
    """Return whether a parent was assigned to this cilium and then withdrawn.

    True for the two ``CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES``. The
    cilium has a nucleus in range, but another cilium holds it, so the
    record suggests nothing: in particular it does not suggest an orphan.
    The parentage is an open decision for a person, by a hand link or an
    orphan mark.
    """

    return link.assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES


def is_export_sufficient_parent_link(link: ParentLink) -> bool:
    """Return whether a *positive* parent link is sufficient for export.

    A positive parent link names a real parent nucleus: a person's click
    (``annotator``) or any machine assignment (``MACHINE_PARENT_ASSIGNMENT_SOURCES``).
    Whether a model's assignment is good enough to train on is the
    researcher's call when they save the field for training, so sufficiency
    asks only that the record is a persistent positive; the record keeps its
    source, which is how a reader tells the two apart. This predicate
    concerns positive parent assignments only, so orphan and no-parent
    records always return False; ``is_claimed_parent_absence`` resolves those.
    """

    if link.scope != "persistent":
        return False
    if link.parent_nucleus_id is None:
        return False
    return (
        link.assignment_source == "annotator"
        or link.assignment_source in MACHINE_PARENT_ASSIGNMENT_SOURCES
    )


def is_finalization_eligible_parent_link(link: ParentLink) -> bool:
    """Return whether a parent link is a resolved answer for its cilium.

    A parent link resolves its cilium when it names a parent
    (``is_export_sufficient_parent_link``) or claims there is none, by a
    person's orphan mark or a cascade model's no-parent answer
    (``is_claimed_parent_absence``). A cilium with no record, a session-only
    record, a proximity record that found no nucleus in range, or a withdrawn
    parent has no answer yet and is not eligible.
    """

    return is_export_sufficient_parent_link(link) or is_claimed_parent_absence(link)


def nuclei_parenting_several_cilia(
    links: Iterable[ParentLink],
) -> dict[int, tuple[int, ...]]:
    """Each nucleus that a positive parent link names for more than one cilium.

    Only records that would be exported as a parent
    (:func:`is_export_sufficient_parent_link`) are counted; a session-only
    record or a withdrawn parent names no parent of the package. The cilia
    of each nucleus are sorted by id.
    """

    by_nucleus: dict[int, list[int]] = {}
    for link in links:
        if is_export_sufficient_parent_link(link):
            by_nucleus.setdefault(int(link.parent_nucleus_id), []).append(int(link.cilium_id))
    return {
        nucleus_id: tuple(sorted(cilium_ids))
        for nucleus_id, cilium_ids in sorted(by_nucleus.items())
        if len(cilium_ids) > 1
    }


def several_cilia_on_one_nucleus_warning(
    links: Iterable[ParentLink],
    object_cardinality: str,
) -> str | None:
    """A warning naming each nucleus parenting several cilia, or ``None``.

    A cell usually carries one primary cilium, so a nucleus recorded as the
    parent of two or more cilia is more often two touching nuclei drawn as
    one, or a link to the wrong nucleus, than one cell with several cilia.
    It is still possible biology (centriole amplification, a dividing cell),
    so this is a warning the annotator reads before finalizing and the
    received-package check reports; nothing refuses a package for it. A
    package declaring a multiciliated object type (``multiple_per_nucleus``)
    expects several cilia per nucleus and is not warned.
    """

    if object_cardinality == "multiple_per_nucleus":
        return None
    over_parented = nuclei_parenting_several_cilia(links)
    if not over_parented:
        return None
    named = some_names(
        (
            f"nucleus {nucleus_id} is the parent of cilia {some_names(cilium_ids)}"
            for nucleus_id, cilium_ids in over_parented.items()
        ),
        separator="; ",
    )
    return (
        f"{named[0].upper()}{named[1:]}. A cell usually has one primary cilium: "
        "check this is not two touching nuclei drawn as one (Masks › Parent links)."
    )


def parent_links_for_a_field_without_nuclei(
    links: Iterable[ParentLink],
    cilium_ids: Iterable[int],
) -> tuple[ParentLink, ...]:
    """The parent records of a field its annotator stated holds no nuclei.

    With no nucleus in the frame no cilium has an in-frame parent, so the
    statement answers every cilium's parent question: each is recorded as an
    orphan, the person's claim that it has no parent. A cilium that already
    carries an orphan mark keeps it, with any base point placed on it; any
    other record (a machine's no-parent claim, a suggestion that found no
    nucleus in range) is replaced. Records of cilia not in ``cilium_ids`` are
    left out. A record naming a parent nucleus contradicts the statement and
    is refused.
    """

    by_cilium: dict[int, ParentLink] = {}
    for link in links:
        if link.parent_nucleus_id is not None:
            raise ValueError(
                "a field stated to hold no nuclei cannot record parent nucleus "
                f"{link.parent_nucleus_id} for cilium {link.cilium_id}"
            )
        by_cilium[int(link.cilium_id)] = link
    resolved: list[ParentLink] = []
    for cilium_id in sorted({int(value) for value in cilium_ids}):
        existing = by_cilium.get(cilium_id)
        if existing is not None and is_explicit_parent_absence(existing):
            resolved.append(existing)
            continue
        resolved.append(
            ParentLink(
                cilium_id=cilium_id,
                parent_nucleus_id=None,
                scope="persistent",
                base_inference_hash=None,
                assignment_source="orphan",
            )
        )
    return tuple(resolved)


@dataclass(frozen=True)
class ParentLinkFinalizationPartition:
    """Per-cilium finalization readiness of parent links.

    ``resolved`` cilia carry a finalization-eligible parent answer.
    ``unresolved`` cilia carry none: no record, a session-only record, a
    proximity record that found no nucleus in range, or a withdrawn parent,
    each of which needs a link or an orphan mark.
    """

    resolved: frozenset[int]
    unresolved: frozenset[int]


def partition_parent_link_finalization(
    links: Mapping[int, ParentLink],
    cilium_ids: Iterable[int],
) -> ParentLinkFinalizationPartition:
    """Bucket the cilia in ``cilium_ids`` by parent-link finalization readiness.

    Links recorded for cilia outside ``cilium_ids`` (stale links for absent
    cilia) are ignored here; they are an integrity problem of their own.
    """

    export_ids = {int(cilium_id) for cilium_id in cilium_ids}
    resolved = {
        int(cilium_id)
        for cilium_id, link in links.items()
        if int(cilium_id) in export_ids and is_finalization_eligible_parent_link(link)
    }
    return ParentLinkFinalizationPartition(
        resolved=frozenset(resolved),
        unresolved=frozenset(export_ids - resolved),
    )


def is_accepted_parent_link(link: ParentLink) -> bool:
    """Return whether a parent link is settled for measurement and review display.

    Settled is a person's decision (positive click or orphan mark) or a
    proximity prediction the margin rule auto-confirmed. Measurement's
    per-nucleus rows count only these, and the Link tab draws them as
    settled; every other machine record is drawn as a suggestion. This is a
    statement about who decided, not about what may be trained on (see
    ``is_finalization_eligible_parent_link``). It does not imply reviewed
    base coordinates; consumers of ``base_row_px`` / ``base_col_px`` must use
    ``is_human_reviewed_parent_link``.
    """

    if link.scope != "persistent":
        return False
    if is_explicit_parent_absence(link):
        return True
    if link.parent_nucleus_id is None:
        return False
    return link.assignment_source == "annotator" or (
        link.assignment_source == "proximity_predicted"
        and link.predicted_confidence == "auto_confirmed"
    )


@dataclass(frozen=True)
class BasalBodyAnnotation:
    """One per-cilium basal-body truth record.

    Absence from ``basal_body_annotations`` means the cilium has not been
    annotated for basal-body truth. Downstream filters that need strictly
    human-confirmed truth key on ``status == "annotated"``. The annotator's
    identity is recorded once on ``SamplePackage.annotator``, not per record.

    Attributes
    ----------
    cilium_id : int
        The per-cilium primary key, ``>= 1``. When the package's
        ``cilium_polylines`` is non-empty it matches a
        ``CiliumPolyline.cilium_id`` in the same package; otherwise it is the
        integer label in the cilium-instance mask.
    status : BasalBodyStatus
        The origin and shape of the record:

        - ``annotated``: a positive point a person placed.
        - ``predicted``: a positive point a model-inference run placed. It
          carries coordinates like an annotated record; the status records
          that a model, not a person, placed it, and it supervises training
          like any other point once the field is saved for training.
        - ``not_visible``: the annotator could not place a point for this
          cilium, because no reliable signal is visible or the visible signal
          cannot be assigned confidently to one point.
    scope : str
        A parent-link scope (:data:`PARENT_LINK_SCOPES`); ``persistent`` for
        every status but ``predicted``.
    row_px, col_px : float | None
        The point in image pixel space, finite and ``>= 0``. Required for
        the statuses in :data:`BASAL_BODY_STATUSES_WITH_COORDINATES` and
        refused for ``not_visible``.
    source_recipe_id : str | None
        The producing recipe, in human-readable form. Required for
        ``predicted`` and refused for the person-decided statuses.
    source_model_profile_id : str | None
        The profile of the trained model that placed a ``predicted`` point.
        Every model of one kind shares its recipe, so the recipe names the
        rule and this names the model. Only a point whose recipe is a trained
        model's may carry it, and such a record may also lack it; it is
        written only when present.
    """

    cilium_id: int
    status: BasalBodyStatus
    scope: str
    row_px: float | None = None
    col_px: float | None = None
    source_recipe_id: str | None = None
    source_model_profile_id: str | None = None

    def __post_init__(self) -> None:
        require_int(self.cilium_id, "cilium_id")
        if self.cilium_id < 1:
            raise ValueError(f"cilium_id must be >= 1 (0 is background), got {self.cilium_id}")
        status = require_text(self.status, "status")
        if status not in _ALLOWED_BASAL_BODY_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_ALLOWED_BASAL_BODY_STATUSES)}, got {status!r}"
            )
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "scope", require_text(self.scope, "scope"))
        if self.scope not in _ALLOWED_PARENT_LINK_SCOPES:
            raise ValueError(
                f"scope must be one of {sorted(_ALLOWED_PARENT_LINK_SCOPES)}, got {self.scope!r}"
            )
        if status != "predicted" and self.scope != "persistent":
            raise ValueError(
                "human basal-body records require scope='persistent', "
                f"got scope={self.scope!r}"
            )
        if status == "predicted":
            if self.source_recipe_id is None:
                raise ValueError(
                    "status 'predicted' requires a non-None "
                    "source_recipe_id naming the recipe that produced "
                    "the point"
                )
            object.__setattr__(
                self,
                "source_recipe_id",
                require_text(self.source_recipe_id, "source_recipe_id"),
            )
        elif self.source_recipe_id is not None:
            raise ValueError(
                f"status {status!r} must not carry a source_recipe_id; "
                "only predicted records name a producing recipe"
            )
        if self.source_model_profile_id is not None:
            if status != "predicted" or not is_model_predicted_base_recipe(
                self.source_recipe_id
            ):
                raise ValueError(
                    "only a point a trained model predicted carries a "
                    "source_model_profile_id; this record's recipe is "
                    f"{self.source_recipe_id!r}"
                )
            object.__setattr__(
                self,
                "source_model_profile_id",
                require_text(self.source_model_profile_id, "source_model_profile_id"),
            )

        has_row = self.row_px is not None
        has_col = self.col_px is not None
        if status in BASAL_BODY_STATUSES_WITH_COORDINATES:
            if not has_row or not has_col:
                raise ValueError(f"status {status!r} requires row_px and col_px")
            require_nonnegative_finite_coordinate(self.row_px, "row_px")
            require_nonnegative_finite_coordinate(self.col_px, "col_px")
            return

        if has_row or has_col:
            raise ValueError(
                "row_px and col_px must be None unless status is "
                f"one of {sorted(BASAL_BODY_STATUSES_WITH_COORDINATES)}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "cilium_id": int(self.cilium_id),
            "status": self.status,
            "row_px": None if self.row_px is None else float(self.row_px),
            "col_px": None if self.col_px is None else float(self.col_px),
            "scope": self.scope,
            "source_recipe_id": self.source_recipe_id,
            # Written only when known, so a record without it reads back
            # exactly as it was written.
            **(
                {"source_model_profile_id": self.source_model_profile_id}
                if self.source_model_profile_id is not None
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> BasalBodyAnnotation:
        recipe = payload.get("source_recipe_id")
        model_profile = payload.get("source_model_profile_id")
        return cls(
            cilium_id=payload["cilium_id"],
            status=payload["status"],
            row_px=payload.get("row_px"),
            col_px=payload.get("col_px"),
            scope=require_text(payload["scope"], "scope"),
            source_recipe_id=(None if recipe is None else require_text(recipe, "source_recipe_id")),
            source_model_profile_id=(
                None
                if model_profile is None
                else require_text(model_profile, "source_model_profile_id")
            ),
        )


def is_human_reviewed_basal_body(annotation: BasalBodyAnnotation) -> bool:
    """Return whether a basal-body record is a person's decision.

    True for a persistent annotated point or a persistent not-visible claim.
    A predicted point is a model's coordinate, which nobody confirmed, even
    though it is export-sufficient and supervises training (see
    ``is_export_sufficient_basal_body``); held-out and checkpoint-selection
    scoring leave it out of the truth.
    """

    if annotation.scope != "persistent":
        return False
    return annotation.status in {"annotated", "not_visible"}


def is_explicit_basal_absence(annotation: BasalBodyAnnotation) -> bool:
    """Return whether a basal-body record is an explicit not-visible decision."""

    return annotation.scope == "persistent" and annotation.status == "not_visible"


def is_export_sufficient_basal_body(annotation: BasalBodyAnnotation) -> bool:
    """Return whether a *positive* basal-body point is sufficient for export.

    A positive basal-body point carries coordinates: a person's ``annotated``
    point or a model's ``predicted`` one. Either is sufficient once persistent;
    whether a model's point is good enough to train on is the researcher's
    call when they save the field for training, and the status keeps saying
    which kind of point it is. The not-visible decision is an explicit absence
    resolved by ``is_explicit_basal_absence``, not here.
    """

    if annotation.scope != "persistent":
        return False
    return annotation.status in BASAL_BODY_STATUSES_WITH_COORDINATES


def is_finalization_eligible_basal_body(annotation: BasalBodyAnnotation) -> bool:
    """Return whether a basal-body record is a resolved answer for its cilium.

    Eligible records are a positive point (see
    ``is_export_sufficient_basal_body``) or an explicit not-visible decision.
    """

    return is_export_sufficient_basal_body(annotation) or is_explicit_basal_absence(
        annotation
    )


@dataclass(frozen=True)
class SampleAnnotationStatus:
    """Per-layer annotation completion status for one sample package.

    The status block lets collaborators save incomplete work without letting
    downstream training or evaluation mistake partial truth for complete
    truth. It is derived from the package content
    (:func:`ciliascope.contracts.annotation_status.derive_annotation_status`).

    Attributes
    ----------
    cilium_mask, nucleus_mask, parent_nucleus_links, basal_bodies : AnnotationLayerStatus
        ``complete``, ``incomplete`` or ``not_applicable`` for each layer.
    cilium_count : int
        Number of cilia.
    parent_link_count : int
        Number of parent-link records; at most ``cilium_count``.
    explicit_orphan_count : int
        Parent-link records with no parent nucleus; at most
        ``parent_link_count``.
    basal_body_record_count : int
        Number of basal-body records; at most ``cilium_count``.
    """

    cilium_mask: AnnotationLayerStatus
    nucleus_mask: AnnotationLayerStatus
    parent_nucleus_links: AnnotationLayerStatus
    basal_bodies: AnnotationLayerStatus
    cilium_count: int
    parent_link_count: int = 0
    explicit_orphan_count: int = 0
    basal_body_record_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "cilium_mask",
            require_annotation_layer_status(self.cilium_mask, "cilium_mask"),
        )
        object.__setattr__(
            self,
            "nucleus_mask",
            require_annotation_layer_status(self.nucleus_mask, "nucleus_mask"),
        )
        object.__setattr__(
            self,
            "parent_nucleus_links",
            require_annotation_layer_status(
                self.parent_nucleus_links,
                "parent_nucleus_links",
            ),
        )
        object.__setattr__(
            self,
            "basal_bodies",
            require_annotation_layer_status(self.basal_bodies, "basal_bodies"),
        )
        for field_name in (
            "cilium_count",
            "parent_link_count",
            "explicit_orphan_count",
            "basal_body_record_count",
        ):
            value = getattr(self, field_name)
            require_int(value, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0, got {value}")
        if self.parent_link_count > self.cilium_count:
            raise ValueError(
                "parent_link_count cannot exceed cilium_count, got "
                f"{self.parent_link_count} > {self.cilium_count}"
            )
        if self.explicit_orphan_count > self.parent_link_count:
            raise ValueError(
                "explicit_orphan_count cannot exceed parent_link_count, got "
                f"{self.explicit_orphan_count} > {self.parent_link_count}"
            )
        if self.basal_body_record_count > self.cilium_count:
            raise ValueError(
                "basal_body_record_count cannot exceed cilium_count, got "
                f"{self.basal_body_record_count} > {self.cilium_count}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "cilium_mask": self.cilium_mask,
            "nucleus_mask": self.nucleus_mask,
            "parent_nucleus_links": self.parent_nucleus_links,
            "basal_bodies": self.basal_bodies,
            "cilium_count": int(self.cilium_count),
            "parent_link_count": int(self.parent_link_count),
            "explicit_orphan_count": int(self.explicit_orphan_count),
            "basal_body_record_count": int(self.basal_body_record_count),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SampleAnnotationStatus:
        return cls(
            cilium_mask=payload["cilium_mask"],
            nucleus_mask=payload["nucleus_mask"],
            parent_nucleus_links=payload["parent_nucleus_links"],
            basal_bodies=payload["basal_bodies"],
            cilium_count=payload["cilium_count"],
            parent_link_count=payload["parent_link_count"],
            explicit_orphan_count=payload["explicit_orphan_count"],
            basal_body_record_count=payload["basal_body_record_count"],
        )


ModelIdentityKind = Literal["content_hash", "runner_builtin"]


@dataclass(frozen=True)
class ProducingModelIdentity(ContractMixin):
    """Exact producer identity for a model-authored package mask.

    Attributes
    ----------
    profile_id : str
        The model profile that produced the mask.
    target_role : str
        The mask role the model predicts (``nucleus`` or ``cilium``).
    runner_id, artifact_format : str
        The runner that executed the model and the format of its artifact.
    identity_kind : ModelIdentityKind
        ``content_hash`` for a model identified by the hash of its content,
        ``runner_builtin`` for one identified by the runner and runtime
        package that supply it, with no content hash.
    content_sha256_kind, content_sha256 : str | None
        What was hashed and its SHA-256. Required for ``content_hash`` and
        refused for ``runner_builtin``.
    runtime_package : str | None
        The package that ran the model. Required for ``runner_builtin``;
        for ``content_hash`` given together with its version or not at all.
    runtime_package_version : str | None
        That package's version; ``None`` when it is an unbuilt source
        checkout, never a placeholder.
    """

    profile_id: str
    target_role: str
    runner_id: str
    artifact_format: str
    identity_kind: ModelIdentityKind
    content_sha256_kind: str | None = None
    content_sha256: str | None = None
    runtime_package: str | None = None
    runtime_package_version: str | None = None

    def __post_init__(self) -> None:
        profile_id = provenance_text(self.profile_id, "profile_id")
        target_role = provenance_text(self.target_role, "target_role")
        runner_id = provenance_text(self.runner_id, "runner_id")
        artifact_format = provenance_text(
            self.artifact_format, "artifact_format"
        )
        identity_kind = require_member(
            self.identity_kind,
            "identity_kind",
            {"content_hash", "runner_builtin"},
        )
        content_sha256_kind = optional_provenance_text(
            self.content_sha256_kind,
            "content_sha256_kind",
        )
        content_sha256 = optional_provenance_text(
            self.content_sha256,
            "content_sha256",
        )
        runtime_package = optional_provenance_text(
            self.runtime_package,
            "runtime_package",
        )
        runtime_package_version = optional_provenance_text(
            self.runtime_package_version,
            "runtime_package_version",
        )
        if identity_kind == "content_hash":
            if content_sha256_kind is None or content_sha256 is None:
                raise ValueError(
                    "content_hash model identities require content_sha256_kind "
                    "and content_sha256"
                )
            require_sha256(content_sha256, "content_sha256")
            if (runtime_package is None) != (runtime_package_version is None):
                raise ValueError(
                    "content_hash model identities populate runtime_package "
                    "and runtime_package_version together"
                )
        else:
            if content_sha256_kind is not None or content_sha256 is not None:
                raise ValueError(
                    "runner_builtin model identities must not carry a content hash"
                )
            # The runtime package is always named. Its version is absent,
            # never a placeholder, when the package is a source checkout with
            # no built version.
            if runtime_package is None:
                raise ValueError(
                    "runner_builtin model identities require runtime_package"
                )
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "target_role", target_role)
        object.__setattr__(self, "runner_id", runner_id)
        object.__setattr__(self, "artifact_format", artifact_format)
        object.__setattr__(self, "identity_kind", identity_kind)
        object.__setattr__(self, "content_sha256_kind", content_sha256_kind)
        object.__setattr__(self, "content_sha256", content_sha256)
        object.__setattr__(self, "runtime_package", runtime_package)
        object.__setattr__(self, "runtime_package_version", runtime_package_version)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "profile_id": self.profile_id,
            "target_role": self.target_role,
            "runner_id": self.runner_id,
            "artifact_format": self.artifact_format,
            "identity_kind": self.identity_kind,
        }
        if self.content_sha256_kind is not None:
            payload["content_sha256_kind"] = self.content_sha256_kind
        if self.content_sha256 is not None:
            payload["content_sha256"] = self.content_sha256
        if self.runtime_package is not None:
            payload["runtime_package"] = self.runtime_package
        if self.runtime_package_version is not None:
            payload["runtime_package_version"] = self.runtime_package_version
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ProducingModelIdentity:
        if not isinstance(payload, Mapping):
            raise TypeError(
                "producing model identity payload must be a mapping, got "
                f"{type(payload).__name__}"
            )
        return cls(
            profile_id=payload["profile_id"],
            target_role=payload["target_role"],
            runner_id=payload["runner_id"],
            artifact_format=payload["artifact_format"],
            identity_kind=payload["identity_kind"],  # type: ignore[arg-type]
            content_sha256_kind=payload.get("content_sha256_kind"),  # type: ignore[arg-type]
            content_sha256=payload.get("content_sha256"),  # type: ignore[arg-type]
            runtime_package=payload.get("runtime_package"),  # type: ignore[arg-type]
            runtime_package_version=payload.get("runtime_package_version"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ImportedPredictionSource(ContractMixin):
    """Raw prediction bytes and exact model identity accepted into a workflow mask.

    Attributes
    ----------
    raw_prediction_sha256 : str
        SHA-256 of the raw prediction that was accepted.
    model_identity : ProducingModelIdentity
        The model that produced it.
    """

    raw_prediction_sha256: str
    model_identity: ProducingModelIdentity

    def __post_init__(self) -> None:
        digest = str(self.raw_prediction_sha256)
        require_sha256(digest, "raw_prediction_sha256")
        if not isinstance(self.model_identity, ProducingModelIdentity):
            raise TypeError(
                "model_identity must be ProducingModelIdentity, got "
                f"{type(self.model_identity).__name__}"
            )
        object.__setattr__(self, "raw_prediction_sha256", digest)

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_prediction_sha256": self.raw_prediction_sha256,
            "model_identity": self.model_identity.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ImportedPredictionSource:
        if not isinstance(payload, Mapping):
            raise TypeError(
                "imported prediction source must be a mapping, got "
                f"{type(payload).__name__}"
            )
        return cls(
            raw_prediction_sha256=str(payload["raw_prediction_sha256"]),
            model_identity=ProducingModelIdentity.from_dict(
                payload["model_identity"]  # type: ignore[arg-type]
            ),
        )


_ALLOWED_DERIVED_METADATA_SOURCES: frozenset[str] = frozenset(
    {"filename_regex", "folder_name_recipe_derived"}
)


@dataclass(frozen=True)
class DerivedMetadataEntry:
    """One split-metadata field a sample-id recipe supplied at finalization.

    Held in the package's ``derived_metadata`` block, separate from the
    verbatim recorded field it derives, so the recorded value stays the
    unaltered intake record while the derived identity stays reversible.
    Identity fields (``slide_id``, ``experiment_id``) may be entered here: the
    block carries its own schema and is not bound by the recorded-field
    recipe-attribution set, which excludes identity by design.

    Attributes
    ----------
    value : str
        The derived value, non-empty.
    source : MetadataSource
        How the recipe produced it: ``filename_regex`` for a value lifted
        verbatim from one capture, ``folder_name_recipe_derived`` for one a
        template synthesized from several captures.
    source_recipe_id : str
        The producing recipe, non-empty.
    kind : {"filled", "superseded"}
        ``filled`` when the recorded field was absent and the recipe
        supplied it; ``superseded`` when a recorded value failed a declared
        validity rule and the recipe replaced it.
    superseded_value, rule : str | None
        For ``superseded`` only, and then required: the replaced value and
        the rule that fired, so no recorded value is silently dropped.
    """

    value: str
    source: MetadataSource
    source_recipe_id: str
    kind: Literal["filled", "superseded"]
    superseded_value: str | None = None
    rule: str | None = None

    def __post_init__(self) -> None:
        value = str(self.value)
        if not value.strip():
            raise ValueError("derived_metadata value must be a non-empty string")
        if self.source not in _ALLOWED_DERIVED_METADATA_SOURCES:
            raise ValueError(
                "derived_metadata source must be one of "
                f"{sorted(_ALLOWED_DERIVED_METADATA_SOURCES)}, got {self.source!r}"
            )
        recipe_id = str(self.source_recipe_id)
        if not recipe_id.strip():
            raise ValueError("derived_metadata source_recipe_id must be non-empty")
        if self.kind not in ("filled", "superseded"):
            raise ValueError(
                f"derived_metadata kind must be filled or superseded, got {self.kind!r}"
            )
        if self.kind == "superseded":
            if self.superseded_value is None or not str(self.superseded_value).strip():
                raise ValueError(
                    "a superseded derived_metadata entry must keep the recorded "
                    "value it replaced in superseded_value"
                )
            if self.rule is None or not str(self.rule).strip():
                raise ValueError(
                    "a superseded derived_metadata entry must name the validity "
                    "rule that fired in rule"
                )
        elif self.superseded_value is not None or self.rule is not None:
            raise ValueError(
                "a filled derived_metadata entry supersedes nothing, so "
                "superseded_value and rule must be absent"
            )
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "source_recipe_id", recipe_id)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "value": self.value,
            "source": self.source,
            "source_recipe_id": self.source_recipe_id,
            "kind": self.kind,
        }
        if self.superseded_value is not None:
            payload["superseded_value"] = self.superseded_value
        if self.rule is not None:
            payload["rule"] = self.rule
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> DerivedMetadataEntry:
        if not isinstance(payload, Mapping):
            raise TypeError(
                "derived_metadata entry must be a mapping, got "
                f"{type(payload).__name__}"
            )
        superseded_value = payload.get("superseded_value")
        rule = payload.get("rule")
        return cls(
            value=str(payload["value"]),
            source=cast(MetadataSource, str(payload["source"])),
            source_recipe_id=str(payload["source_recipe_id"]),
            kind=cast(Literal["filled", "superseded"], str(payload["kind"])),
            superseded_value=(
                None if superseded_value is None else str(superseded_value)
            ),
            rule=None if rule is None else str(rule),
        )


@dataclass(frozen=True)
class NucleusInstanceProvenance(ContractMixin):
    """Per-nucleus provenance for a diameter estimated from a visible arc.

    Attributes
    ----------
    nucleus_id : int
        The nucleus, positive.
    diameter_estimated_from_arc : bool
        Always ``True``: records exist only for arc-estimated nuclei.
    visible_arc_angle_deg : float
        The visible boundary arc the circle was fitted to, in degrees, in
        (0, 360].
    fitted_diameter_um : float
        The fitted circle's diameter in micrometres, positive.
    pixel_set_sha256 : str | None
        Digest of the nucleus's pixels in the mask the circle was fitted to
        (:func:`nucleus_pixel_digest`), lowercase hex. It is what shows the
        record still describes the nucleus: a nucleus edited by hand since
        has other pixels, and its record no longer holds
        (:func:`arc_fit_records_still_describing`). A record without it
        cannot be shown to describe anything.
    """

    nucleus_id: int
    diameter_estimated_from_arc: bool
    visible_arc_angle_deg: float
    fitted_diameter_um: float
    pixel_set_sha256: str | None = None

    def __post_init__(self) -> None:
        require_int(self.nucleus_id, "nucleus_id")
        if self.nucleus_id <= 0:
            raise ValueError(f"nucleus_id must be positive, got {self.nucleus_id}")
        if self.diameter_estimated_from_arc is not True:
            raise ValueError(
                "diameter_estimated_from_arc records are only written for arc-estimated nuclei"
            )
        require_real_number(self.visible_arc_angle_deg, "visible_arc_angle_deg")
        require_finite(float(self.visible_arc_angle_deg), "visible_arc_angle_deg")
        if not (0.0 < float(self.visible_arc_angle_deg) <= 360.0):
            raise ValueError(
                f"visible_arc_angle_deg must be in (0, 360], got {self.visible_arc_angle_deg!r}"
            )
        require_positive_float(self.fitted_diameter_um, "fitted_diameter_um")
        if self.pixel_set_sha256 is not None and (
            not isinstance(self.pixel_set_sha256, str)
            or len(self.pixel_set_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.pixel_set_sha256)
        ):
            raise ValueError(
                "pixel_set_sha256 must be a lowercase hex sha256 digest, got "
                f"{self.pixel_set_sha256!r}"
            )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "nucleus_id": self.nucleus_id,
            "diameter_estimated_from_arc": self.diameter_estimated_from_arc,
            "visible_arc_angle_deg": float(self.visible_arc_angle_deg),
            "fitted_diameter_um": float(self.fitted_diameter_um),
        }
        if self.pixel_set_sha256 is not None:
            payload["pixel_set_sha256"] = self.pixel_set_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> NucleusInstanceProvenance:
        raw_flag = payload["diameter_estimated_from_arc"]
        if not isinstance(raw_flag, bool):
            raise TypeError(
                f"diameter_estimated_from_arc must be a bool, got {type(raw_flag).__name__}"
            )
        return cls(
            nucleus_id=payload["nucleus_id"],
            diameter_estimated_from_arc=raw_flag,
            visible_arc_angle_deg=float(payload["visible_arc_angle_deg"]),
            fitted_diameter_um=float(payload["fitted_diameter_um"]),
            pixel_set_sha256=(
                None
                if payload.get("pixel_set_sha256") is None
                else str(payload["pixel_set_sha256"])
            ),
        )


def nucleus_pixel_digest(nucleus_labels, nucleus_id: int) -> str:
    """The sha256 digest of one nucleus's pixels and the shape of their mask.

    The digest covers the mask's shape and the sorted flat indices of the
    pixels labelled ``nucleus_id``, so two masks give the same digest only
    when the nucleus holds the same pixels of a mask of the same shape. An
    edit that moves pixels, keeping their number or not, changes it.
    """

    import numpy as np

    from ciliascope.hashing import hash_sample_array

    labels = np.asarray(nucleus_labels)
    indices = np.flatnonzero(labels.ravel() == int(nucleus_id))
    # The mask's shape first, then the indices, as one array of 64-bit
    # integers under the canonical array digest.
    return hash_sample_array(
        np.concatenate([np.asarray(labels.shape, dtype=np.int64), indices.astype(np.int64)])
    )


def arc_fit_records_still_describing(
    records: Iterable[NucleusInstanceProvenance],
    nucleus_labels,
) -> tuple[NucleusInstanceProvenance, ...]:
    """The arc-fit records whose nucleus is as it was when its circle was fitted.

    A record holds while its nucleus in ``nucleus_labels`` has the pixels
    whose digest it recorded with the fit. A hand edit changes them, and a
    fitted diameter that no longer describes the shape would claim
    something false of it, so the record is dropped; so is a record that
    recorded no digest.
    """

    return tuple(
        record
        for record in records
        if record.pixel_set_sha256 is not None
        and nucleus_pixel_digest(nucleus_labels, int(record.nucleus_id))
        == record.pixel_set_sha256
    )


@dataclass(frozen=True)
class SamplePackage(ContractMixin):
    """Manifest describing one exported sample package.

    Which schema versions are read, and what a field a manifest does not
    carry means, are set out in the module notes. Every
    provenance field is real or absent: a present value is non-empty and is
    refused if it matches the placeholder vocabulary (``unknown``, ``n/a``,
    ``tbd`` ...).

    Attributes
    ----------
    sample_id : str
        The sample's identity.
    payload_path : Path
        Where the package's arrays are stored.
    pixel_size_um : float
        Pixel size in µm/px, positive.
    pixel_size_um_source : PixelSizeSource
        Where the pixel size came from.
    annotator : str | None
        The real human annotator. The annotator-disjoint split assembler
        groups by this value, so a fake identity would silently exclude the
        sample or corrupt the held-out batch; the napari plugin gates
        Finalize on a real annotator before the export can proceed. ``None``
        is admitted only for a package no person touched, every mask of which
        a model named in ``prediction_source_model_identities`` produced: the
        shape a headless inference-and-measure run produces. The
        alternatives would write a person who never saw the field, or a model
        id into a field whose consumers read it as a person. A reader that
        groups by annotator treats ``None`` as outside the annotated corpus
        rather than as a group; ``_validate_annotator_absence`` enforces that
        absence only ever means the machine-produced case.
    slide_id : str | None
        Physical slide or well identity (for example ``A1``), from a real
        source (Leica .xlef, well-letter filename) or typed by the annotator;
        ``None`` when no real slide identity exists. The value/source
        consistency rule forbids a value with no source or a source with no
        value, so the per-object measurement CSV and any leave-one-slide-out
        grouping never see a fabricated identity. The package directory key
        falls back to the source fingerprint when the slide is absent, so
        finalization does not depend on this field.
    image_sha256, mask_sha256 : str
        SHA-256 of the image and of the primary mask.
    source_fingerprint : str
        SHA-256 over the source bytes (and optional field-of-view identity)
        the package was derived from. It anchors a reopened package to the
        source identity that ``source_fingerprint_for_paths`` and
        ``source_fingerprint_for_bytes`` produce in
        ``ciliascope.io.workspace.working_annotations``, so a working
        snapshot autosaved against the source survives reopening and
        re-export. Required: the writer refuses a package without it and
        the reader refuses to load one missing it.
    plugin_version : str | None
        Version of the CiliaSCOPE build that wrote the package, so per-cilium
        measurements trace to the exact build that produced them. Writers
        fill it from ``ciliascope.provenance_version``; test fixtures stamp
        ``0.0.0+test``. ``None`` when the writing code was an unbuilt source
        checkout with no version, a different fact from a named build and
        kept as absence.
    mask_schema : str
        The registered schema of the primary mask.
    companion_masks : Mapping[str, MaskEntry]
        Further masks by role.
    parent_links : tuple[ParentLink, ...]
        One parent-nucleus record per annotated cilium.
    cilium_polylines : tuple[CiliumPolyline, ...]
        Cilium centerlines; when present, every per-cilium record keys on
        their ids.
    cilium_objects, nucleus_objects : tuple[CiliumObject, ...], tuple[NucleusObject, ...]
        Per-object masks with their review status.
    cilium_object_projection_policy, nucleus_object_projection_policy : str | None
        The policy that projects overlapping objects to labels
        (:data:`CILIUM_OBJECT_PROJECTION_POLICY`,
        :data:`NUCLEUS_OBJECT_PROJECTION_POLICY`); required when the
        corresponding objects are present.
    basal_body_annotations : tuple[BasalBodyAnnotation, ...]
        One basal-body record per annotated cilium.
    annotation_status : SampleAnnotationStatus | None
        Per-layer completion status.
    channels : SampleChannels
        The image's channels and the markers bound to them.
    spec_overrides : SpecOverrides
        Overrides of the channel specification.
    overlay_derived : bool
        True only when the channels were split from a packed RGB-overlay
        export rather than a raw acquisition. Overlay intensities are not
        raw acquisition (clipping at the container's bit depth and a possible
        display gamma are unverifiable), so a downstream reader must be able
        to tell. Absent from a raw package's manifest, as are the two
        fields below: absence means raw.
    overlay_source_planes : tuple[int, ...] | None
        The colour planes of the source array that carried signal.
    overlay_source_plane_count : int | None
        The source's plane count before empty planes were dropped.
    confirmed_no_cilia : bool
        The annotator confirmed through Save for training's explicit
        confirmation that the field genuinely holds no cilia: a
        true-negative example and valid ground truth, distinct from an
        unfinished field whose cilium mask happens to be empty. Absent from
        every ordinary manifest, so absence carries no claim either way.
    confirmed_no_nuclei : bool
        The annotator stated that the field holds no nuclei (cilia whose
        cells lie outside the frame, for instance). The package then holds an
        empty nucleus mask counted as complete, and no parent link names a
        nucleus. Elsewhere an empty nucleus mask means the nuclei were not
        annotated.
    marker_entries : tuple[MarkerLibraryEntry, ...]
        The marker-library definition of each bound marker the built-in
        library does not define (a lab's own stain), sorted by marker id, so
        the package can be read where that marker was never declared. Every
        entry names a marker a channel binds.
    source_lab : str | None
        The lab that sent the package, as it named itself on the annotator
        export or as the receiving lab named it at intake. Held-out
        evaluation groups by it, so a model can be scored on a lab whose
        images it never trained on. ``None`` when no lab was named, never a
        stand-in. It describes where the package came from, not its
        annotation, so the finalization record does not attest it, and an
        export or intake may add it to a finalized package without
        invalidating that record.
    object_cardinality : ObjectCardinality
        How many cilia one nucleus may parent in this material
        (:data:`ObjectCardinality`). Stamped at export from the operator's
        declared object type and read back by returned-package QC and by the
        ciliation numerator, so all three resolve the fact from one place.
        The default is a statement, not a placeholder: below schema 9 the
        field did not exist and those packages recorded their links under
        the solitary primary-cilium rule, so they are ``one_per_nucleus``.
        From schema 9 it is written explicitly and the reader requires it,
        so the schema version tells a declaration from an inference.
    prediction_source_model_ids : dict[str, str | None]
        The model id behind each predicted companion mask, by role.
    prediction_source_model_identities : dict[str, ProducingModelIdentity]
        The exact producing model of each predicted companion mask, by role.
    imported_prediction_sources : dict[str, ImportedPredictionSource]
        The raw prediction each imported-prediction companion mask accepted,
        by role.
    nucleus_instance_provenance : tuple[NucleusInstanceProvenance, ...]
        Arc-fit records of nuclei whose diameter was estimated from a
        visible arc; at most one per nucleus.
    cilium_length_bounds : CiliumLengthBoundsReport | None
        What the cilium detection bounds did to the prediction the cilia
        came from: the length span a detection had to fall inside, the
        quantity compared against it, and the detection labels dropped at
        each end. It describes that prediction and is kept when the cilia are
        later corrected by hand. ``None`` for a package whose cilia came from
        no bounded prediction, such as a hand annotation, a different fact
        from a pass that dropped nothing. On a field with no cilia it tells
        "none detected" from "all dropped".
    cilium_length_bounds_objects_edited_by_hand : bool | None
        Whether the cilia were edited by hand after that prediction:
        ``False`` when they are the prediction's objects as it placed them,
        ``True`` when a person added, removed or reshaped any since, so the
        record no longer describes every object. Present exactly when
        ``cilium_length_bounds`` is.
    nucleus_size_filter : NucleusSizeFilterRecord | None
        The nucleus size filter the producing run applied to the model's
        nuclei before linking cilia to them: its settings and how many nuclei
        it removed. The unfiltered nuclei are the ``nucleus_predicted``
        companion. ``None`` where no such filter ran, a different fact from a
        filter that removed nothing.
    derived_from_sample_id, derived_from_sample_fingerprint, derivation_id : str | None
        For a package derived from another sample package: that package's
        sample id and fingerprint and the derivation's id. All three or none.
    derived_metadata : Mapping[str, DerivedMetadataEntry]
        Split-metadata values a sample-id recipe supplied at finalization,
        by field name (``slide_id``, ``experiment_id``, ``position``). Kept
        apart from the verbatim recorded fields so each recorded value stays
        the unaltered intake record; the split reader prefers a derived value
        here over the recorded field. Empty where no recipe ran.
    sample_id_source, slide_id_source, annotator_source : MetadataSource | None
        Where ``sample_id``, ``slide_id`` and ``annotator`` came from. No
        default names a source: a populated field whose source the caller
        left out is refused by the metadata-pair validation rather than
        recorded as hand-entered.
    experiment_id : str | None
        Container or project identity above slide, populated when the source
        carries a project-level sidecar (Leica .xlef) or a parent-directory
        hint that separates two slides whose well-letter sample stems collide
        (two project exports both containing ``A1-Image001--C00.tif``, say);
        ``None`` for a single-image import with no container metadata.
    microscope, protocol, cell_line, condition, replicate, position, objective : str | None
        Cohort metadata of the image.
    acquisition_date : str | None
        Calendar date of acquisition, ISO-8601 ``YYYY-MM-DD``.
    glucose_mM, insulin_nM : float | None
        Medium glucose (millimolar) and insulin (nanomolar) concentrations.
        The mixed-case unit suffixes are the convention these concentrations
        carry in the lab notebook and the source folder names.
    <field>_source, <field>_source_recipe_id : MetadataSource | None, str | None
        For each metadata field above, where its value came from and the
        recipe that produced it (:mod:`ciliascope.contracts.provenance`).
    package_schema_version : int
        The schema version the manifest was read at; the writer always writes
        :data:`CURRENT_PACKAGE_SCHEMA_VERSION`.
    root_dir : Path | None
        The package folder, when the package was read from one.
    pixel_size_um_cross_checked_sources : tuple[PixelSizeSource, ...]
        The cross-source agreement evidence behind ``pixel_size_um``: every
        other source that took part, whether the verdict was silent
        agreement or a warning. Empty in the single-source case (no
        cross-check ran, or only one probe returned a value). Never includes
        ``pixel_size_um_source`` itself, a pairing with no provenance value.
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px : float | None
        The largest gap, in absolute µm/px, between the resolved pixel size
        and any other probe when the cross-check returned a warning: one
        source had clearly tighter parsed precision, the others disagreed
        beyond their pair tolerance, and the higher-precision source won.
        For a value a person typed and kept over the one the image's metadata
        states, the gap between the two. ``None`` on the agreement and
        single-source paths. A value requires a non-empty
        ``pixel_size_um_cross_checked_sources``, so a reader sees the warning
        in context rather than as a bare magnitude.
    pixel_size_um_cross_checked_stated_um_per_px : Mapping[str, float]
        The pixel size each cross-checked source states, in µm/px, by
        source: the value a typed pixel size was kept over, or the values the
        resolved one was checked against. Recorded as read, not recovered
        from the drift, so a reader sees both numbers. Empty when no source
        was cross-checked or the values were not recorded.
    pixel_size_um_stated_by_channel : Mapping[int, Mapping[str, float]]
        What each channel file of the image states about its pixel size, for
        channel files that do not state one: two values further apart than
        their rounding, or a value some state and others do not. Keyed by
        the channel's position (the ``index`` of its entry under
        ``channels``, the position of its file among the image's channel
        files); each maps a source of that file to the µm/px it states, empty
        for a file that states none. The per-source fields keep one value a
        source states, so two channels stating different values in their
        ImageJ metadata would keep only the first; this keeps both. Empty
        when the channel files state one pixel size, for an image of one
        file, and where it was not recorded.
    """

    sample_id: str
    payload_path: Path
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    annotator: str | None
    slide_id: str | None
    image_sha256: str
    mask_sha256: str
    source_fingerprint: str
    plugin_version: str | None
    mask_schema: str
    companion_masks: Mapping[str, MaskEntry] = field(default_factory=dict)
    parent_links: tuple[ParentLink, ...] = ()
    cilium_polylines: tuple[CiliumPolyline, ...] = ()
    cilium_objects: tuple[CiliumObject, ...] = ()
    cilium_object_projection_policy: str | None = None
    nucleus_objects: tuple[NucleusObject, ...] = ()
    nucleus_object_projection_policy: str | None = None
    basal_body_annotations: tuple[BasalBodyAnnotation, ...] = ()
    annotation_status: SampleAnnotationStatus | None = None
    channels: SampleChannels = field(default_factory=SampleChannels)
    spec_overrides: SpecOverrides = field(default_factory=SpecOverrides)
    overlay_derived: bool = False
    overlay_source_planes: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    source_lab: str | None = None
    object_cardinality: ObjectCardinality = "one_per_nucleus"
    prediction_source_model_ids: dict[str, str | None] = field(default_factory=dict)
    prediction_source_model_identities: dict[str, ProducingModelIdentity] = field(
        default_factory=dict
    )
    imported_prediction_sources: dict[str, ImportedPredictionSource] = field(
        default_factory=dict
    )
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] = ()
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    nucleus_size_filter: NucleusSizeFilterRecord | None = None
    derived_from_sample_id: str | None = None
    derived_from_sample_fingerprint: str | None = None
    derivation_id: str | None = None
    derived_metadata: Mapping[str, DerivedMetadataEntry] = field(default_factory=dict)
    sample_id_source: MetadataSource | None = None
    sample_id_source_recipe_id: str | None = None
    slide_id_source: MetadataSource | None = None
    slide_id_source_recipe_id: str | None = None
    annotator_source: MetadataSource | None = None
    annotator_source_recipe_id: str | None = None
    experiment_id: str | None = None
    experiment_id_source: MetadataSource | None = None
    experiment_id_source_recipe_id: str | None = None
    microscope: str | None = None
    microscope_source: MetadataSource | None = None
    microscope_source_recipe_id: str | None = None
    protocol: str | None = None
    protocol_source: MetadataSource | None = None
    protocol_source_recipe_id: str | None = None
    cell_line: str | None = None
    cell_line_source: MetadataSource | None = None
    cell_line_source_recipe_id: str | None = None
    condition: str | None = None
    condition_source: MetadataSource | None = None
    condition_source_recipe_id: str | None = None
    replicate: str | None = None
    replicate_source: MetadataSource | None = None
    replicate_source_recipe_id: str | None = None
    position: str | None = None
    position_source: MetadataSource | None = None
    position_source_recipe_id: str | None = None
    objective: str | None = None
    objective_source: MetadataSource | None = None
    objective_source_recipe_id: str | None = None
    acquisition_date: str | None = None
    acquisition_date_source: MetadataSource | None = None
    acquisition_date_source_recipe_id: str | None = None
    glucose_mM: float | None = None
    glucose_mM_source: MetadataSource | None = None
    glucose_mM_source_recipe_id: str | None = None
    insulin_nM: float | None = None
    insulin_nM_source: MetadataSource | None = None
    insulin_nM_source_recipe_id: str | None = None
    package_schema_version: int = CURRENT_PACKAGE_SCHEMA_VERSION
    root_dir: Path | None = None
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = ()
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(
        default_factory=dict
    )
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        # Each concern normalizes its own fields in place. The order matters
        # only where a later check reads a field an earlier one normalized:
        # record references need the normalized record tuples, and the
        # prediction checks need the normalized companion masks.
        self._validate_identity_and_calibration()
        self._validate_overlay_provenance()
        self._validate_companion_masks()
        self._validate_cilium_records()
        self._validate_nucleus_objects()
        self._validate_review_records()
        self._validate_polyline_references()
        self._validate_status_channels_and_overrides()
        self._validate_prediction_provenance()
        self._validate_nucleus_instance_provenance()
        self._validate_cardinality_and_derivation()
        self._validate_no_nuclei_statement()
        self._validate_marker_entries()
        self._validate_metadata_fields()

    def _validate_identity_and_calibration(self) -> None:
        """Sample identity, pixel size, content hashes, mask schema, schema version."""

        object.__setattr__(
            self,
            "payload_path",
            validated_sample_payload_path(self.payload_path),
        )
        object.__setattr__(self, "root_dir", None if self.root_dir is None else Path(self.root_dir))
        require_non_empty_text(self.sample_id, "sample_id")
        if self.annotator is None:
            self._validate_annotator_absence()
        else:
            object.__setattr__(
                self,
                "annotator",
                provenance_text(self.annotator, "annotator"),
            )
        if self.source_lab is not None:
            object.__setattr__(self, "source_lab", provenance_text(self.source_lab, "source_lab"))
        require_positive_float(self.pixel_size_um, "pixel_size_um")
        if self.pixel_size_um_source not in ALLOWED_PIXEL_SIZE_SOURCES:
            raise ValueError(
                "pixel_size_um_source must be one of "
                f"{sorted(ALLOWED_PIXEL_SIZE_SOURCES)}, "
                f"got {self.pixel_size_um_source!r}"
            )
        validate_pixel_size_cross_check_fields(
            self.pixel_size_um_source,
            self.pixel_size_um_cross_checked_sources,
            self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px,
        )
        object.__setattr__(
            self,
            "pixel_size_um_cross_checked_sources",
            tuple(str(source) for source in self.pixel_size_um_cross_checked_sources),
        )
        object.__setattr__(
            self,
            "pixel_size_um_cross_checked_stated_um_per_px",
            validated_pixel_size_cross_check_stated_values(
                self.pixel_size_um_cross_checked_sources,
                self.pixel_size_um_cross_checked_stated_um_per_px,
            ),
        )
        object.__setattr__(
            self,
            "pixel_size_um_stated_by_channel",
            validated_pixel_size_stated_by_channel(self.pixel_size_um_stated_by_channel),
        )
        require_sha256(self.image_sha256, "image_sha256")
        require_sha256(self.mask_sha256, "mask_sha256")
        require_sha256(self.source_fingerprint, "source_fingerprint")
        object.__setattr__(
            self,
            "plugin_version",
            (
                None
                if self.plugin_version is None
                else provenance_text(self.plugin_version, "plugin_version")
            ),
        )
        require_non_empty_text(self.mask_schema, "mask_schema")
        from ciliascope.contracts.mask_schemas import get_mask_schema

        try:
            get_mask_schema(self.mask_schema)
        except KeyError as err:
            raise ValueError(
                f"mask_schema must be a registered schema id, got {self.mask_schema!r}"
            ) from err
        if isinstance(self.package_schema_version, bool) or not isinstance(
            self.package_schema_version, int
        ):
            raise PackageSchemaVersionError(
                "package_schema_version must be an int, got "
                f"{type(self.package_schema_version).__name__}"
            )
        if (self.cilium_length_bounds is None) != (
            self.cilium_length_bounds_objects_edited_by_hand is None
        ):
            raise ValueError(
                "cilium_length_bounds and cilium_length_bounds_objects_edited_by_hand "
                "are present together or not at all: the mark says whether the "
                "cilia the record's prediction placed were edited by hand since"
            )
        if self.cilium_length_bounds_objects_edited_by_hand is not None and not isinstance(
            self.cilium_length_bounds_objects_edited_by_hand, bool
        ):
            raise TypeError("cilium_length_bounds_objects_edited_by_hand must be a bool")
        if self.package_schema_version not in KNOWN_PACKAGE_SCHEMA_VERSIONS:
            raise PackageSchemaVersionError(
                "package_schema_version "
                f"{self.package_schema_version} is not supported by this "
                "engine; known versions: "
                f"{sorted(KNOWN_PACKAGE_SCHEMA_VERSIONS)}"
            )

    def _validate_overlay_provenance(self) -> None:
        """Overlay-derived plane provenance is complete or absent."""

        # Overlay provenance is complete or absent: an ``overlay_derived``
        # package records both the live source planes and the total plane
        # count, so the dropped-plane count is unambiguous, and a raw package
        # carries neither. A half-populated record would imply traceability
        # the manifest cannot honour.
        if not isinstance(self.overlay_derived, bool):
            raise TypeError("overlay_derived must be a bool")
        _planes = self.overlay_source_planes
        _count = self.overlay_source_plane_count
        if self.overlay_derived:
            if _planes is None or _count is None:
                raise ValueError(
                    "overlay_derived packages must record both "
                    "overlay_source_planes and overlay_source_plane_count"
                )
            if not _planes:
                raise ValueError(
                    "overlay_derived packages must record at least one live "
                    "source plane in overlay_source_planes"
                )
            if not isinstance(_planes, tuple):
                raise TypeError("overlay_source_planes must be a tuple")
            if any(
                isinstance(plane, bool) or not isinstance(plane, int)
                for plane in _planes
            ):
                raise TypeError("overlay_source_planes entries must be integers")
            if len(set(_planes)) != len(_planes):
                raise ValueError("overlay_source_planes entries must be unique")
            if isinstance(_count, bool) or not isinstance(_count, int):
                raise TypeError("overlay_source_plane_count must be an integer")
            if _count <= 0:
                raise ValueError("overlay_source_plane_count must be positive")
            if len(_planes) > _count or any(p < 0 or p >= _count for p in _planes):
                raise ValueError(
                    "overlay_source_planes must be indices within "
                    f"overlay_source_plane_count={_count}, got {_planes!r}"
                )
        elif _planes is not None or _count is not None:
            raise ValueError(
                "overlay_source_planes/overlay_source_plane_count are only "
                "valid when overlay_derived is True"
            )

    def _validate_companion_masks(self) -> None:
        """Companion masks are MaskEntry values keyed by their own role."""

        companions: dict[str, MaskEntry] = {}
        for role, entry in dict(self.companion_masks).items():
            if not isinstance(entry, MaskEntry):
                raise TypeError(
                    f"companion_masks[{role!r}] must be a MaskEntry, got {type(entry).__name__}"
                )
            if entry.role != role:
                raise ValueError(
                    f"companion_masks key {role!r} does not match entry.role {entry.role!r}"
                )
            companions[role] = entry
        object.__setattr__(self, "companion_masks", companions)

    def _validate_cilium_records(self) -> None:
        """Parent links, polylines, and cilium objects: typed and unique per cilium."""

        links = tuple(self.parent_links)
        for link in links:
            if not isinstance(link, ParentLink):
                raise TypeError(
                    f"parent_links entries must be ParentLink, got {type(link).__name__}"
                )
        seen_cilia: set[int] = set()
        for link in links:
            if link.cilium_id in seen_cilia:
                raise ValueError(f"parent_links contains duplicate cilium_id {link.cilium_id}")
            seen_cilia.add(link.cilium_id)
        object.__setattr__(self, "parent_links", links)

        polylines = tuple(self.cilium_polylines)
        if polylines and self.mask_schema != "cilium-instance":
            raise ValueError(
                f"cilium_polylines require mask_schema 'cilium-instance', got {self.mask_schema!r}"
            )
        seen_polyline_ids: set[int] = set()
        for polyline in polylines:
            if not isinstance(polyline, CiliumPolyline):
                raise TypeError(
                    "cilium_polylines entries must be CiliumPolyline, got "
                    f"{type(polyline).__name__}"
                )
            if polyline.cilium_id in seen_polyline_ids:
                raise ValueError(
                    f"cilium_polylines contains duplicate cilium_id={polyline.cilium_id}"
                )
            seen_polyline_ids.add(polyline.cilium_id)
        object.__setattr__(self, "cilium_polylines", polylines)

        cilium_objects = tuple(self.cilium_objects)
        if cilium_objects and self.mask_schema != "cilium-instance":
            raise ValueError(
                f"cilium_objects require mask_schema 'cilium-instance', got {self.mask_schema!r}"
            )
        seen_cilium_object_ids: set[int] = set()
        for cilium_object in cilium_objects:
            if not isinstance(cilium_object, CiliumObject):
                raise TypeError(
                    "cilium_objects entries must be CiliumObject, got "
                    f"{type(cilium_object).__name__}"
                )
            if cilium_object.cilium_id in seen_cilium_object_ids:
                raise ValueError(
                    "cilium_objects contains duplicate cilium_id "
                    f"{cilium_object.cilium_id}"
                )
            seen_cilium_object_ids.add(cilium_object.cilium_id)
        object.__setattr__(self, "cilium_objects", cilium_objects)

        cilium_projection_policy = self.cilium_object_projection_policy
        if cilium_projection_policy is not None:
            cilium_projection_policy = require_text(
                cilium_projection_policy,
                "cilium_object_projection_policy",
            )
            if cilium_projection_policy != CILIUM_OBJECT_PROJECTION_POLICY:
                raise ValueError(
                    "cilium_object_projection_policy must be "
                    f"{CILIUM_OBJECT_PROJECTION_POLICY!r}, got {cilium_projection_policy!r}"
                )
        if cilium_objects and cilium_projection_policy is None:
            raise ValueError(
                "cilium_object_projection_policy is required when cilium_objects are present"
            )
        object.__setattr__(
            self,
            "cilium_object_projection_policy",
            cilium_projection_policy,
        )

    def _validate_nucleus_objects(self) -> None:
        """Nucleus objects are typed, unique, and carry their projection policy."""

        nucleus_objects = tuple(self.nucleus_objects)
        seen_nucleus_object_ids: set[int] = set()
        for nucleus_object in nucleus_objects:
            if not isinstance(nucleus_object, NucleusObject):
                raise TypeError(
                    "nucleus_objects entries must be NucleusObject, got "
                    f"{type(nucleus_object).__name__}"
                )
            if nucleus_object.nucleus_id in seen_nucleus_object_ids:
                raise ValueError(
                    "nucleus_objects contains duplicate nucleus_id "
                    f"{nucleus_object.nucleus_id}"
                )
            seen_nucleus_object_ids.add(nucleus_object.nucleus_id)
        object.__setattr__(self, "nucleus_objects", nucleus_objects)

        projection_policy = self.nucleus_object_projection_policy
        if projection_policy is not None:
            projection_policy = require_text(
                projection_policy,
                "nucleus_object_projection_policy",
            )
            if projection_policy != NUCLEUS_OBJECT_PROJECTION_POLICY:
                raise ValueError(
                    "nucleus_object_projection_policy must be "
                    f"{NUCLEUS_OBJECT_PROJECTION_POLICY!r}, got {projection_policy!r}"
                )
        if nucleus_objects and projection_policy is None:
            raise ValueError(
                "nucleus_object_projection_policy is required when nucleus_objects are present"
            )
        object.__setattr__(
            self,
            "nucleus_object_projection_policy",
            projection_policy,
        )

    def _validate_review_records(self) -> None:
        """Basal-body annotations are typed and unique."""

        basal_body_annotations = tuple(self.basal_body_annotations)
        for annotation in basal_body_annotations:
            if not isinstance(annotation, BasalBodyAnnotation):
                raise TypeError(
                    "basal_body_annotations entries must be BasalBodyAnnotation, "
                    f"got {type(annotation).__name__}"
                )
        seen_basal_cilia: set[int] = set()
        for annotation in basal_body_annotations:
            if annotation.cilium_id in seen_basal_cilia:
                raise ValueError(
                    f"basal_body_annotations contains duplicate cilium_id {annotation.cilium_id}"
                )
            seen_basal_cilia.add(annotation.cilium_id)
        object.__setattr__(
            self,
            "basal_body_annotations",
            basal_body_annotations,
        )

    def _validate_polyline_references(self) -> None:
        """When polylines exist, links and basal bodies name a traced cilium."""

        if self.cilium_polylines:
            polyline_ids = {polyline.cilium_id for polyline in self.cilium_polylines}
            for link in self.parent_links:
                if link.cilium_id not in polyline_ids:
                    raise ValueError(
                        f"ParentLink.cilium_id={link.cilium_id} does not "
                        "match any CiliumPolyline.cilium_id in this "
                        "SamplePackage; valid ids are "
                        f"{sorted(polyline_ids)}"
                    )
            for annotation in self.basal_body_annotations:
                if annotation.cilium_id not in polyline_ids:
                    raise ValueError(
                        "BasalBodyAnnotation.cilium_id="
                        f"{annotation.cilium_id} does not match any "
                        "CiliumPolyline.cilium_id in this SamplePackage; "
                        f"valid ids are {sorted(polyline_ids)}"
                    )

    def _validate_status_channels_and_overrides(self) -> None:
        """Annotation status, channel bindings, and spec overrides are well formed."""

        if self.annotation_status is not None and not isinstance(
            self.annotation_status, SampleAnnotationStatus
        ):
            raise TypeError(
                "annotation_status must be SampleAnnotationStatus or None, "
                f"got {type(self.annotation_status).__name__}"
            )

        if not isinstance(self.channels, SampleChannels):
            raise TypeError(
                "channels must be a SampleChannels instance, got "
                f"{type(self.channels).__name__}"
            )
        if self.overlay_derived:
            channel_source_planes = tuple(
                assignment.source_plane_index for assignment in self.channels
            )
            if any(plane is not None for plane in channel_source_planes):
                if any(plane is None for plane in channel_source_planes):
                    raise ValueError(
                        "overlay channel source-plane provenance must cover every channel"
                    )
                assert self.overlay_source_plane_count is not None
                if any(
                    plane >= self.overlay_source_plane_count
                    for plane in channel_source_planes
                    if plane is not None
                ):
                    raise ValueError(
                        "channel source_plane_index values must be within "
                        "overlay_source_plane_count"
                    )
                if channel_source_planes != self.overlay_source_planes:
                    raise ValueError(
                        "channel source_plane_index values must match "
                        "overlay_source_planes"
                    )
        if not isinstance(self.spec_overrides, SpecOverrides):
            raise TypeError(
                "spec_overrides must be a SpecOverrides instance, got "
                f"{type(self.spec_overrides).__name__}"
            )
        # A centrosome-channel suggestion reads the stain, so it can only
        # exist where a centrosome marker was imaged. Which markers those
        # are is the marker library's centrosome category, not the
        # starter-suggestion recipe registry. A base point a cilium model
        # predicted from the nucleus and cilium channels needs no such
        # channel, and neither does a person's decision on one (accepting
        # it, or marking the basal body not visible).
        from ciliascope.contracts.basal_body_recipes import (
            centrosome_suggestions_lack_a_centrosome_channel,
        )
        if centrosome_suggestions_lack_a_centrosome_channel(
            self.basal_body_annotations, (a.marker_id for a in self.channels)
        ):
            raise ValueError(
                "centrosome-channel basal-body suggestions require a channel whose "
                "marker is a registered centrosome marker; channels carry "
                f"{tuple(a.marker_id for a in self.channels)!r}"
            )

    def _validate_prediction_provenance(self) -> None:
        """Predicted and imported companion masks trace to the model that made them."""

        companions = self.companion_masks
        from ciliascope.contracts.companion_roles import (
            list_predicted_mask_role_ids,
        )

        predicted_roles = list_predicted_mask_role_ids()
        prediction_ids: dict[str, str] = {}
        for role, model_id in dict(self.prediction_source_model_ids).items():
            role_text = require_text(role, "prediction_source_model_ids key")
            if role_text not in companions:
                raise ValueError(
                    f"prediction_source_model_ids[{role_text!r}] references a "
                    "companion mask that is not present on this package"
                )
            if role_text not in predicted_roles:
                raise ValueError(
                    f"prediction_source_model_ids[{role_text!r}] names a "
                    "non-predicted companion role; source-model-ids are "
                    "only valid for model-authored masks. "
                    f"Predicted roles: {sorted(predicted_roles)}"
                )
            prediction_ids[role_text] = provenance_text(
                model_id, f"prediction_source_model_ids[{role_text!r}]"
            )
        # Reverse direction: every companion mask carrying a predicted
        # role must have a matching source-model-id entry so the
        # prediction on disk is traceable to the model that produced it.
        # The forward check above catches the opposite asymmetry.
        for role in companions:
            if role in predicted_roles and role not in prediction_ids:
                raise ValueError(
                    f"companion_masks[{role!r}] is a predicted mask but "
                    f"prediction_source_model_ids has no entry for {role!r}; "
                    "predicted masks must record the model that "
                    "produced them"
                )
        object.__setattr__(self, "prediction_source_model_ids", prediction_ids)

        prediction_identities: dict[str, ProducingModelIdentity] = {}
        for role, identity in dict(self.prediction_source_model_identities).items():
            role_text = require_text(
                role,
                "prediction_source_model_identities key",
            )
            if role_text not in companions:
                raise ValueError(
                    f"prediction_source_model_identities[{role_text!r}] references "
                    "a companion mask that is not present on this package"
                )
            if role_text not in predicted_roles:
                raise ValueError(
                    f"prediction_source_model_identities[{role_text!r}] names a "
                    "non-predicted companion role; source-model-identities are "
                    "only valid for model-authored masks. "
                    f"Predicted roles: {sorted(predicted_roles)}"
                )
            if isinstance(identity, ProducingModelIdentity):
                normalized_identity = identity
            elif isinstance(identity, Mapping):
                normalized_identity = ProducingModelIdentity.from_dict(identity)
            else:
                raise TypeError(
                    "prediction_source_model_identities entries must be "
                    "ProducingModelIdentity instances or mappings, got "
                    f"{type(identity).__name__}"
                )
            expected_target = _target_role_for_predicted_companion_role(role_text)
            if normalized_identity.target_role != expected_target:
                raise ValueError(
                    f"prediction_source_model_identities[{role_text!r}] carries "
                    f"target_role {normalized_identity.target_role!r}; expected "
                    f"{expected_target!r}"
                )
            prediction_identities[role_text] = normalized_identity
        if self.package_schema_version >= 7:
            for role in prediction_ids:
                if role not in prediction_identities:
                    raise ValueError(
                        f"prediction_source_model_identities has no entry for "
                        f"{role!r}; current-schema predicted masks must record "
                        "the exact producing model identity"
                    )
        object.__setattr__(
            self,
            "prediction_source_model_identities",
            prediction_identities,
        )

        imported_sources: dict[str, ImportedPredictionSource] = {}
        for role, source in dict(self.imported_prediction_sources).items():
            role_text = require_text(role, "imported_prediction_sources key")
            if role_text not in companions:
                raise ValueError(
                    f"imported_prediction_sources[{role_text!r}] references "
                    "a companion mask that is not present on this package"
                )
            if role_text not in _IMPORTED_COMPANION_TARGET_ROLES:
                raise ValueError(
                    f"imported_prediction_sources[{role_text!r}] names a "
                    "non-imported companion role; imported prediction sources "
                    "are only valid for imported-from-prediction masks. "
                    f"Imported roles: {sorted(_IMPORTED_COMPANION_TARGET_ROLES)}"
                )
            if isinstance(source, ImportedPredictionSource):
                normalized_source = source
            elif isinstance(source, Mapping):
                normalized_source = ImportedPredictionSource.from_dict(source)
            else:
                raise TypeError(
                    "imported_prediction_sources entries must be "
                    "ImportedPredictionSource instances or mappings, got "
                    f"{type(source).__name__}"
                )
            expected_target = _target_role_for_imported_companion_role(role_text)
            if normalized_source.model_identity.target_role != expected_target:
                raise ValueError(
                    f"imported_prediction_sources[{role_text!r}] carries "
                    f"target_role {normalized_source.model_identity.target_role!r}; "
                    f"expected {expected_target!r}"
                )
            imported_sources[role_text] = normalized_source
        if self.package_schema_version >= 8:
            for role in companions:
                if role in _IMPORTED_COMPANION_TARGET_ROLES and role not in imported_sources:
                    raise ValueError(
                        f"imported_prediction_sources has no entry for "
                        f"{role!r}; current-schema imported prediction masks "
                        "must record the raw prediction source they accepted"
                    )
        object.__setattr__(
            self,
            "imported_prediction_sources",
            imported_sources,
        )

    def _validate_nucleus_instance_provenance(self) -> None:
        """Nucleus instance provenance records are typed and unique per nucleus."""

        nucleus_instance_provenance = tuple(self.nucleus_instance_provenance)
        seen_nucleus_ids: set[int] = set()
        for record in nucleus_instance_provenance:
            if not isinstance(record, NucleusInstanceProvenance):
                raise TypeError(
                    "nucleus_instance_provenance entries must be "
                    "NucleusInstanceProvenance, got "
                    f"{type(record).__name__}"
                )
            if record.nucleus_id in seen_nucleus_ids:
                raise ValueError(
                    f"nucleus_instance_provenance contains duplicate nucleus_id {record.nucleus_id}"
                )
            seen_nucleus_ids.add(record.nucleus_id)
        object.__setattr__(
            self,
            "nucleus_instance_provenance",
            nucleus_instance_provenance,
        )

    def _validate_marker_entries(self) -> None:
        """Each carried marker definition is unique and names a marker a channel binds."""

        if not isinstance(self.marker_entries, tuple) or not all(
            isinstance(entry, MarkerLibraryEntry) for entry in self.marker_entries
        ):
            raise TypeError("marker_entries must be a tuple of MarkerLibraryEntry")
        ids = [entry.marker_id for entry in self.marker_entries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"markers repeats a marker id: {sorted(ids)}")
        bound = {assignment.marker_id for assignment in self.channels}
        unbound = sorted(set(ids) - bound)
        if unbound:
            raise ValueError(
                f"markers defines {unbound}, which no channel of the package binds"
            )

    def _validate_no_nuclei_statement(self) -> None:
        """A field stated to hold no nuclei carries an empty nucleus mask and no nucleus.

        Whether the mask's pixels are empty is checked where the arrays are
        read; here the records must agree with the statement.
        """

        if not isinstance(self.confirmed_no_nuclei, bool):
            raise TypeError(
                "confirmed_no_nuclei must be a bool, got "
                f"{type(self.confirmed_no_nuclei).__name__}"
            )
        if not self.confirmed_no_nuclei:
            return
        if "nucleus" not in self.companion_masks:
            raise ValueError(
                "confirmed_no_nuclei requires the package's (empty) nucleus mask"
            )
        if self.nucleus_objects or self.nucleus_instance_provenance:
            raise ValueError(
                "confirmed_no_nuclei contradicts the nucleus records the package holds"
            )
        for link in self.parent_links:
            if link.parent_nucleus_id is not None:
                raise ValueError(
                    "confirmed_no_nuclei contradicts the parent nucleus "
                    f"{link.parent_nucleus_id} recorded for cilium {link.cilium_id}"
                )

    def _validate_cardinality_and_derivation(self) -> None:
        """Object cardinality is known; derivation provenance is complete or absent."""

        if self.object_cardinality not in OBJECT_CARDINALITIES:
            raise ValueError(
                "object_cardinality must be one of "
                f"{OBJECT_CARDINALITIES}, got {self.object_cardinality!r}"
            )

        derivation_fields = (
            self.derived_from_sample_id,
            self.derived_from_sample_fingerprint,
            self.derivation_id,
        )
        has_derivation = [field is not None for field in derivation_fields]
        if any(has_derivation) and not all(has_derivation):
            raise ValueError(
                "derived packages require derived_from_sample_id, "
                "derived_from_sample_fingerprint, and derivation_id together"
            )
        if self.derived_from_sample_id is not None:
            object.__setattr__(
                self,
                "derived_from_sample_id",
                provenance_text(
                    self.derived_from_sample_id,
                    "derived_from_sample_id",
                ),
            )
            derived_from_sample_fingerprint = require_text(
                self.derived_from_sample_fingerprint,
                "derived_from_sample_fingerprint",
            )
            require_sha256(
                derived_from_sample_fingerprint,
                "derived_from_sample_fingerprint",
            )
            object.__setattr__(
                self,
                "derived_from_sample_fingerprint",
                derived_from_sample_fingerprint,
            )
            object.__setattr__(
                self,
                "derivation_id",
                provenance_text(self.derivation_id, "derivation_id"),
            )

    def _validate_metadata_fields(self) -> None:
        """Optional metadata values are real text and carry a matching source."""

        object.__setattr__(
            self, "microscope", optional_provenance_text(self.microscope, "microscope")
        )
        object.__setattr__(self, "protocol", optional_provenance_text(self.protocol, "protocol"))
        object.__setattr__(self, "cell_line", optional_provenance_text(self.cell_line, "cell_line"))
        object.__setattr__(
            self, "experiment_id", optional_provenance_text(self.experiment_id, "experiment_id")
        )
        for field_name in ALL_METADATA_FIELDS:
            self._validate_metadata_pair(field_name, allowed_sources=READABLE_METADATA_SOURCES)

    def metadata_value(self, field: str) -> MetadataValue | None:
        """The value, source, and recipe id for one metadata field, or ``None``.

        A metadata field is stored as three parallel attributes; this reads
        them as the one triple the experiment-manifest layer also uses, so
        code that carries per-field provenance around does not re-derive the
        attribute names. ``None`` means the field carries no value, in which
        case it also carries no source. A field name outside the metadata set
        raises ``KeyError``.
        """

        if field not in ALL_METADATA_FIELDS:
            raise KeyError(field)
        value = getattr(self, field)
        if value is None:
            return None
        return MetadataValue(
            value=str(value),
            source=getattr(self, f"{field}_source"),
            source_recipe_id=getattr(self, f"{field}_source_recipe_id"),
        )

    def _validate_annotator_absence(self) -> None:
        """Refuse an absent annotator unless no human touched the package.

        An absent annotator is a claim, not a gap: it says every mask here was
        produced by a named model and nothing was reviewed. Each condition
        below is one way that claim could be false while the field was left
        empty, turning "no human was involved" into "which human was involved
        went unrecorded". A package failing any of them has to name its
        annotator.
        """

        if not self.prediction_source_model_identities:
            raise ValueError(
                "annotator may be None only when the masks name the model that "
                "produced them, but prediction_source_model_identities is empty"
            )
        if self.annotator_source is not None:
            raise ValueError(
                "annotator is None, so annotator_source must be None too, got "
                f"{self.annotator_source!r}"
            )
        if self.annotator_source_recipe_id is not None:
            raise ValueError(
                "annotator is None, so annotator_source_recipe_id must be None "
                f"too, got {self.annotator_source_recipe_id!r}"
            )
        human_placed = [
            annotation.cilium_id
            for annotation in self.basal_body_annotations
            if annotation.status == "annotated"
        ]
        if human_placed:
            raise ValueError(
                "annotator may be None only for a package no human touched, but "
                f"{len(human_placed)} basal-body annotation(s) carry status "
                "'annotated', which is a human-placed point"
            )

    def _validate_metadata_pair(
        self,
        field_name: str,
        *,
        allowed_sources: frozenset[str],
    ) -> None:
        raw_value = getattr(self, field_name)
        if raw_value is not None:
            if field_name in NUMERIC_COHORT_FIELDS:
                require_real_number(raw_value, field_name)
                require_finite(float(raw_value), field_name)
                if float(raw_value) < 0.0:
                    raise ValueError(f"{field_name} must be >= 0, got {raw_value!r}")
                object.__setattr__(self, field_name, float(raw_value))
            else:
                normalized = optional_provenance_text(raw_value, field_name)
                # optional_provenance_text returns None for whitespace-only strings;
                # propagating that None lets the source-without-value rule
                # below flag the half-filled record.
                object.__setattr__(self, field_name, normalized)
                if field_name == "acquisition_date" and normalized is not None:
                    require_iso_date(normalized, field_name)
        value = getattr(self, field_name)
        source = getattr(self, f"{field_name}_source")
        recipe_key = f"{field_name}_source_recipe_id"
        recipe_id = optional_provenance_text(getattr(self, recipe_key), recipe_key)
        object.__setattr__(self, recipe_key, recipe_id)
        if value is None and source is None:
            if recipe_id is not None:
                raise ValueError(
                    f"{recipe_key}={recipe_id!r} but {field_name} is None; "
                    "a regex recipe id cannot be interpreted without a value "
                    "and source"
                )
            return
        if value is not None and source is None:
            raise ValueError(
                f"{field_name} is populated but {field_name}_source is None; "
                "every populated metadata field must carry an "
                f"explicit source (one of {list(METADATA_SOURCE_VALUES)})"
            )
        if value is None and source is not None:
            raise ValueError(
                f"{field_name}_source={source!r} but {field_name} is None; "
                "a half-filled metadata record cannot be interpreted "
                "downstream"
            )
        if source not in allowed_sources:
            raise ValueError(
                f"{field_name}_source must be one of {sorted(allowed_sources)}, got {source!r}"
            )
        if source in METADATA_SOURCES_REQUIRING_RECIPE_ID:
            if recipe_id is None:
                raise ValueError(
                    f"{field_name}_source_recipe_id is required when {field_name}_source={source!r}"
                )
            return
        if source in METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID:
            return
        if recipe_id is not None:
            raise ValueError(
                f"{field_name}_source_recipe_id is only valid for regex-derived "
                f"sources {sorted(METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID)}, got "
                f"{field_name}_source={source!r}"
            )

    @property
    def manifest_path(self) -> Path | None:
        if self.root_dir is None:
            return None
        return self.root_dir / "sample.yaml"

    @property
    def payload_fingerprint(self) -> str:
        payload: dict[str, object] = {
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
        }
        if self.companion_masks:
            payload["companion_masks"] = {
                role: entry.sha256 for role, entry in sorted(self.companion_masks.items())
            }
        if self.cilium_polylines:
            payload["cilium_polylines"] = [
                polyline.to_payload_fingerprint_dict()
                for polyline in sorted(
                    self.cilium_polylines,
                    key=lambda item: item.cilium_id,
                )
            ]
        if self.cilium_objects:
            payload["cilium_objects"] = [
                cilium_object.to_payload_fingerprint_dict()
                for cilium_object in sorted(
                    self.cilium_objects,
                    key=lambda item: item.cilium_id,
                )
            ]
        if self.cilium_object_projection_policy is not None:
            payload["cilium_object_projection_policy"] = self.cilium_object_projection_policy
        if self.nucleus_objects:
            payload["nucleus_objects"] = [
                nucleus_object.to_payload_fingerprint_dict()
                for nucleus_object in sorted(
                    self.nucleus_objects,
                    key=lambda item: item.nucleus_id,
                )
            ]
        if self.nucleus_object_projection_policy is not None:
            payload["nucleus_object_projection_policy"] = self.nucleus_object_projection_policy
        return fingerprint_payload(payload)

    def fingerprint(self) -> str:
        """Return a stable package fingerprint without write-only validation.

        What each channel file states is keyed by channel position, an
        integer; the fingerprint hashes it keyed by that position's text, and
        leaves it out of the payload when the package records none.
        """

        payload = self._to_dict(polyline_storage="inline", validate_for_write=False)
        if self.pixel_size_um_stated_by_channel:
            payload["pixel_size_um_stated_by_channel"] = (
                pixel_size_stated_by_channel_fingerprint_form(
                    self.pixel_size_um_stated_by_channel
                )
            )
        return fingerprint_payload(payload)

    def pixel_size_cross_check_record(self) -> dict[str, object]:
        """The cross-check fields of the pixel size, as sample.yaml writes them.

        Empty when no other source was checked against the pixel size in
        use: no key is written with an empty value.
        """

        record: dict[str, object] = {}
        if self.pixel_size_um_cross_checked_sources:
            record["pixel_size_um_cross_checked_sources"] = list(
                self.pixel_size_um_cross_checked_sources
            )
        if self.pixel_size_um_cross_checked_stated_um_per_px:
            record["pixel_size_um_cross_checked_stated_um_per_px"] = dict(
                self.pixel_size_um_cross_checked_stated_um_per_px
            )
        if self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px is not None:
            record["pixel_size_um_cross_check_drift_warning_absolute_um_per_px"] = float(
                self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            )
        if self.pixel_size_um_stated_by_channel:
            record["pixel_size_um_stated_by_channel"] = {
                int(channel): dict(stated)
                for channel, stated in self.pixel_size_um_stated_by_channel.items()
            }
        return record

    def pixel_size_record(self) -> dict[str, object]:
        """The whole pixel-size record: value, source and the cross-check fields.

        Under the key names sample.yaml uses. A run record of the image
        copies this, so it says what the package says.
        """

        return {
            "pixel_size_um": float(self.pixel_size_um),
            "pixel_size_um_source": self.pixel_size_um_source,
            **self.pixel_size_cross_check_record(),
        }

    def to_dict(self) -> dict[str, object]:
        return self._to_dict(polyline_storage="inline")

    def to_manifest_dict(self) -> dict[str, object]:
        return self._to_dict(polyline_storage="manifest")

    def _to_dict(
        self,
        *,
        polyline_storage: Literal["inline", "manifest"],
        validate_for_write: bool = True,
    ) -> dict[str, object]:
        if validate_for_write:
            self._require_current_schema_prediction_identities_for_write()
        # Per-field metadata origin (the ``*_source`` ladder) is not written as
        # flat keys. The only origin a manifest records is the
        # ``metadata_sources`` block built by _serialized_metadata_sources.
        #
        # ``package_schema_version`` is always written as the engine's current
        # version, whatever the in-memory value, so rewriting a package read
        # at an older known version writes it at the current one.
        payload: dict[str, object] = {
            "package_schema_version": CURRENT_PACKAGE_SCHEMA_VERSION,
            "sample_id": self.sample_id,
            "payload_path": stringify_path(self.payload_path),
            "pixel_size_um": float(self.pixel_size_um),
            "pixel_size_um_source": self.pixel_size_um_source,
            "annotator": self.annotator,
            "slide_id": self.slide_id,
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
            "source_fingerprint": self.source_fingerprint,
            "plugin_version": self.plugin_version,
            "mask_schema": self.mask_schema,
            "payload_fingerprint": self.payload_fingerprint,
            # Always written, never omitted on the default. A reader must
            # be able to tell a package that declares solitary cilia from
            # one that is silent, and omitting the common value would
            # collapse that distinction.
            "object_cardinality": self.object_cardinality,
        }
        payload.update(self.pixel_size_cross_check_record())
        if self.companion_masks:
            payload["companion_masks"] = {
                role: entry.to_dict() for role, entry in sorted(self.companion_masks.items())
            }
        if self.parent_links:
            payload["parent_links"] = [link.to_dict() for link in self.parent_links]
        if self.basal_body_annotations:
            payload["basal_body_annotations"] = [
                annotation.to_dict() for annotation in self.basal_body_annotations
            ]
        if self.cilium_polylines:
            payload["cilium_polylines"] = [
                (
                    polyline.to_manifest_dict()
                    if polyline_storage == "manifest"
                    else polyline.to_dict()
                )
                for polyline in self.cilium_polylines
            ]
        if self.cilium_objects:
            payload["cilium_objects"] = [
                cilium_object.to_dict() for cilium_object in self.cilium_objects
            ]
        if self.cilium_object_projection_policy is not None:
            payload["cilium_object_projection_policy"] = self.cilium_object_projection_policy
        if self.nucleus_objects:
            payload["nucleus_objects"] = [
                nucleus_object.to_dict() for nucleus_object in self.nucleus_objects
            ]
        if self.nucleus_object_projection_policy is not None:
            payload["nucleus_object_projection_policy"] = self.nucleus_object_projection_policy
        if self.annotation_status is not None:
            payload["annotation_status"] = self.annotation_status.to_dict()
        if self.channels.assignments:
            # ``marker_id_source`` is session state behind the load-tab
            # channel attribution badge, not part of the on-disk schema.
            # ``source_plane_index`` is written when a packaged channel came
            # from one plane of a multichannel image. ``deferred_contested``
            # is written when set, so a reopened package restores the soft
            # deferred state of a contested measurement channel the user left
            # undefined rather than hard-blocking it as unidentified; the key
            # is omitted when ``False``.
            payload["channels"] = [
                {
                    "index": a.index,
                    "marker_id": a.marker_id,
                    "display_name": a.display_name,
                    **({"deferred_contested": True} if a.deferred_contested else {}),
                    **(
                        {"source_plane_index": a.source_plane_index}
                        if a.source_plane_index is not None
                        else {}
                    ),
                }
                for a in self.channels
            ]
        if self.overlay_derived:
            payload["overlay_derived"] = True
            if self.overlay_source_planes is not None:
                payload["overlay_source_planes"] = list(self.overlay_source_planes)
            if self.overlay_source_plane_count is not None:
                payload["overlay_source_plane_count"] = self.overlay_source_plane_count
        if self.confirmed_no_cilia:
            payload["confirmed_no_cilia"] = True
        if self.confirmed_no_nuclei:
            payload["confirmed_no_nuclei"] = True
        if self.marker_entries:
            payload["markers"] = [entry.to_dict() for entry in self.marker_entries]
        if self.source_lab is not None:
            payload["source_lab"] = self.source_lab
        if self.spec_overrides.overrides_anything():
            payload["spec_overrides"] = self.spec_overrides.to_dict()
        if self.prediction_source_model_ids:
            payload["prediction_source_model_ids"] = dict(self.prediction_source_model_ids)
        if self.prediction_source_model_identities:
            payload["prediction_source_model_identities"] = {
                role: identity.to_dict()
                for role, identity in sorted(self.prediction_source_model_identities.items())
            }
        if self.imported_prediction_sources:
            payload["imported_prediction_sources"] = {
                role: source.to_dict()
                for role, source in sorted(self.imported_prediction_sources.items())
            }
        if self.nucleus_instance_provenance:
            payload["nucleus_instance_provenance"] = [
                record.to_dict() for record in self.nucleus_instance_provenance
            ]
        if self.cilium_length_bounds is not None:
            payload["cilium_length_bounds"] = self.cilium_length_bounds.to_dict()
            payload["cilium_length_bounds_objects_edited_by_hand"] = bool(
                self.cilium_length_bounds_objects_edited_by_hand
            )
        if self.nucleus_size_filter is not None:
            payload["nucleus_size_filter"] = self.nucleus_size_filter.to_dict()
        if self.derived_from_sample_id is not None:
            payload["derived_from_sample_id"] = self.derived_from_sample_id
            payload["derived_from_sample_fingerprint"] = self.derived_from_sample_fingerprint
            payload["derivation_id"] = self.derivation_id
        if self.microscope is not None:
            payload["microscope"] = self.microscope
        if self.protocol is not None:
            payload["protocol"] = self.protocol
        if self.cell_line is not None:
            payload["cell_line"] = self.cell_line
        if self.experiment_id is not None:
            payload["experiment_id"] = self.experiment_id
        for field_name in COHORT_METADATA_FIELDS:
            value = getattr(self, field_name)
            if value is None:
                continue
            payload[field_name] = value
        metadata_sources = self._serialized_metadata_sources()
        if metadata_sources:
            payload["metadata_sources"] = metadata_sources
        if self.derived_metadata:
            payload["derived_metadata"] = {
                name: entry.to_dict() for name, entry in sorted(self.derived_metadata.items())
            }
        return payload

    def _require_current_schema_prediction_identities_for_write(self) -> None:
        """Refuse to write a predicted mask without its producing model identity,
        or an imported prediction mask without its raw prediction source."""

        for role in self.prediction_source_model_ids:
            if role not in self.prediction_source_model_identities:
                raise ValueError(
                    f"prediction_source_model_identities has no entry for "
                    f"{role!r}; writing schema {CURRENT_PACKAGE_SCHEMA_VERSION} "
                    "predicted masks requires the exact producing model identity"
                )
        for role in self.companion_masks:
            if role not in _IMPORTED_COMPANION_TARGET_ROLES:
                continue
            if role not in self.imported_prediction_sources:
                raise ValueError(
                    f"imported_prediction_sources has no entry for "
                    f"{role!r}; writing schema {CURRENT_PACKAGE_SCHEMA_VERSION} "
                    "imported prediction masks requires the raw prediction source"
                )

    def _serialized_metadata_sources(self) -> dict[str, dict[str, str]]:
        """Return the ``metadata_sources`` block a manifest records.

        Two classes of provenance are serialized. Recipe-derived sources
        (``folder_name``, ``folder_name_recipe_derived``, ``filename_regex``)
        on recipe-attributable fields, so a reader can find and re-verify
        values a recipe produced should that recipe later prove to misread a
        folder name. And the source of the instrument fields (microscope,
        objective) whatever it is, so a model name the acquisition software
        recorded is distinguishable on disk from one typed by hand. A
        ``legacy_unattested`` source is never written: it is what a manifest
        without an entry reads back as, so omitting the entry keeps it.
        Identity and annotator fields are out of scope because a recipe
        cannot produce them. ``recipe_id`` appears only when the field names
        a recipe; ``folder_name`` permits its absence, the two synthesized
        sources always carry it.
        """

        sources: dict[str, dict[str, str]] = {}
        # Sorted so the serialized block order is stable across processes
        # (a frozenset of strings iterates in hash-seed-dependent order).
        for field_name in sorted(RECIPE_ATTRIBUTABLE_METADATA_FIELDS):
            metadata = self.metadata_value(field_name)
            if metadata is None or metadata.source is None:
                continue
            if metadata.source == "legacy_unattested":
                continue
            if (
                metadata.source not in METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID
                and field_name not in SOURCE_ALWAYS_RECORDED_METADATA_FIELDS
            ):
                continue
            entry: dict[str, str] = {"source": metadata.source}
            if metadata.source_recipe_id is not None:
                entry["recipe_id"] = metadata.source_recipe_id
            sources[field_name] = entry
        return sources

    def write_yaml(self, path: str | Path) -> None:
        """Write the manifest to ``path``, which is ``sample.yaml`` of the package's folder.

        This method writes whatever it is given. A package that already
        lies on disk is rewritten through
        ``ciliascope.io.package.manifest_rewrite.rewrite_package_manifest``,
        or by one of the two writers named there, each of which first
        refuses a package written by CiliaML (the tool's earlier name).
        """
        write_yaml(path, self.to_manifest_dict())

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, object],
        *,
        root_dir: str | Path | None = None,
    ) -> SamplePackage:
        """Read a package from its manifest mapping.

        Everything this step does is read and check manifest values, so a
        ``ValueError`` or ``TypeError`` it raises is a value the contract
        refuses and is raised as :class:`ManifestValueRefused`, the original
        as its cause. A manifest without a field raises ``KeyError``; the
        schema-version, integrity and semantic refusals keep their own types.
        """
        try:
            return cls._from_manifest_values(payload, root_dir=root_dir)
        except (
            ManifestValueRefused,
            PackageSchemaVersionError,
            SamplePackageIntegrityError,
            SamplePackageSemanticError,
        ):
            raise
        except (ValueError, TypeError) as err:
            raise ManifestValueRefused(str(err)) from err

    @classmethod
    def _from_manifest_values(
        cls,
        payload: dict[str, object],
        *,
        root_dir: str | Path | None,
    ) -> SamplePackage:
        validate_metadata_sources_block(payload)
        raw_companions = payload.get("companion_masks") or {}
        companion_masks: dict[str, MaskEntry] = {}
        if not isinstance(raw_companions, dict):
            raise TypeError(
                f"companion_masks must be a mapping, got {type(raw_companions).__name__}"
            )
        for role, entry_payload in raw_companions.items():
            if not isinstance(entry_payload, dict):
                raise TypeError(
                    f"companion_masks[{role!r}] must be a mapping, got "
                    f"{type(entry_payload).__name__}"
                )
            companion_masks[str(role)] = MaskEntry.from_dict(entry_payload)

        raw_links = payload.get("parent_links") or []
        if not isinstance(raw_links, list):
            raise TypeError(f"parent_links must be a list, got {type(raw_links).__name__}")
        parent_links = tuple(ParentLink.from_dict(item) for item in raw_links)

        raw_basal_body_annotations = payload.get("basal_body_annotations", [])
        if not isinstance(raw_basal_body_annotations, list):
            raise TypeError(
                "basal_body_annotations must be a list, got "
                f"{type(raw_basal_body_annotations).__name__}"
            )
        basal_body_annotations = tuple(
            BasalBodyAnnotation.from_dict(item) for item in raw_basal_body_annotations
        )

        raw_cilium_polylines = payload.get("cilium_polylines", [])
        if not isinstance(raw_cilium_polylines, list):
            raise TypeError(
                f"cilium_polylines must be a list, got {type(raw_cilium_polylines).__name__}"
            )
        cilium_polylines = tuple(CiliumPolyline.from_dict(item) for item in raw_cilium_polylines)

        raw_cilium_objects = payload.get("cilium_objects", [])
        if not isinstance(raw_cilium_objects, list):
            raise TypeError(
                f"cilium_objects must be a list, got {type(raw_cilium_objects).__name__}"
            )
        cilium_objects = tuple(CiliumObject.from_dict(item) for item in raw_cilium_objects)

        raw_nucleus_objects = payload.get("nucleus_objects", [])
        if not isinstance(raw_nucleus_objects, list):
            raise TypeError(
                f"nucleus_objects must be a list, got {type(raw_nucleus_objects).__name__}"
            )
        nucleus_objects = tuple(NucleusObject.from_dict(item) for item in raw_nucleus_objects)

        annotation_status = None
        if "annotation_status" in payload:
            raw_annotation_status = payload["annotation_status"]
            if not isinstance(raw_annotation_status, dict):
                raise TypeError(
                    "annotation_status must be a mapping, got "
                    f"{type(raw_annotation_status).__name__}"
                )
            annotation_status = SampleAnnotationStatus.from_dict(raw_annotation_status)

        channels = channels_from_manifest(payload.get("channels"))

        spec_overrides = SpecOverrides.from_dict(payload.get("spec_overrides"))

        # Read as stored: ``bool("false")`` is True and ``int(1.7)`` is 1, so
        # coercing here would mark a raw package overlay-derived or name a
        # plane the record does not state. The package's own checks refuse a
        # flag that is not a boolean, planes that are not a sequence of
        # integers and a count that is not an integer; a value of another type
        # reaches them as written instead of being read as absent.
        overlay_derived = payload.get("overlay_derived", False)
        raw_overlay_planes = payload.get("overlay_source_planes")
        overlay_source_planes = (
            tuple(raw_overlay_planes)
            if isinstance(raw_overlay_planes, (list, tuple))
            else raw_overlay_planes
        )
        overlay_source_plane_count = payload.get("overlay_source_plane_count")

        raw_schema_version = payload.get("package_schema_version")
        if raw_schema_version is None:
            raise PackageSchemaVersionError(
                "package_schema_version is required; loader refuses to read "
                "a package whose manifest omits the version field"
            )
        # Reject bool before int because ``isinstance(True, int)`` is
        # True; a boolean on disk is corrupt data, not a version.
        if isinstance(raw_schema_version, bool) or not isinstance(raw_schema_version, int):
            raise PackageSchemaVersionError(
                f"package_schema_version must be an int, got {type(raw_schema_version).__name__}"
            )
        package_schema_version = int(raw_schema_version)

        # From schema 9 the declaration is on every manifest, so a schema-9
        # file without it is truncated rather than old, and the reader says so
        # instead of inferring the common value. Below schema 9 the field did
        # not exist and those packages resolved their links under the solitary
        # primary-cilium rule, which is what the default states.
        raw_object_cardinality = payload.get("object_cardinality")
        if raw_object_cardinality is None:
            if package_schema_version >= 9:
                raise ValueError(
                    "object_cardinality is required from package schema 9; "
                    "this manifest declares schema "
                    f"{package_schema_version} but omits the field"
                )
            object_cardinality = "one_per_nucleus"
        else:
            object_cardinality = str(raw_object_cardinality)

        raw_prediction_ids = payload.get("prediction_source_model_ids") or {}
        if not isinstance(raw_prediction_ids, dict):
            raise TypeError(
                "prediction_source_model_ids must be a mapping, got "
                f"{type(raw_prediction_ids).__name__}"
            )
        prediction_source_model_ids = {
            str(role): str(model_id) for role, model_id in raw_prediction_ids.items()
        }
        raw_prediction_identities = payload.get("prediction_source_model_identities") or {}
        if not isinstance(raw_prediction_identities, Mapping):
            raise TypeError(
                "prediction_source_model_identities must be a mapping, got "
                f"{type(raw_prediction_identities).__name__}"
            )
        prediction_source_model_identities = {
            str(role): ProducingModelIdentity.from_dict(identity)
            for role, identity in raw_prediction_identities.items()
        }
        raw_imported_prediction_sources = payload.get("imported_prediction_sources") or {}
        if not isinstance(raw_imported_prediction_sources, Mapping):
            raise TypeError(
                "imported_prediction_sources must be a mapping, got "
                f"{type(raw_imported_prediction_sources).__name__}"
            )
        imported_prediction_sources = {
            str(role): ImportedPredictionSource.from_dict(source)
            for role, source in raw_imported_prediction_sources.items()
        }

        raw_cilium_length_bounds = payload.get("cilium_length_bounds")
        cilium_length_bounds = (
            None
            if raw_cilium_length_bounds is None
            else CiliumLengthBoundsReport.from_dict(raw_cilium_length_bounds)
        )
        raw_objects_edited = payload.get("cilium_length_bounds_objects_edited_by_hand")
        if (
            cilium_length_bounds is not None
            and raw_objects_edited is None
            and package_schema_version < 18
        ):
            # Before schema 18 only a folder run wrote the record, with the
            # predicted objects nobody had edited, so it reads as not edited
            # by hand.
            raw_objects_edited = False
        if raw_objects_edited is not None and not isinstance(raw_objects_edited, bool):
            raise ValueError(
                "cilium_length_bounds_objects_edited_by_hand must be true or false, got "
                f"{raw_objects_edited!r}"
            )
        raw_nucleus_size_filter = payload.get("nucleus_size_filter")
        nucleus_size_filter = (
            None
            if raw_nucleus_size_filter is None
            else NucleusSizeFilterRecord.from_dict(raw_nucleus_size_filter)
        )

        raw_nucleus_instance_provenance = payload.get("nucleus_instance_provenance") or []
        if not isinstance(raw_nucleus_instance_provenance, list):
            raise TypeError(
                "nucleus_instance_provenance must be a list, got "
                f"{type(raw_nucleus_instance_provenance).__name__}"
            )
        nucleus_instance_provenance = tuple(
            NucleusInstanceProvenance.from_dict(item) for item in raw_nucleus_instance_provenance
        )

        raw_cross_checked = payload.get("pixel_size_um_cross_checked_sources") or ()
        if not isinstance(raw_cross_checked, (list, tuple)):
            raise TypeError(
                "pixel_size_um_cross_checked_sources must be a list or "
                f"tuple, got {type(raw_cross_checked).__name__}"
            )
        cross_checked_sources = tuple(str(source) for source in raw_cross_checked)
        stated_um_per_px = validated_pixel_size_cross_check_stated_values(
            cross_checked_sources,
            payload.get("pixel_size_um_cross_checked_stated_um_per_px"),
        )
        raw_drift_warning = payload.get(
            "pixel_size_um_cross_check_drift_warning_absolute_um_per_px"
        )
        if raw_drift_warning is None:
            drift_warning: float | None = None
        else:
            if isinstance(raw_drift_warning, bool) or not isinstance(
                raw_drift_warning, (int, float)
            ):
                raise TypeError(
                    "pixel_size_um_cross_check_drift_warning_absolute_um_per_px "
                    f"must be int, float, or absent, got {type(raw_drift_warning).__name__}"
                )
            drift_warning = float(raw_drift_warning)

        # A manifest that names the field and records nothing for it is
        # refused in words that name the field, like one that omits it.
        raw_pixel_size = payload["pixel_size_um"]
        try:
            if raw_pixel_size is None or isinstance(raw_pixel_size, bool):
                raise TypeError
            pixel_size_um = float(raw_pixel_size)
        except (TypeError, ValueError):
            raise ValueError(
                "pixel_size_um must be a pixel size in µm/px, "
                f"got {raw_pixel_size!r}"
            ) from None

        package = cls(
            sample_id=str(payload["sample_id"]),
            payload_path=Path(str(payload["payload_path"])),
            pixel_size_um=pixel_size_um,
            pixel_size_um_source=str(payload["pixel_size_um_source"]),
            # A machine-produced package writes annotator as null. Reading it
            # back through the required-text validator would reject the very
            # file this contract version writes, so absence is passed through
            # and re-checked by `_validate_annotator_absence` in __post_init__.
            annotator=(
                None
                if payload.get("annotator") is None
                else provenance_text(payload.get("annotator"), "annotator")
            ),
            slide_id=optional_provenance_text(payload.get("slide_id"), "slide_id"),
            image_sha256=str(payload["image_sha256"]),
            mask_sha256=str(payload["mask_sha256"]),
            source_fingerprint=str(payload["source_fingerprint"]),
            plugin_version=(
                None
                if payload.get("plugin_version") is None
                else provenance_text(payload["plugin_version"], "plugin_version")
            ),
            mask_schema=str(payload["mask_schema"]),
            companion_masks=companion_masks,
            parent_links=parent_links,
            cilium_polylines=cilium_polylines,
            cilium_objects=cilium_objects,
            cilium_object_projection_policy=(
                None
                if payload.get("cilium_object_projection_policy") is None
                else str(payload["cilium_object_projection_policy"])
            ),
            nucleus_objects=nucleus_objects,
            nucleus_object_projection_policy=(
                None
                if payload.get("nucleus_object_projection_policy") is None
                else str(payload["nucleus_object_projection_policy"])
            ),
            basal_body_annotations=basal_body_annotations,
            annotation_status=annotation_status,
            channels=channels,
            spec_overrides=spec_overrides,
            overlay_derived=overlay_derived,
            overlay_source_planes=overlay_source_planes,
            overlay_source_plane_count=overlay_source_plane_count,
            confirmed_no_cilia=bool(payload.get("confirmed_no_cilia", False)),
            confirmed_no_nuclei=payload.get("confirmed_no_nuclei", False),
            marker_entries=marker_entries_from_manifest(payload.get("markers")),
            # Present means named: an empty or placeholder value is refused by
            # the field's own check, never read as absence.
            source_lab=payload.get("source_lab"),
            object_cardinality=object_cardinality,  # type: ignore[arg-type]
            prediction_source_model_ids=prediction_source_model_ids,
            prediction_source_model_identities=prediction_source_model_identities,
            imported_prediction_sources=imported_prediction_sources,
            nucleus_instance_provenance=nucleus_instance_provenance,
            cilium_length_bounds=cilium_length_bounds,
            cilium_length_bounds_objects_edited_by_hand=raw_objects_edited,
            nucleus_size_filter=nucleus_size_filter,
            derived_from_sample_id=(
                None
                if payload.get("derived_from_sample_id") is None
                else provenance_text(
                    payload["derived_from_sample_id"],
                    "derived_from_sample_id",
                )
            ),
            derived_from_sample_fingerprint=(
                None
                if payload.get("derived_from_sample_fingerprint") is None
                else str(payload["derived_from_sample_fingerprint"])
            ),
            derivation_id=(
                None
                if payload.get("derivation_id") is None
                else provenance_text(
                    payload["derivation_id"],
                    "derivation_id",
                )
            ),
            **extract_top_level_metadata_source_kwargs(payload),
            microscope=optional_provenance_text(payload.get("microscope"), "microscope"),
            protocol=optional_provenance_text(payload.get("protocol"), "protocol"),
            cell_line=optional_provenance_text(payload.get("cell_line"), "cell_line"),
            experiment_id=optional_provenance_text(payload.get("experiment_id"), "experiment_id"),
            derived_metadata=_parse_derived_metadata(payload.get("derived_metadata")),
            package_schema_version=package_schema_version,
            root_dir=parse_path(stringify_path(root_dir)),
            pixel_size_um_cross_checked_sources=cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=drift_warning,
            pixel_size_um_cross_checked_stated_um_per_px=stated_um_per_px,
            pixel_size_um_stated_by_channel=validated_pixel_size_stated_by_channel(
                payload.get("pixel_size_um_stated_by_channel")
            ),
            **extract_cohort_metadata_kwargs(payload),
        )
        _require_payload_fingerprint_matches_input(package, payload=payload)
        return package


def channels_from_manifest(raw: object) -> SampleChannels:
    """The channel bindings a manifest records under ``channels``; none when absent."""

    raw_channels = raw or []
    if not isinstance(raw_channels, list):
        raise TypeError(f"channels must be a list, got {type(raw_channels).__name__}")
    return SampleChannels(
        assignments=tuple(
            ChannelAssignment(
                index=int(entry["index"]),
                marker_id=str(entry["marker_id"]),
                # Channel attribution is in-memory state and is not written,
                # so a reloaded binding has no known origin and reads back as
                # ``None`` (no pill); a source the manifest does record is
                # kept.
                marker_id_source=(
                    str(raw_source)
                    if (raw_source := entry.get("marker_id_source")) is not None
                    else None
                ),
                display_name=str(entry["display_name"]),
                source_plane_index=entry.get("source_plane_index"),
                # A package the loader wrote for a deliberately deferred
                # contested measurement channel carries this flag so the
                # reopen path restores its soft state. Absent for every other
                # channel, where it reads False.
                deferred_contested=bool(entry.get("deferred_contested", False)),
            )
            for entry in raw_channels
        )
    )


def marker_entries_from_manifest(raw: object) -> tuple[MarkerLibraryEntry, ...]:
    """The marker definitions a manifest carries under ``markers``; none when absent."""

    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"markers must be a list of marker definitions, got {type(raw).__name__}")
    return tuple(
        marker_library_entry_from_dict(item, source="the sample manifest's markers") for item in raw
    )


def _parse_derived_metadata(raw: object) -> dict[str, DerivedMetadataEntry]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"derived_metadata must be a mapping, got {type(raw).__name__}")
    return {
        str(name): DerivedMetadataEntry.from_dict(cast("Mapping[str, object]", entry))
        for name, entry in raw.items()
    }


def _require_payload_fingerprint_matches_input(
    package: SamplePackage,
    *,
    payload: dict[str, object],
) -> None:
    expected = payload.get("payload_fingerprint")
    if expected is None:
        # Every manifest the loader accepts carries a schema version, and
        # every versioned manifest records its payload fingerprint.
        raise SamplePackageSemanticError(
            package_path=package.root_dir or Path("."),
            message="sample manifest is missing payload_fingerprint",
        )
    actual = package.payload_fingerprint
    expected_text = str(expected)
    if actual != expected_text:
        raise SamplePackageIntegrityError(
            package_path=package.root_dir or Path("."),
            field="payload_fingerprint",
            expected_sha256=expected_text,
            actual_sha256=actual,
        )


def hash_cilium_polyline_points(points: tuple[tuple[float, float], ...]) -> str:
    """Return a stable digest for one polyline's float64 point array.

    The digest covers fixed tags (the domain, the dtype, two coordinates per
    point), the point count, and each point as little-endian float64
    ``(row, col)``. The tags are part of every recorded ``points_sha256``, so
    their text never changes.
    """

    digest = hashlib.sha256()
    digest.update(b"ciliaml-polyline-points-v1\0")
    digest.update(b"float64\0")
    digest.update(str(len(points)).encode("ascii"))
    digest.update(b"\0")
    digest.update(b"2\0")
    for row, col in points:
        digest.update(struct.pack("<dd", float(row), float(col)))
    return digest.hexdigest()
