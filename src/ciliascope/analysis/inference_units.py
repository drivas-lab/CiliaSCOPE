"""The levels a comparison can be summarized at, and what each one is called.

A comparison has two levels that are easy to conflate. The *object level* is
what was measured -- one row per cilium, or one row per nucleus -- and is
fixed by the endpoint's source table. The *unit of inference* is what the
test runs on, and may sit above the object level: nucleus shapes summarized
per field are still nuclei that were measured, tested as field means.

Every fact that depends on either level lives in the one record per level in
:data:`INFERENCE_UNITS`: which column identifies a row, which table backs it,
what its objects are called in prose and in a count payload, and where it sits
in the experimental hierarchy. Keep it that way: a noun restated in a
consuming module is how a real count ends up under the wrong object's name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ciliascope.contracts.experimental_hierarchy import HierarchyLevelId

# The observation levels a comparison can be summarized at, object levels
# first. ``per_cilium`` and ``per_nucleus`` are object levels: one row per
# measured object, below any randomization unit, so they are display and
# descriptive levels rather than inferential ones. Which of the two an
# endpoint can offer follows its source table -- a nucleus shape has no
# cilium to be counted at, and a cilium length has no nucleus.
#
# The grouping levels that follow are in no particular order of coarseness,
# because they have none in general: a cohort declares its own hierarchy, and
# only that hierarchy decides which level is at or above the randomization
# unit.
UnitOfInference = Literal[
    "per_cilium",
    "per_nucleus",
    "per_image",
    "per_well",
    "per_biological_replicate",
    "per_technical_replicate",
    "per_animal",
    "per_organoid",
    "per_patient_line",
    "per_differentiation_batch",
]


@dataclass(frozen=True)
class ObjectTable:
    """The measurement table backing one object level.

    Present only on object levels. A field, a well, and a biological
    replicate are groupings of measured objects rather than objects
    themselves, so no table is keyed on them.

    Attributes
    ----------
    source_table_role : str
        The table's role name (``per_cilium``, ``per_nucleus``).
    id_column : str
        The column identifying an object within its sample.
    csv_sha_key : str
        The key under which the table's SHA-256 digest is recorded.
    carries_parent_link : bool
        Whether a row names a parent object it was assigned to. Parentage is
        a property of a cilium (whether, how and to which nucleus it was
        assigned); a nucleus is assigned to nothing, so ``per_nucleus.csv``
        carries no ``is_orphan`` and no ``parent_assignment_source``. The
        object level decides, not the columns present, so a per-cilium table
        that lost those columns is refused rather than passed unchecked.
    """

    source_table_role: str
    id_column: str
    csv_sha_key: str
    carries_parent_link: bool


@dataclass(frozen=True)
class InferenceUnit:
    """One level a comparison can be summarized at, and how it is named.

    Attributes
    ----------
    unit_of_inference : UnitOfInference
        The level.
    singular_noun : str
        The bare noun, for composing "per-<noun>" and "between-<noun>" prose.
    plural_noun : str
        The plural noun.
    display_name : str
        The capitalized label naming what one point on a figure is.
    mean_label : str
        The noun in the method label, naming the mean the test runs on.
    count_key : str
        This level's key in a comparison's counts payload, and the
        ``n_<count_key>`` exported column. The count is of whatever the level
        holds, so a comparison over nucleus shape counts nuclei; one key for
        both object levels would report a nucleus count under a cilium label.
        It is a single token because a column name allows no space.
    hierarchy_level : HierarchyLevelId or None
        Where this level sits in the declared experimental hierarchy.
        ``None`` for the object levels, which sit below every declared level,
        so a comparison summarized at one is never at or above the
        randomization unit.
    object_table : ObjectTable or None
        The table keyed on this level; ``None`` for a grouping level.
    """

    unit_of_inference: UnitOfInference
    singular_noun: str
    plural_noun: str
    display_name: str
    mean_label: str
    count_key: str
    hierarchy_level: HierarchyLevelId | None
    object_table: ObjectTable | None


INFERENCE_UNITS: tuple[InferenceUnit, ...] = (
    InferenceUnit(
        unit_of_inference="per_cilium",
        singular_noun="cilium",
        plural_noun="cilia",
        display_name="Cilium",
        mean_label="cilium",
        count_key="cilia",
        hierarchy_level=None,
        object_table=ObjectTable(
            source_table_role="per_cilium",
            id_column="cilium_id",
            csv_sha_key="per_cilium_csv_sha256",
            carries_parent_link=True,
        ),
    ),
    InferenceUnit(
        unit_of_inference="per_nucleus",
        singular_noun="nucleus",
        plural_noun="nuclei",
        display_name="Nucleus",
        mean_label="nucleus",
        count_key="nuclei",
        hierarchy_level=None,
        object_table=ObjectTable(
            source_table_role="per_nucleus",
            id_column="nucleus_id",
            csv_sha_key="per_nucleus_csv_sha256",
            carries_parent_link=False,
        ),
    ),
    InferenceUnit(
        unit_of_inference="per_image",
        singular_noun="FOV",
        plural_noun="FOV",
        display_name="FOV",
        mean_label="field",
        count_key="fields",
        hierarchy_level="fov",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_well",
        singular_noun="well",
        plural_noun="wells",
        display_name="Well",
        mean_label="well",
        count_key="wells",
        hierarchy_level="well",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_biological_replicate",
        singular_noun="biological replicate",
        plural_noun="biological replicates",
        display_name="Biological replicate",
        mean_label="replicate",
        count_key="replicates",
        hierarchy_level="biological_replicate",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_technical_replicate",
        singular_noun="technical replicate",
        plural_noun="technical replicates",
        display_name="Technical replicate",
        mean_label="technical replicate",
        count_key="technical_replicates",
        hierarchy_level="technical_replicate",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_animal",
        singular_noun="animal",
        plural_noun="animals",
        display_name="Animal",
        mean_label="animal",
        count_key="animals",
        hierarchy_level="animal",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_organoid",
        singular_noun="organoid",
        plural_noun="organoids",
        display_name="Organoid",
        mean_label="organoid",
        count_key="organoids",
        hierarchy_level="organoid",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_patient_line",
        singular_noun="patient line",
        plural_noun="patient lines",
        display_name="Patient line",
        mean_label="patient line",
        count_key="patient_lines",
        hierarchy_level="patient_line",
        object_table=None,
    ),
    InferenceUnit(
        unit_of_inference="per_differentiation_batch",
        singular_noun="differentiation batch",
        plural_noun="differentiation batches",
        display_name="Differentiation batch",
        mean_label="differentiation batch",
        count_key="differentiation_batches",
        hierarchy_level="differentiation_batch",
        object_table=None,
    ),
)

_BY_UNIT: dict[str, InferenceUnit] = {unit.unit_of_inference: unit for unit in INFERENCE_UNITS}
_BY_TABLE_ROLE: dict[str, InferenceUnit] = {
    unit.object_table.source_table_role: unit
    for unit in INFERENCE_UNITS
    if unit.object_table is not None
}

OBJECT_UNITS: tuple[InferenceUnit, ...] = tuple(
    unit for unit in INFERENCE_UNITS if unit.object_table is not None
)
OBJECT_UNIT_LEVELS: tuple[UnitOfInference, ...] = tuple(
    unit.unit_of_inference for unit in OBJECT_UNITS
)
OBJECT_TABLE_ROLES: tuple[str, ...] = tuple(
    unit.object_table.source_table_role for unit in OBJECT_UNITS
)
SUMMARY_UNIT_LEVELS: tuple[UnitOfInference, ...] = tuple(
    unit.unit_of_inference for unit in INFERENCE_UNITS if unit.object_table is None
)
_NOUN_BY_ID_COLUMN: dict[str, str] = {
    unit.object_table.id_column: unit.singular_noun for unit in OBJECT_UNITS
}
# A per-field rate table is keyed on fields. A field is an image, not a
# measured object, so no object level declares it; it is named here so a
# field-keyed SuperPlot refuses a duplicated field by name.
_NOUN_BY_ID_COLUMN["field_id"] = "field"


def inference_unit(unit_of_inference: str) -> InferenceUnit:
    """The record for one level.

    Parameters
    ----------
    unit_of_inference : str
        A level name, e.g. ``"per_biological_replicate"``.

    Returns
    -------
    InferenceUnit
        The level's record.

    Raises
    ------
    ValueError
        If the level is not declared in :data:`INFERENCE_UNITS`.
    """

    try:
        return _BY_UNIT[unit_of_inference]
    except KeyError:
        raise ValueError(
            f"unsupported unit_of_inference {unit_of_inference!r}; "
            f"declared levels are {tuple(_BY_UNIT)}"
        ) from None


def object_noun(id_column: str) -> str:
    """The bare noun for the object a table's identity column names.

    Used so that a refusal says which kind of row is duplicated or malformed
    rather than "object".

    Parameters
    ----------
    id_column : str
        An object level's identity column, or ``field_id`` of the per-field
        rate table.

    Returns
    -------
    str
        The singular noun (``"cilium"``, ``"nucleus"``, ``"field"``).

    Raises
    ------
    ValueError
        If the column identifies no declared object level and is not
        ``field_id``.
    """

    try:
        return _NOUN_BY_ID_COLUMN[id_column]
    except KeyError:
        raise ValueError(
            f"{id_column!r} identifies no declared object level; "
            f"declared identity columns are {tuple(_NOUN_BY_ID_COLUMN)}"
        ) from None


def object_table(unit_of_inference: str) -> ObjectTable:
    """The measurement table backing one object level.

    Parameters
    ----------
    unit_of_inference : str
        An object level (``per_cilium`` or ``per_nucleus``).

    Returns
    -------
    ObjectTable
        The table keyed on that level.

    Raises
    ------
    ValueError
        If the level is undeclared or summarizes objects by well, field
        or replicate.
    """

    unit = inference_unit(unit_of_inference)
    if unit.object_table is None:
        raise ValueError(
            f"{unit_of_inference!r} is a summary level, not an object level; "
            f"object levels are {OBJECT_UNIT_LEVELS}"
        )
    return unit.object_table


def object_unit_for_table_role(source_table_role: str) -> InferenceUnit | None:
    """The object level a measurement table is keyed on, if it is keyed on one.

    Parameters
    ----------
    source_table_role : str
        A measurement table role.

    Returns
    -------
    InferenceUnit or None
        The object level, or ``None`` for a table keyed on no object level:
        ``per_field_summary`` holds counts over nuclei rather than one row per
        measured object.
    """

    return _BY_TABLE_ROLE.get(source_table_role)


__all__ = [
    "INFERENCE_UNITS",
    "OBJECT_TABLE_ROLES",
    "OBJECT_UNITS",
    "OBJECT_UNIT_LEVELS",
    "SUMMARY_UNIT_LEVELS",
    "InferenceUnit",
    "ObjectTable",
    "UnitOfInference",
    "inference_unit",
    "object_table",
    "object_unit_for_table_role",
]
