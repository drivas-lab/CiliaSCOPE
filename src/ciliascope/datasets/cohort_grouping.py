"""Batch-effect groups for nucleus-model evaluation.

Folder-name recipes supply the hold-out key and acquisition covariates
at dataset preparation time. These assignments leave the sample packages
unchanged. Only a cohort hold-out requires a grouping key.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ciliascope.io.source.cohort_patterns import CohortMatch, parse_folder_name

_OPERATOR_SOURCE = "folder-name operator prefix (data creator, not the annotator)"
_DERIVED_MICROSCOPE_SOURCE = "folder-name acquisition run"


@dataclass(frozen=True)
class CohortGrouping:
    """The cohort key and covariates for one sample, each with its provenance.

    Attributes
    ----------
    cohort_group : str | None
        Hold-out key, absent only if optional and unresolved.
    cohort_group_source : str | None
        Folder attribute supplying the key, or ``None``.
    microscope : str | None
        Derived or declared instrument when available.
    microscope_source : str | None
        Source of the instrument assignment, or ``None``.
    operator : str | None
        Image creator from the folder prefix, distinct from the annotator.
    operator_source : str | None
        Source of the operator name, ``None`` when the prefix is absent.
    """

    cohort_group: str | None
    cohort_group_source: str | None
    # Acquisition metadata can be absent independently of the cohort key.
    microscope: str | None
    microscope_source: str | None
    operator: str | None
    operator_source: str | None


def cohort_grouping_from_match(
    match: CohortMatch | None,
    *,
    default_microscope: str | None,
    default_microscope_source: str | None,
    require_cohort_group: bool = True,
) -> CohortGrouping:
    """Resolve ``CohortGrouping`` and provenance from a folder-name ``match``.
    Cohort-key precedence is ``cell_line``, then ``study`` (plus ``-Slide<slide>``
    when present), then ``protocol``. A derived microscope overrides
    ``default_microscope``. Raises ``ValueError`` if a required key is missing or
    only one of ``default_microscope`` and ``default_microscope_source`` is supplied.
    """

    if require_cohort_group:
        cohort_group, cohort_group_source = _resolve_cohort_group(match)
    else:
        cohort_group, cohort_group_source = _resolve_optional_cohort_group(match)
    microscope, microscope_source = _resolve_microscope(
        match,
        default_microscope=default_microscope,
        default_microscope_source=default_microscope_source,
    )
    operator, operator_source = _resolve_operator(match)
    return CohortGrouping(
        cohort_group=cohort_group,
        cohort_group_source=cohort_group_source,
        microscope=microscope,
        microscope_source=microscope_source,
        operator=operator,
        operator_source=operator_source,
    )


def cohort_grouping_for_folder(
    folder_name: str,
    *,
    default_microscope: str | None,
    default_microscope_source: str | None,
    require_cohort_group: bool = True,
) -> CohortGrouping:
    """Parse ``folder_name`` under the active knowledge pack and resolve its
    ``CohortGrouping`` via ``cohort_grouping_from_match``.
    """

    return cohort_grouping_from_match(
        parse_folder_name(folder_name),
        default_microscope=default_microscope,
        default_microscope_source=default_microscope_source,
        require_cohort_group=require_cohort_group,
    )


def unresolvable_cohort_groups(folder_names: Iterable[str]) -> dict[str, str]:
    """Return ``{folder_name: error_message}`` for each folder name that yields no
    cohort key under active recipes.
    """

    failures: dict[str, str] = {}
    for folder_name in folder_names:
        try:
            _resolve_cohort_group(parse_folder_name(folder_name))
        except ValueError as error:
            failures[folder_name] = str(error)
    return failures


def require_cohort_groups(folder_names: Iterable[str]) -> None:
    """Raise ``ValueError`` listing every unresolved folder name, reason, and
    knowledge-pack locations if any lacks a cohort key.
    """

    failures = unresolvable_cohort_groups(folder_names)
    if not failures:
        return
    listed = "\n".join(
        f"  {name}: {reason}" for name, reason in sorted(failures.items())
    )
    raise ValueError(
        f"{len(failures)} sample(s) yield no cohort_group under the active "
        "folder-name recipes; a cohort hold-out needs the lab's "
        "cohort_patterns.yaml (CILIASCOPE_KNOWLEDGE_PACK, ~/.ciliascope/knowledge, or "
        f"the release's knowledge/ directory):\n{listed}"
    )


def _resolve_cohort_group(match: CohortMatch | None) -> tuple[str, str]:
    if match is None:
        raise ValueError(
            "cannot derive cohort_group: folder name matched no cohort recipe"
        )
    cell_line = match.fields.get("cell_line")
    if cell_line:
        return cell_line, "folder-name cell line"
    study = match.unmapped_captures.get("study")
    if study:
        slide = match.unmapped_captures.get("slide")
        if slide:
            return f"{study}-Slide{slide}", "folder-name study and slide"
        return study, "folder-name study"
    protocol = match.fields.get("protocol")
    if protocol:
        return protocol, "folder-name protocol (no cell line or study in name)"
    raise ValueError(
        "cannot derive cohort_group: folder-name match carries no cell line, "
        f"study, or protocol (pattern {match.pattern_name!r})"
    )


def _resolve_optional_cohort_group(
    match: CohortMatch | None,
) -> tuple[str | None, str | None]:
    try:
        return _resolve_cohort_group(match)
    except ValueError:
        return None, None


def _resolve_microscope(
    match: CohortMatch | None,
    *,
    default_microscope: str | None,
    default_microscope_source: str | None,
) -> tuple[str | None, str | None]:
    derived = None if match is None else match.derived_fields.get("microscope")
    if derived:
        return derived, _DERIVED_MICROSCOPE_SOURCE
    if (default_microscope is None) != (default_microscope_source is None):
        raise ValueError("a default microscope is stated together with its source, or neither")
    return default_microscope, default_microscope_source


def _resolve_operator(match: CohortMatch | None) -> tuple[str | None, str | None]:
    operator = None if match is None else match.unmapped_captures.get("operator_token")
    if operator:
        return operator, _OPERATOR_SOURCE
    return None, None
