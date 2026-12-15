"""Headless access to a cohort's declared experimental design."""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.contracts.experimental_hierarchy import (
    ExperimentalHierarchy,
    ExperimentalHierarchyLevel,
    HierarchyLevelId,
    HierarchyRowField,
    RandomizationSpecification,
)


@dataclass(frozen=True)
class StudyDesignRequest:
    """The declared experimental hierarchy and randomization of one cohort.

    Attributes
    ----------
    experimental_design : str
        The cohort manifest's ``experimental_design``.
    biological_unit_modality : str or None
        The cohort manifest's ``biological_unit_modality``.
    hierarchy : ExperimentalHierarchy
        The declared levels, each with the cohort-row field naming it.
    randomization : RandomizationSpecification
        Which hierarchy level was randomized to conditions.
    """

    experimental_design: str
    biological_unit_modality: str | None
    hierarchy: ExperimentalHierarchy
    randomization: RandomizationSpecification

    @property
    def randomization_row_field(self) -> HierarchyRowField:
        """Return the cohort-row field that identifies randomized units."""

        return self.require_level(self.randomization.level_id).row_field

    def require_level(
        self,
        level_id: HierarchyLevelId,
    ) -> ExperimentalHierarchyLevel:
        """Return the declared hierarchy level with ``level_id``.

        Parameters
        ----------
        level_id : HierarchyLevelId
            A level identifier from the fixed vocabulary of hierarchy levels.

        Returns
        -------
        ExperimentalHierarchyLevel
            The cohort's declaration of that level.

        Raises
        ------
        ValueError
            If the cohort's hierarchy does not declare ``level_id``.
        """

        for level in self.hierarchy.levels:
            if level.level_id == level_id:
                return level
        raise ValueError(f"hierarchy level {level_id!r} is not declared")


def study_design_request_from_manifest(
    manifest: CohortManifest,
) -> StudyDesignRequest:
    """Read the study design declared by a cohort manifest.

    Parameters
    ----------
    manifest : CohortManifest
        The cohort manifest.

    Returns
    -------
    StudyDesignRequest
        The manifest's design, modality, hierarchy and randomization.
    """

    return StudyDesignRequest(
        experimental_design=manifest.experimental_design,
        biological_unit_modality=manifest.biological_unit_modality,
        hierarchy=manifest.hierarchy,
        randomization=manifest.randomization,
    )
