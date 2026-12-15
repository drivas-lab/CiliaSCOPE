"""Qt-free state for the standalone Compare window."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.analysis.compare.project import AnalysisProject, new_project
from ciliascope.analysis.compare.run_folder import RunFolder
from ciliascope.analysis.compare.suggestions import PrefillSuggestions, prefill_suggestions
from ciliascope.analysis.compare.validation import ValidationReport, validate_project

if TYPE_CHECKING:
    from ciliascope.analysis.compare.engine import CompareRun


@dataclass
class CompareWindowState:
    project: AnalysisProject
    runs: dict[str, RunFolder]
    suggestions: PrefillSuggestions
    validation: ValidationReport
    result: CompareRun | None = None
    project_path: Path | None = None
    dirty: bool = False
    current_run_names: dict[str, str] = field(default_factory=dict)
    """Each workspace run's current name, by the experiment identity its
    measurements record; a run renamed since it was measured is named so."""

    def run_name(self, run: RunFolder) -> str:
        """The run's current name when it is a measurement of a workspace run.

        Otherwise the name the folder was measured under.
        """

        experiment = run.experiment
        if experiment is not None and experiment.experiment_id in self.current_run_names:
            return self.current_run_names[experiment.experiment_id]
        return run.display_name

    def validate(self) -> ValidationReport:
        """Check the project, naming each run by its current name."""

        names = {run_id: self.run_name(run) for run_id, run in self.runs.items()}
        return validate_project(self.project, self.runs, names)

    @classmethod
    def empty(cls, name: str = "Untitled comparison") -> CompareWindowState:
        project = new_project(name, ())
        runs: dict[str, RunFolder] = {}
        return cls(
            project=project,
            runs=runs,
            suggestions=prefill_suggestions(()),
            validation=validate_project(project, runs),
        )

    def with_project(self, project: AnalysisProject) -> None:
        self.project = project
        self.suggestions = prefill_suggestions(tuple(self.runs.values()))
        self.validation = self.validate()
        self.result = None
        self.dirty = True

    def with_runs(self, runs: dict[str, RunFolder]) -> None:
        """Replace the loaded run folders with a fresh read of the same runs.

        The suggestions and the validation are derived from the folders, so
        they follow; the project and its dirty flag are untouched, since
        nothing the user chose has changed.
        """

        self.runs = runs
        self.suggestions = prefill_suggestions(tuple(runs.values()))
        self.validation = self.validate()


__all__ = ["CompareWindowState"]
