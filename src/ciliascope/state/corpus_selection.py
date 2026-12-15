"""Registered packages and the current selection for training.

Filters determine which package directories are selected. Replacing the
selection notifies all subscribers without changing measurements.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.contracts.cohort_state import CohortTableState
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.finalization.finalized_packages import (
    finalized_package_verdict,
    kept_finalized_package_verdict,
)
from ciliascope.io.package.package_faults import package_fault
from ciliascope.io.package.sample_packages import rows_from_sample_package_dirs
from ciliascope.state.session import CiliaSCOPESession
from ciliascope.state.session_signals import _Signal


class CorpusSelection:
    """Observable package roster, filters and selection."""

    def __init__(self, *, session: CiliaSCOPESession) -> None:
        self._session = session
        self._state = CohortTableState()
        self._unreadable: tuple[tuple[Path, str], ...] = ()
        self.changed = _Signal()

    @property
    def state(self) -> CohortTableState:
        """Current rows, filters and selection."""

        return self._state

    def set_state(self, state: CohortTableState) -> None:
        """Replace the current table state and emit ``changed`` unconditionally, even
        when the filtered package set is unchanged.
        """

        self._state = state
        self.changed.emit()

    def reload_rows_from_session(self) -> None:
        """Rebuild rows for registered session packages using cached finalization
        verdicts and emit ``changed``. Packages without a readable image key are
        omitted from rows and recorded in ``unreadable_packages`` with their fault.
        """

        readable: list[Path] = []
        unreadable: list[tuple[Path, str]] = []
        for package_dir_raw in self._session.sample_package_dirs:
            package_dir = Path(package_dir_raw)
            verdict = finalized_package_verdict(package_dir)
            if verdict.image_key is None:
                unreadable.append((package_dir, _what_is_wrong(package_dir, verdict.failure)))
            else:
                readable.append(package_dir)
        rows = rows_from_sample_package_dirs(readable, read_package=_package_the_gate_read)
        self._unreadable = tuple(unreadable)
        self.set_state(self._state.with_rows(rows))

    @property
    def unreadable_packages(self) -> tuple[tuple[Path, str], ...]:
        """Registered packages the last reload could not read, each with what is wrong with it."""

        return self._unreadable

    def filtered_package_dirs(self) -> tuple[Path, ...]:
        """Return currently filtered package directories in row order."""

        return tuple(row.package_dir for row in self._state.filtered_rows())


def _package_the_gate_read(package_dir: Path) -> SamplePackage | None:
    verdict = kept_finalized_package_verdict(package_dir)
    return None if verdict is None else verdict.recorded_package


def _what_is_wrong(package_dir: Path, failure: Exception | None) -> str:
    """Format an actionable fault for an unreadable package, preferring
    ``package_fault`` on ``failure.__cause__`` over the outer finalization wrapper
    text.
    """

    if failure is None:
        return "its image could not be read"
    cause = failure.__cause__
    if cause is not None:
        return package_fault(package_dir, cause)
    return " ".join(str(failure).split())
