"""Own the non-overlapping directory layout and state files of one training run
(``job.yaml``, ``run_state.yaml``, ``phase.yaml``, ``code.yaml``, ``work/``,
``model_pack/``, ``run_record.yaml``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml_document, write_yaml

# ``set_aside``: a stopped or failed run the user chose not to resume. Its
# folder and everything in it are kept; it is only no longer offered for resume.
RUN_STATUSES = ("running", "stopped", "failed", "finished", "set_aside")


@dataclass(frozen=True)
class RunDirectory:
    """Path accessors for a single training run directory rooted at ``root``."""

    root: Path

    @property
    def job_path(self) -> Path:
        return self.root / "job.yaml"

    @property
    def state_path(self) -> Path:
        return self.root / "run_state.yaml"

    @property
    def phase_path(self) -> Path:
        return self.root / "phase.yaml"

    @property
    def work_dir(self) -> Path:
        return self.root / "work"

    @property
    def pack_dir(self) -> Path:
        return self.root / "model_pack"

    @property
    def record_path(self) -> Path:
        return self.root / "run_record.yaml"

    @property
    def code_path(self) -> Path:
        """The code identity the run started under; a resume must run the same code."""

        return self.root / "code.yaml"

    @property
    def supervision_dir(self) -> Path:
        return self.work_dir / "supervision"

    @classmethod
    def create(cls, root: str | Path) -> RunDirectory:
        """Create a fresh run directory and ``work/``. Raises ``FileExistsError`` if
        ``root`` is a file or non-empty directory.
        """

        root = Path(root)
        if root.exists():
            if not root.is_dir():
                raise FileExistsError(f"the run folder {root} exists and is not a folder")
            if any(root.iterdir()):
                raise FileExistsError(
                    f"the run folder {root} already holds files; a run never writes over another run"
                )
        root.mkdir(parents=True, exist_ok=True)
        run = cls(root)
        run.work_dir.mkdir()
        return run

    @classmethod
    def open_existing(cls, root: str | Path) -> RunDirectory:
        """Open an existing run folder; raises ``FileNotFoundError`` when it has no ``job.yaml``."""
        run = cls(Path(root))
        if not run.job_path.is_file():
            raise FileNotFoundError(f"{root} is not a training run folder: it has no job.yaml")
        return run


def write_state(
    run: RunDirectory,
    *,
    status: str,
    phase: str | None,
    detail: str | None = None,
    error: BaseException | str | None = None,
    resumable_from_epoch: int | None = None,
    training_seconds: float | None = None,
) -> None:
    """Overwrite ``run_state.yaml`` with UTC timestamp, ``status`` (in
    ``RUN_STATUSES``), ``phase``, ``resumable``, and optional
    ``resumable_from_epoch``, ``detail``, ``error``, and ``training_seconds``
    (rounded to 0.1 s, carried forward when ``None``).

    Raises ``ValueError`` if ``status`` is not in ``RUN_STATUSES``.
    """

    if status not in RUN_STATUSES:
        raise ValueError(f"status must be one of {list(RUN_STATUSES)}, got {status!r}")
    payload: dict[str, object] = {
        "status": status,
        "phase": phase,
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "resumable": resumable_from_epoch is not None,
    }
    if resumable_from_epoch is not None:
        payload["resumable_from_epoch"] = int(resumable_from_epoch)
    if detail is not None:
        payload["detail"] = detail
    if error is not None:
        payload["error"] = (
            error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        )
    if training_seconds is None and run.state_path.is_file():
        training_seconds = read_yaml_document(run.state_path).get("training_seconds")
    if training_seconds is not None:
        payload["training_seconds"] = round(float(training_seconds), 1)
    write_yaml(run.state_path, payload)


def read_state(run: RunDirectory) -> dict:
    """Read and validate ``run_state.yaml``. Raises ``FileNotFoundError`` if absent or
    ``ValueError`` if ``status`` is not in ``RUN_STATUSES``.
    """
    if not run.state_path.is_file():
        raise FileNotFoundError(f"{run.root} has no run_state.yaml")
    payload = read_yaml_document(run.state_path)
    if not isinstance(payload, dict) or payload.get("status") not in RUN_STATUSES:
        raise ValueError(f"{run.state_path} does not record a run status")
    return payload


def read_phase(run: RunDirectory) -> str | None:
    """The stage the worker last entered, or ``None`` before it entered any."""

    if not run.phase_path.is_file():
        return None
    try:
        payload = read_yaml_document(run.phase_path)
    except Exception:  # a phase file being replaced mid-read is read again on the next poll
        return None
    return payload.get("phase") if isinstance(payload, dict) else None


__all__ = ["RUN_STATUSES", "RunDirectory", "read_phase", "read_state", "write_state"]
