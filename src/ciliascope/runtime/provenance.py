"""Which code and interpreter produced a record.

A record that names the code behind it takes its answer from here: the Git
revision of the checkout the loaded ``ciliascope`` package was imported from,
the package's built version, and the interpreter and platform. The values are
collected under the fixed keys of :func:`run_environment`, so records written
by training, benchmarking, corpus publication and campaign preflight can be
compared field by field.

The revision follows one rule everywhere. Code imported from outside any Git
checkout (an installed wheel) has no revision and records ``None``. Code
imported from inside a checkout must name its revision; if Git cannot, the
call raises rather than recording ``None``, because ``None`` would claim the
code was never under version control.

Importing this module stays free of numpy, so a supervised child can read it
before it applies CPU containment.
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

RUN_ENVIRONMENT_SCHEMA = "ciliascope-run-environment-v1"
"""Version of the :func:`run_environment` record.

Records written before this record existed carry their own ad hoc keys
(``python``, ``python_version``, ``git_commit``, ``installed_ciliascope_version``
at the top level); a record carrying this schema id has exactly the keys
listed in :data:`RUN_ENVIRONMENT_KEYS`.
"""

RUN_ENVIRONMENT_KEYS = (
    "schema",
    "git_commit",
    "ciliascope_version",
    "python_version",
    "platform",
)


def loaded_source_root() -> Path:
    """Return the directory the running ``ciliascope`` package was imported from.

    In a source checkout this is the checkout's ``src`` directory; for an
    installed wheel it is the ``site-packages`` directory holding the package.
    """

    import ciliascope

    return Path(ciliascope.__file__).resolve().parents[1]


def containing_checkout(path: Path) -> Path | None:
    """Return the nearest directory at or above ``path`` holding a ``.git`` marker."""

    start = path if path.is_dir() else path.parent
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_directory(checkout: Path) -> Path:
    """Resolve the Git directory of ``checkout``, following a worktree marker file.

    Passing the directory explicitly to ``git`` keeps an inherited ``GIT_DIR``
    (set while a Git hook runs, for one) from answering for another repository.
    """

    marker = checkout / ".git"
    if not marker.is_file():
        return marker
    text = marker.read_text(encoding="utf-8").strip()
    if not text.startswith("gitdir: "):
        raise ValueError(f"invalid Git worktree marker: {marker}")
    git_directory = Path(text.removeprefix("gitdir: "))
    if not git_directory.is_absolute():
        git_directory = checkout / git_directory
    return git_directory.resolve()


def source_revision() -> str | None:
    """Return the Git revision of the loaded ``ciliascope`` source.

    ``None`` when the package was not imported from a Git checkout. Raises
    ``RuntimeError`` when it was, but Git cannot name the revision.
    """

    checkout = containing_checkout(loaded_source_root())
    if checkout is None:
        return None
    try:
        completed = subprocess.run(
            ["git", f"--git-dir={_git_directory(checkout)}", "rev-parse", "HEAD"],
            cwd=checkout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"the loaded CiliaSCOPE source is inside the Git checkout {checkout}, "
            "but its revision could not be resolved"
        ) from error
    revision = completed.stdout.strip()
    if not revision:
        raise RuntimeError(
            f"the loaded CiliaSCOPE source is inside the Git checkout {checkout}, "
            "but Git returned an empty revision"
        )
    return revision


def package_version() -> str | None:
    """Return the built version of the loaded package, or ``None`` for an unbuilt checkout."""

    import ciliascope

    return ciliascope.provenance_version


def run_environment() -> dict[str, object]:
    """Return the run-environment record: revision, package version, interpreter, platform.

    The keys are always :data:`RUN_ENVIRONMENT_KEYS`, in that order; a value
    that cannot be known is ``None``, never a placeholder string.
    """

    return {
        "schema": RUN_ENVIRONMENT_SCHEMA,
        "git_commit": source_revision(),
        "ciliascope_version": package_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


__all__ = [
    "RUN_ENVIRONMENT_KEYS",
    "RUN_ENVIRONMENT_SCHEMA",
    "containing_checkout",
    "loaded_source_root",
    "package_version",
    "run_environment",
    "source_revision",
]
