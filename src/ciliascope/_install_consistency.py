"""Detect when the imported ``ciliascope`` shadows a different on-disk checkout.

The editable install written by ``pip install -e .`` puts a single
absolute path on ``sys.path`` (the ``_editable_impl_ciliascope.pth`` entry
under the active conda env's ``site-packages``). That path always
points at one specific checkout. If ``python`` starts from a different
on-disk checkout without first prepending that checkout's ``src/`` to
``PYTHONPATH``, ``import ciliascope`` silently loads the editable
install's source. Tests pass, scripts run, but the code being exercised
is not the code the cwd is showing.

This module emits a warning in exactly that mismatch case so the
shadow is visible the first time ``ciliascope`` is imported in a process,
not the next time someone draws a wrong conclusion from a stale
render. This can affect notebooks, interactive interpreters and scripts.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path


def _check_install_consistency(
    *, here: Path | None = None, cwd: Path | None = None
) -> str | None:
    """Return a warning message if cwd holds a different checkout, else None.

    ``here`` is the directory containing the imported ``ciliascope`` package
    (``Path(__file__).resolve().parent`` at runtime). ``cwd`` is the
    process working directory. Both are exposed as parameters so tests
    can construct the failure scenario without manipulating the real
    filesystem layout.

    Walks up from ``cwd`` looking for a ``src/ciliascope/`` directory. If
    one is found and resolves to a path other than ``here``, the cwd
    is a different on-disk checkout and the editable install is
    shadowing it. If no ``src/ciliascope/`` is found in any ancestor, the
    cwd is unrelated to any checkout (e.g., a Jupyter notebook
    elsewhere on disk) and no warning is appropriate.
    """

    try:
        if here is None:
            here = Path(__file__).resolve().parent
        if cwd is None:
            cwd = Path(os.getcwd())
    except (OSError, ValueError):
        return None

    for ancestor in (cwd, *cwd.parents):
        candidate = ancestor / "src" / "ciliascope"
        if not candidate.is_dir():
            continue
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError):
            return None
        if resolved == here:
            return None
        return (
            f"ciliascope is loaded from {here.parent.parent} but the "
            f"current working directory has a different on-disk "
            f"checkout at {ancestor}. The editable install is "
            f"shadowing this checkout's source, so bare-python "
            f"invocations in this directory will not exercise the "
            f"changes you see in the file tree. Set "
            f"PYTHONPATH={ancestor / 'src'} before starting Python."
        )
    return None


def warn_if_shadowed_install() -> None:
    """Emit a warning when the imported source shadows the cwd's checkout.

    Called from ``ciliascope/__init__.py`` at first import. Python's
    warning filter handles deduplication so the message appears once
    per process, not once per import.
    """

    message = _check_install_consistency()
    if message is not None:
        warnings.warn(message, stacklevel=3)
