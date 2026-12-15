"""The version of a source checkout, read from Git when the package is imported.

A build writes ``_version.py`` once, when it is built or installed. An
editable install keeps importing the checkout's source as it changes, so its
``_version.py`` goes on naming the commit it was installed at while the code
moves on, and a record stamped from it names code that did not run. Code
imported from a checkout's ``src`` directory therefore takes its version from
``git describe`` on that checkout at import, in the same form the build uses:
the last release tag, the commits since it and the commit, with ``.dirty``
when the working tree has uncommitted changes.

Importing this module stays free of numpy and of the rest of the package.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_DESCRIBE = re.compile(r"^v(?P<release>\d+(?:\.\d+)*)-(?P<distance>\d+)-g(?P<commit>[0-9a-f]+)(?P<dirty>-dirty)?$")

# The describe rule the build's version hook uses: the latest release tag,
# ignoring pre-release tags such as ``v1.0-rc1``.
_DESCRIBE_ARGS = ("describe", "--dirty", "--tags", "--long", "--match", "v[0-9]*.[0-9]*", "--exclude", "v*-*")


def version_from_describe(text: str) -> str | None:
    """Return the version ``git describe`` output names, or ``None`` if it names none.

    On a clean release commit the version is the release itself. Past it, the
    next patch release is in development: ``v0.3.3-122-gf8db77f7`` is
    ``0.3.4.dev122+gf8db77f7``. Uncommitted changes add ``.dirty`` to the
    local part, so a clean release is never claimed for edited code.
    """

    match = _DESCRIBE.match(text.strip())
    if match is None:
        return None
    release = match["release"]
    distance = int(match["distance"])
    dirty = match["dirty"] is not None
    if distance == 0 and not dirty:
        return release
    parts = release.split(".")
    parts[-1] = str(int(parts[-1]) + 1)
    local = f"g{match['commit']}" + (".dirty" if dirty else "")
    return f"{'.'.join(parts)}.dev{distance}+{local}"


def source_checkout(package_root: Path) -> Path | None:
    """Return the checkout whose ``src`` directory holds the package, if there is one.

    ``package_root`` is the directory the package was imported from. Only a
    ``src`` directory directly inside a Git checkout counts: a package
    installed into an environment that happens to sit inside a checkout is a
    build and keeps its built version.
    """

    if package_root.name != "src":
        return None
    checkout = package_root.parent
    return checkout if (checkout / ".git").exists() else None


def checkout_version(checkout: Path) -> str | None:
    """Return the version of ``checkout`` from ``git describe``, or ``None`` if Git cannot name one."""

    environment = {key: value for key, value in os.environ.items() if key not in ("GIT_DIR", "GIT_WORK_TREE")}
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout), *_DESCRIBE_ARGS],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return version_from_describe(completed.stdout)
