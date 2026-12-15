"""Resolve which release bundle asset matches the machine running the updater.

The bundle zips are named ``ciliascope-<tag>-<platform>.zip`` with the same
platform labels the release script writes: ``darwin-arm64`` and
``windows-amd64``. Unsupported systems get a clear message rather than a glob
that would never match.
"""
from __future__ import annotations

import platform
import sys

from ciliascope.distribution.update.release_check import UpdateRefused

# The names a person knows their operating system by, keyed by Python's
# ``sys.platform`` value.
_SYSTEM_NAMES = {"win32": "Windows", "darwin": "macOS", "linux": "Linux"}

def bundle_asset_glob() -> str:
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        if machine in ("arm64", "aarch64"):
            return "ciliascope-*-darwin-arm64.zip"
        raise UpdateRefused(
            "Intel Macs are not supported by CiliaSCOPE releases; the CiliaSCOPE "
            "bundle is built for Apple Silicon (arm64) only."
        )
    if sys.platform == "win32":
        if machine in ("amd64", "x86_64"):
            return "ciliascope-*-windows-amd64.zip"
    system = _SYSTEM_NAMES.get(sys.platform, platform.system() or "this system")
    raise UpdateRefused(
        f"No CiliaSCOPE release bundle is published for this machine "
        f"({system} on {platform.machine() or 'an unnamed processor'}); releases are "
        "built for Apple Silicon macOS and x86-64 Windows."
    )


__all__ = ["bundle_asset_glob"]
