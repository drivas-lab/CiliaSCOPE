"""CiliaSCOPE: primary cilia and cell nucleus analysis for 2D microscopy."""

from pathlib import Path as _Path

from ciliascope._checkout_version import checkout_version as _checkout_version
from ciliascope._checkout_version import source_checkout as _source_checkout
from ciliascope._install_consistency import warn_if_shadowed_install as _warn

_checkout = _source_checkout(_Path(__file__).resolve().parent.parent)
if _checkout is not None:
    # Imported from a checkout's source: a generated _version.py names the
    # commit the checkout was installed at, not the code that is running.
    provenance_version: str | None = _checkout_version(_checkout)
    __version__ = provenance_version or "0.0.0+unreleased"
else:
    try:
        from ciliascope._version import __version__
    except ModuleNotFoundError:
        # A build with no generated _version.py. The display string keeps the
        # version label readable; it names no build.
        __version__ = "0.0.0+unreleased"
        provenance_version = None
    else:
        provenance_version = __version__
"""The version a record may cite as the code that produced it.

Imported from a Git checkout's ``src`` directory, the version ``git describe``
gives that checkout when the package is imported, with ``.dirty`` for
uncommitted changes, and ``None`` if Git cannot name one. Otherwise the
build's generated version, and ``None`` when none was generated. A written
record therefore says that no version is known rather than citing the display
placeholder or the version of an earlier install.
"""

_warn()
del _warn, _checkout, _checkout_version, _source_checkout, _Path

__all__ = ["__version__", "provenance_version"]
