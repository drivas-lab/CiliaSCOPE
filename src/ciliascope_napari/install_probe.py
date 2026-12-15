"""Verify that an installed CiliaSCOPE runtime can open its Workbench dock.

Checks the napari manifest and the bundled model profiles, then opens and
closes the dock offline.
"""

from __future__ import annotations

import gc
import os
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ciliascope.distribution.release.bundle_provenance import (
    RELEASE_CILIUM_PROFILE_IDS,
    RELEASE_NUCLEUS_PROFILE_IDS,
)

# Discovery must offer every profile the release declares, read from the model
# packs in the install's models/ folder and checked against its
# bundle-provenance.yaml (extras are allowed here; the bundle-provenance check
# pins the exact sets at cut time from the same constants).
_REQUIRED_CILIUM_PROFILE_IDS = RELEASE_CILIUM_PROFILE_IDS
_REQUIRED_NUCLEUS_PROFILE_IDS = RELEASE_NUCLEUS_PROFILE_IDS
_DISABLE_UPDATE_CHECK_ENV = "CILIASCOPE_DISABLE_UPDATE_CHECK"


@contextmanager
def _offline_widget_probe():
    """Keep installed-runtime verification independent of release-network state."""

    previous = os.environ.get(_DISABLE_UPDATE_CHECK_ENV)
    os.environ[_DISABLE_UPDATE_CHECK_ENV] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_DISABLE_UPDATE_CHECK_ENV, None)
        else:
            os.environ[_DISABLE_UPDATE_CHECK_ENV] = previous


def _verify_plugin_registration() -> bool:
    try:
        from npe2 import PluginManager
    except ImportError as error:
        print(f"FAIL: napari manifest discovery is unavailable: {error}", file=sys.stderr)
        return False
    manager = PluginManager.instance()
    manager.discover()
    manifests = {manifest.name for manifest in manager.iter_manifests()}
    if "ciliascope" not in manifests:
        print(
            "FAIL: ciliascope napari manifest is not registered; "
            f"registered manifests: {sorted(manifests)}",
            file=sys.stderr,
        )
        return False
    manifest = manager.get_manifest("ciliascope")
    widget_names = {
        widget.display_name for widget in manifest.contributions.widgets or ()
    }
    required = {"CiliaSCOPE Workbench"}
    if widget_names != required:
        print(
            "FAIL: ciliascope napari manifest does not register the single Workbench widget; "
            f"found: {sorted(widget_names)}",
            file=sys.stderr,
        )
        return False
    print("OK: napari manifest registers the CiliaSCOPE Workbench widget")
    return True


def _verify_profiles(
    kind: str,
    discovery: tuple[Sequence[Any], Sequence[str]],
    required: frozenset[str],
    *,
    ok_message: str,
) -> bool:
    """Check one kind of installed model profile against the release set.

    Fails on any integrity error from discovery, on a required profile that
    is missing, and on a required profile whose runner reports it cannot run.
    """

    profiles, errors = discovery
    if errors:
        print(f"FAIL: {kind} profile discovery reported integrity errors:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return False
    discovered = {profile.profile_id for profile in profiles}
    missing = sorted(required - discovered)
    if missing:
        print(
            f"FAIL: installed {kind} model profiles are incomplete; "
            f"missing={missing}",
            file=sys.stderr,
        )
        return False
    unavailable = {
        profile.profile_id: tuple(getattr(profile, "unavailable_reasons", ()))
        for profile in profiles
        if profile.profile_id in required
        and getattr(profile, "unavailable_reasons", ())
    }
    if unavailable:
        print(
            f"FAIL: {kind} profile runner check: "
            f"{unavailable}",
            file=sys.stderr,
        )
        return False
    print(ok_message.format(discovered=sorted(discovered), required=sorted(required)))
    return True


def _verify_cilium_profiles() -> bool:
    from ciliascope.inference.profiles.artifact_registry import (
        discover_available_cilium_profiles,
    )

    return _verify_profiles(
        "cilium",
        discover_available_cilium_profiles(verify_hashes=True),
        _REQUIRED_CILIUM_PROFILE_IDS,
        ok_message="OK: cilium profiles discovered: {discovered}",
    )


def _verify_nucleus_profiles() -> bool:
    from ciliascope.inference.profiles.model_profile_store import ModelProfileStore

    return _verify_profiles(
        "nucleus",
        ModelProfileStore(verify_hashes=True).discover("nucleus"),
        _REQUIRED_NUCLEUS_PROFILE_IDS,
        ok_message="OK: required nucleus profile discovered: {required}",
    )


def _drain_qt_destruction() -> None:
    from qtpy.QtCore import QCoreApplication, QEvent

    deferred_delete = getattr(QEvent, "Type", QEvent).DeferredDelete
    QCoreApplication.sendPostedEvents(None, deferred_delete)
    QCoreApplication.processEvents()
    gc.collect()
    QCoreApplication.sendPostedEvents(None, deferred_delete)
    QCoreApplication.processEvents()


def _exercise_widget_lifecycle(workspace: Path) -> None:
    """Open and deterministically destroy the one registered Workbench dock."""

    # Imported here rather than at module scope so the fast rejection paths
    # (manifest registration and profile checks) can run
    # without paying the napari import cost. On a cold shared filesystem that
    # eager import pushed the probe past its rejection-path timeout.
    import napari

    from ciliascope_napari.shell.dock import CiliaScopeWidget

    with _offline_widget_probe():
        viewer = napari.Viewer(show=False)
        widgets = []
        try:
            widgets.append(CiliaScopeWidget(viewer, workspace_root=workspace))
        finally:
            while widgets:
                widget = widgets.pop()
                widget.close()
                del widget
            _drain_qt_destruction()
            viewer.close()
            viewer = None
            _drain_qt_destruction()


def main() -> int:
    """Run every check and return a process exit code (0 when all pass)."""

    if not _verify_plugin_registration():
        return 2
    if not _verify_cilium_profiles():
        return 3
    if not _verify_nucleus_profiles():
        return 4

    try:
        with TemporaryDirectory(prefix="ciliascope-probe-") as directory:
            _exercise_widget_lifecycle(Path(directory))
    except Exception as error:
        print(f"FAIL: CiliaSCOPE runtime probe failed: {error}", file=sys.stderr)
        return 5

    print("OK: CiliaSCOPE runtime widgets loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
