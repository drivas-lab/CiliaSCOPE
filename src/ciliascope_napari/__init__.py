"""CiliaSCOPE napari plugin: the dock UI over the headless ``ciliascope`` core.

``shell/`` assembles the dock; ``shell/dock.py`` defines ``CiliaScopeWidget``,
the widget napari opens through ``napari.yaml``. ``surfaces/`` holds one
package per workflow tab, and ``shared/`` holds the widgets, layer adapters
and ports that the shell and the tabs both use. Importing the package opens
the session log, registers the base-endpoint parent-link inference kind, and
wires the mask-outline overlay into napari's overlay registry.
"""

import os as _os

from ciliascope import __version__

from .shared.debug.session_log import (
    enable_memory_snapshots as _enable_memory_snapshots,
    get_session_logger as _get_session_logger,
    install_excepthook as _install_excepthook,
)

_get_session_logger().info("plugin-import begin")
_install_excepthook()
if _os.environ.get("CILIASCOPE_MEMORY_SNAPSHOTS") == "1":
    _enable_memory_snapshots()
    _get_session_logger().info("memory-snapshots enabled threshold-mb=50")

from ciliascope_napari.surfaces.annotate.link.inference_kinds.base_endpoint import ensure_registered as _ensure_base_endpoint

_ensure_base_endpoint()
_get_session_logger().info("plugin-import after inference-kind base_endpoint")


def _register_mask_outline_overlay() -> None:
    """Wire ``MaskOutlineOverlay`` into napari's per-layer overlay system.

    napari's plugin manager imports this module during widget
    construction (npe2 path) or before the first viewer instantiation
    (CLI ``--plugin`` path). In both cases the registry write lands
    before any layer is added to a viewer, so the create-time lookup
    in ``napari._vispy.utils.visual`` picks up the mapping. No re-walk
    of pre-existing viewers is performed; a REPL that constructs a
    viewer before importing this package is not on the documented
    plugin invocation path.

    The registration is a no-op when napari is not importable. Non-Qt
    helper imports load this package as part of their chain but must not pull
    napari into the process; there is no overlay registry to write into in
    that environment.
    """

    try:
        from napari._vispy.utils.visual import overlay_to_visual
    except ModuleNotFoundError as exc:
        if exc.name in (None, "napari"):
            _get_session_logger().info("plugin-import overlay-skipped napari-missing")
            return
        raise

    from ciliascope_napari.shared.overlays.mask_outline_overlay import MaskOutlineOverlay
    from ciliascope_napari.shared.overlays.vispy_mask_outline_overlay import (
        VispyMaskOutlineOverlay,
    )

    if MaskOutlineOverlay in overlay_to_visual:
        _get_session_logger().info("plugin-import overlay-already-registered")
        return
    overlay_to_visual[MaskOutlineOverlay] = VispyMaskOutlineOverlay
    _get_session_logger().info("plugin-import end overlay-registered")


_register_mask_outline_overlay()


def __getattr__(name: str):
    if name == "CiliaScopeWidget":
        from ciliascope_napari.shell.dock import CiliaScopeWidget

        return CiliaScopeWidget
    raise AttributeError(name)


__all__ = ["CiliaScopeWidget", "__version__"]
