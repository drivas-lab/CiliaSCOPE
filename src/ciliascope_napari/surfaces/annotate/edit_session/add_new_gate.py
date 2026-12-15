"""Single source of truth for whether Add-new is currently blocked.

The Masks tab decides in two places whether an annotator may start a new
instance: the Add-new button's enabled state and the entry guard that runs when
the button (or its keybinding) fires. When those two reads disagree, the button
looks live but the click does nothing: the dead-button class of bug. This
predicate is the one read both consult so they cannot drift apart.
"""

from __future__ import annotations

from typing import Any, Callable

from ciliascope_napari.shared.overlays.object_projection_ui import (
    active_nucleus_projection_is_read_only,
)
from ciliascope_napari.surfaces.annotate.instance_ops.nucleus_object_editor import (
    NEW_NUCLEUS_OBJECT_DISABLED_REASON,
)

NO_TARGET_ADD_BLOCKER = "Pick Nucleus or Cilium above first."


def add_new_blocker(
    state: Any, target_layer_for: Callable[[str], Any]
) -> str | None:
    """Return why Add-new is blocked, or ``None`` when it may proceed.

    The returned string doubles as the disabled-button tooltip and the
    transient status surfaced when an entry is declined, so both surfaces speak
    the same reason.
    """

    target = getattr(state, "active_annotate_target", None)
    if target not in {"cilium", "nucleus"}:
        return NO_TARGET_ADD_BLOCKER
    if target == "nucleus" and active_nucleus_projection_is_read_only(state):
        return NEW_NUCLEUS_OBJECT_DISABLED_REASON
    if target_layer_for(target) is None:
        return NO_TARGET_ADD_BLOCKER
    return None
