"""Persistent banner for same-target shared-pixel overlap."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ciliascope.name_lists import some_names
from ciliascope_napari.shared.overlays.object_overlap.controller import ObjectOverlapController
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    TargetSpec,
    cilium_target_spec,
    nucleus_target_spec,
)


class OverlapBannerManager:
    """Keep a target-scoped overlap warning banner synchronized with state."""

    def __init__(self, *, banner: Any, state: Any) -> None:
        self._banner = banner
        self._state = state
        self._edit_open: Callable[[], bool] = lambda: False
        self._controllers: dict[str, ObjectOverlapController] = {
            "nucleus": ObjectOverlapController(nucleus_target_spec()),
            "cilium": ObjectOverlapController(cilium_target_spec()),
        }

    def set_edit_open_probe(self, probe: Callable[[], bool]) -> None:
        """Say how to tell whether a mask edit is open.

        Merge is not offered while an edit is open, so the banner's remedy
        then names Save before Merge.
        """

        self._edit_open = probe

    def refresh(self) -> None:
        target = getattr(self._state, "active_annotate_target", None)
        controller = self._controller_for_target(target)
        if controller is None:
            self._hide()
            return

        object_masks = controller.object_masks(self._state)
        sharing = sorted(controller.instances_sharing_pixels(object_masks))
        if not sharing:
            self._hide()
            return

        self._banner.setText(
            _message_for_overlap(
                controller.spec,
                sharing,
                self._state,
                edit_open=bool(self._edit_open()),
            )
        )
        self._banner.setVisible(True)

    def clear(self) -> None:
        self._hide()

    def _hide(self) -> None:
        self._banner.setText("")
        self._banner.setVisible(False)

    def _controller_for_target(
        self, target: object
    ) -> ObjectOverlapController | None:
        if target is not None:
            return self._controllers.get(str(target))
        for controller in self._controllers.values():
            if controller.instances_sharing_pixels(controller.object_masks(self._state)):
                return controller
        return None


def _message_for_overlap(
    spec: TargetSpec, sharing: list[int], state: Any, *, edit_open: bool = False
) -> str:
    """Name the objects that share pixels and say how to resolve it.

    The banner shows only while an overlap exists, so the way out is
    said here rather than ahead of time: erase the stray pixels, or
    merge the objects when they are really one. Merge is not offered
    while a mask edit is open, so the remedy then says to Save first.
    """

    noun = _singular(spec.banner_noun)
    if edit_open:
        remedy = (
            f"Erase the shared pixels, or Save, then select both and Merge "
            f"them if they are one {noun}."
        )
    else:
        remedy = (
            f"Erase the pixels that belong to only one of them, or select both "
            f"and Merge them if they are one {noun}."
        )
    selected_ids = {
        int(value)
        for value in (getattr(state, "selected_ids", ()) or ())
        if int(value) in set(sharing)
    }
    if len(selected_ids) == 1 and len(sharing) > 1:
        selected_id = next(iter(selected_ids))
        others = [object_id for object_id in sharing if object_id != selected_id]
        return (
            f"{noun.capitalize()} {selected_id} shares pixels with "
            f"{_noun_phrase(spec.banner_noun, others)}. {remedy}"
        )
    plural = _plural(spec.banner_noun)
    return f"{plural.capitalize()} {some_names(sharing)} share pixels. {remedy}"


def _noun_phrase(noun: str, object_ids: list[int]) -> str:
    label = _singular(noun) if len(object_ids) == 1 else _plural(noun)
    return f"{label} {some_names(object_ids)}"


def _singular(noun: str) -> str:
    return str(noun)


def _plural(noun: str) -> str:
    if noun == "nucleus":
        return "nuclei"
    if noun == "cilium":
        return "cilia"
    return f"{noun}s"
