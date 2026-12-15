"""Save-blocker routing from review rows into workflow selection state."""

from __future__ import annotations

from ciliascope_napari.shell.registry import sub_section_for_workflow_tab

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ciliascope_napari.shared.layers.layer_writes import set_selected_label
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab
from ciliascope_napari.shared.ports.save_blockers import BlockerEntry

_OffenderTarget = Literal["cilium", "nucleus"]
_Offender = tuple[_OffenderTarget, int]


@dataclass(frozen=True)
class SaveBlockerRoutingPorts:
    """Explicit shell ports used by Save blocker row activation."""

    workflow_tab_indices: Mapping[str, int]
    workflow_tab_label: Callable[[WorkflowTab], str | None]
    set_workflow_tab_index: Callable[[int], None]
    get_cilium_layer: Callable[[], object | None]
    get_nucleus_layer: Callable[[], object | None]
    replace_selection: Callable[..., None]
    set_active_layer: Callable[[object], None]
    set_camera_center: Callable[[tuple[float, float]], None]
    refresh_link_selection_state: Callable[[], None]
    open_sub_section: Callable[[str], None] | None = None
    """Opens a section hosted inside the activated tab (links, basal, save, details)."""


class SaveBlockerRoutingCoordinator:
    """Route typed Save blockers without reaching back into the root widget."""

    def __init__(self, ports: SaveBlockerRoutingPorts) -> None:
        self._ports = ports

    def activate_workflow_tab(self, tab: WorkflowTab) -> None:
        label = self.workflow_tab_label(tab)
        if label is None:
            return
        index = self._ports.workflow_tab_indices.get(label)
        if index is not None:
            self._ports.set_workflow_tab_index(index)
        sub_section = sub_section_for_workflow_tab(tab.name)
        if sub_section is not None and self._ports.open_sub_section is not None:
            self._ports.open_sub_section(sub_section)

    def activate_blocker_entry(self, entry: BlockerEntry) -> None:
        self.activate_workflow_tab(entry.target_tab)
        offender = offender_of_blocker_entry(entry)
        if offender is None:
            return
        target, instance_id = offender
        if target == "cilium":
            self.select_and_center_cilium(instance_id)
        elif target == "nucleus":
            self.select_and_center_nucleus(instance_id)

    def can_activate_workflow_tab(self, tab: WorkflowTab) -> bool:
        label = self.workflow_tab_label(tab)
        return label in self._ports.workflow_tab_indices if label is not None else False

    def workflow_tab_label(self, tab: WorkflowTab) -> str | None:
        return self._ports.workflow_tab_label(tab)

    def select_and_center_cilium(self, cilium_id: int) -> None:
        layer = self._ports.get_cilium_layer()
        if layer is None:
            return
        location = _locate_instance(layer, cilium_id)
        if location is None:
            return
        seed_yx, center_yx = location
        cilium_id = int(cilium_id)
        self._ports.replace_selection(
            "cilium",
            (cilium_id,),
            seed_yx_by_id={cilium_id: seed_yx},
            active_instance_id=cilium_id,
            active_annotate_target="cilium",
        )
        self._ports.set_active_layer(layer)
        set_selected_label(layer, cilium_id)
        nucleus_layer = self._ports.get_nucleus_layer()
        if nucleus_layer is not None:
            set_selected_label(nucleus_layer, 0)
        self._ports.set_camera_center(center_yx)
        self._ports.refresh_link_selection_state()

    def select_and_center_nucleus(self, nucleus_id: int) -> None:
        layer = self._ports.get_nucleus_layer()
        if layer is None:
            return
        location = _locate_instance(layer, nucleus_id)
        if location is None:
            return
        seed_yx, center_yx = location
        nucleus_id = int(nucleus_id)
        self._ports.replace_selection(
            "nucleus",
            (nucleus_id,),
            seed_yx_by_id={nucleus_id: seed_yx},
            active_instance_id=nucleus_id,
            active_annotate_target="nucleus",
        )
        self._ports.set_active_layer(layer)
        set_selected_label(layer, nucleus_id)
        cilium_layer = self._ports.get_cilium_layer()
        if cilium_layer is not None:
            set_selected_label(cilium_layer, 0)
        self._ports.set_camera_center(center_yx)
        self._ports.refresh_link_selection_state()


def offender_of_blocker_entry(entry: BlockerEntry) -> _Offender | None:
    """The cilium or nucleus a blocker entry is about, or ``None`` for neither.

    A cilium id wins when an entry carries both; ids below 1 are background
    and name nothing.
    """

    for target, instance_id in (("cilium", entry.cilium_id), ("nucleus", entry.nucleus_id)):
        if instance_id is not None and int(instance_id) > 0:
            return target, int(instance_id)
    return None


def _locate_instance(
    layer: object,
    instance_id: int,
) -> tuple[tuple[int, int], tuple[float, float]] | None:
    data = np.asarray(getattr(layer, "data"))
    rows, cols = np.where(data == int(instance_id))
    if rows.size == 0:
        return None
    seed_yx = (int(rows[0]), int(cols[0]))
    center_yx = (
        float((rows.min() + rows.max()) / 2.0),
        float((cols.min() + cols.max()) / 2.0),
    )
    return seed_yx, center_yx
