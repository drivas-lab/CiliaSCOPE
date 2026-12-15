"""Construction helpers for the Annotate tool palette."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from ciliascope_napari.surfaces.annotate.widgets import ToolOptionsPane
from ciliascope_napari.shared.overlays.object_projection_ui import (
    NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON,
    active_nucleus_projection_is_read_only,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.annotate.palette.brush_options_pane import BrushOptionPane
from ciliascope_napari.surfaces.annotate.palette.tool_palette import ToolHandler, ToolPalette


@dataclass(frozen=True)
class ToolPaletteComposition:
    palette: ToolPalette
    panes: dict[str, ToolOptionsPane]
    tool_hooks_by_name: dict[str, Callable[[], None]]
    target_tool_handlers: dict[str, tuple[ToolHandler, ...]]
    add_tool_handlers_by_target: dict[str, tuple[ToolHandler, ...]]
    selection_tool_handlers_by_target: dict[str, tuple[ToolHandler, ...]]
    brush_options_pane: BrushOptionPane


def build_tool_palette_composition(
    *,
    state: AnnotationState,
    theme_broker: Any,
    parent: Any,
    smart_add_section: Any,
    instance_edit_section: Any,
    closed_contour_section: Any,
    cilium_trace_section: Any,
    target_layer_for: Callable[[str], Any],
    object_edit_active: Callable[[], bool],
    edit_session_active: Callable[[], bool],
    runner_configured_for_target: Callable[[str], bool],
    click_add_refusal_for_target: Callable[[str], str | None],
    activate_smart_add: Callable[[ToolOptionsPane], None],
    activate_instance_edit: Callable[[ToolOptionsPane, str], None],
    activate_livewire_outline: Callable[[ToolOptionsPane], None],
    activate_closed_contour: Callable[[], None],
    activate_cilium_trace: Callable[[], None],
    on_tool_requested: Callable[[str], None],
) -> ToolPaletteComposition:
    panes, brush_options_pane = create_tool_panes(
        smart_add_section=smart_add_section,
        instance_edit_section=instance_edit_section,
        closed_contour_section=closed_contour_section,
        cilium_trace_section=cilium_trace_section,
    )
    target_handlers, tool_hooks = create_tool_handlers(
        panes=panes,
        target_layer_for=target_layer_for,
        object_edit_active=object_edit_active,
        edit_session_active=edit_session_active,
        runner_configured_for_target=runner_configured_for_target,
        click_add_refusal_for_target=click_add_refusal_for_target,
        activate_smart_add=activate_smart_add,
        activate_instance_edit=activate_instance_edit,
        activate_livewire_outline=activate_livewire_outline,
        activate_closed_contour=activate_closed_contour,
        activate_cilium_trace=activate_cilium_trace,
    )
    add_handlers = {
        "cilium": handlers_from_handlers_in_order(
            handlers=target_handlers["cilium"],
            names=("Click-add", "Brush", "Trace mask"),
            group="Add",
        ),
        "nucleus": handlers_from_handlers_in_order(
            handlers=target_handlers["nucleus"],
            names=("Click-add", "Brush", "Closed contour"),
            group="Add",
        ),
    }
    selection_handlers = {
        target: tuple(
            handler
            for handler in handlers
            if handler.name in {
                "Merge",
                "Split",
                "Delete",
                "Brush",
                "Erase",
                "Fill",
            }
        )
        for target, handlers in target_handlers.items()
    }

    palette = ToolPalette(
        target_handlers["cilium"],
        state=state,
        theme_broker=theme_broker,
        parent=parent,
    )
    palette.tool_requested.connect(on_tool_requested)
    return ToolPaletteComposition(
        palette=palette,
        panes=panes,
        tool_hooks_by_name=tool_hooks,
        target_tool_handlers=target_handlers,
        add_tool_handlers_by_target=add_handlers,
        selection_tool_handlers_by_target=selection_handlers,
        brush_options_pane=brush_options_pane,
    )


def handlers_from_handlers_in_order(
    *,
    handlers: tuple[ToolHandler, ...],
    names: tuple[str, ...],
    group: str | None = None,
) -> tuple[ToolHandler, ...]:
    by_name = {handler.name: handler for handler in handlers}
    return tuple(
        (
            replace(by_name[name], group=group)
            if group is not None
            else by_name[name]
        )
        for name in names
        if name in by_name
    )


def create_tool_panes(
    *,
    smart_add_section: Any,
    instance_edit_section: Any,
    closed_contour_section: Any,
    cilium_trace_section: Any,
) -> tuple[dict[str, ToolOptionsPane], BrushOptionPane]:
    # What to do on the canvas with a tool armed is read on its tile's
    # tooltip; a pane holds only the tool's settings and results.
    smart_add_pane = ToolOptionsPane()
    merge_pane = ToolOptionsPane()
    split_pane = ToolOptionsPane()
    delete_pane = ToolOptionsPane()
    outline_pane = ToolOptionsPane()
    closed_contour_pane = ToolOptionsPane()
    cilium_trace_pane = ToolOptionsPane()
    brush_erase_pane = ToolOptionsPane()
    brush_options_pane = BrushOptionPane(parent=brush_erase_pane)
    brush_erase_pane.host(brush_options_pane)
    fill_pane = ToolOptionsPane()
    smart_add_pane.host(smart_add_section)
    merge_pane.host(instance_edit_section)
    closed_contour_pane.host(closed_contour_section)
    cilium_trace_pane.host(cilium_trace_section)
    return (
        {
            "Click-add": smart_add_pane,
            "Merge": merge_pane,
            "Split": split_pane,
            "Delete": delete_pane,
            "Outline": outline_pane,
            "Closed contour": closed_contour_pane,
            "Trace mask": cilium_trace_pane,
            "Brush": brush_erase_pane,
            "Erase": brush_erase_pane,
            "Fill": fill_pane,
        },
        brush_options_pane,
    )


CLICK_ADD_NO_RUNNER_REASON = "Choose a model on Find objects to use Click."


def create_tool_handlers(
    *,
    panes: dict[str, ToolOptionsPane],
    target_layer_for: Callable[[str], Any],
    object_edit_active: Callable[[], bool],
    edit_session_active: Callable[[], bool],
    runner_configured_for_target: Callable[[str], bool],
    click_add_refusal_for_target: Callable[[str], str | None],
    activate_smart_add: Callable[[ToolOptionsPane], None],
    activate_instance_edit: Callable[[ToolOptionsPane, str], None],
    activate_livewire_outline: Callable[[ToolOptionsPane], None],
    activate_closed_contour: Callable[[], None],
    activate_cilium_trace: Callable[[], None],
) -> tuple[dict[str, tuple[ToolHandler, ...]], dict[str, Callable[[], None]]]:
    def _has_prediction_for_target(state: AnnotationState, target: str) -> bool:
        if target == "nucleus":
            return state.prediction.predicted_nucleus_mask is not None
        if target == "cilium":
            return state.prediction.predicted_cilium_mask is not None
        return False

    def _smart_add_enabled(state: AnnotationState) -> bool:
        target = getattr(state, "active_annotate_target", None)
        if active_nucleus_projection_is_read_only(state):
            return False
        if target not in {"cilium", "nucleus"}:
            return False
        if target_layer_for(target) is None:
            return False
        return _has_prediction_for_target(state, target) or runner_configured_for_target(
            target
        )

    def _smart_add_disabled_reason(state: AnnotationState) -> str:
        target = getattr(state, "active_annotate_target", None)
        if active_nucleus_projection_is_read_only(state) and not object_edit_active():
            return NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON
        if target in {"cilium", "nucleus"} and target_layer_for(target) is not None:
            if not _has_prediction_for_target(
                state, target
            ) and not runner_configured_for_target(target):
                # A chosen model Click cannot run says why; otherwise the
                # tile asks for a model.
                return click_add_refusal_for_target(target) or CLICK_ADD_NO_RUNNER_REASON
        if target in {"cilium", "nucleus"}:
            # The target is picked but its mask could not be made: no image
            # is open to make it for.
            return "Open an image to use Click."
        return "Pick Nucleus or Cilium above to use Click."

    def _merge_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state):
            return False
        return len(state.selected_ids) >= 2

    def _split_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state):
            return False
        return len(state.selected_ids) == 1

    def _delete_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state):
            return False
        return len(state.selected_ids) >= 1

    def _closed_target_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state):
            return (
                getattr(state, "active_annotate_target", None) == "nucleus"
                and object_edit_active()
            )
        return (
            getattr(state, "active_annotate_target", None) == "nucleus"
            and target_layer_for("nucleus") is not None
        )

    def _cilium_target_enabled(state: AnnotationState) -> bool:
        return (
            getattr(state, "active_annotate_target", None) == "cilium"
            and target_layer_for("cilium") is not None
            and edit_session_active()
        )

    def _brush_or_erase_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state) and not object_edit_active():
            return False
        return (
            edit_session_active()
            or object_edit_active()
            or len(tuple(getattr(state, "selected_ids", ()) or ())) == 1
        )

    def _fill_enabled(state: AnnotationState) -> bool:
        if active_nucleus_projection_is_read_only(state):
            return False
        return (
            edit_session_active()
            and getattr(state, "active_annotate_target", None) == "cilium"
        )

    def _projection_read_only_or(reason: str):
        def disabled_reason(state: AnnotationState) -> str:
            if active_nucleus_projection_is_read_only(state) and not object_edit_active():
                return NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON
            return reason

        return disabled_reason

    smart_add_handler = ToolHandler(
        label="Click-add",
        name="Click-add",
        shortcut="A",
        options_pane=panes["Click-add"],
        enabled_when=_smart_add_enabled,
        disabled_reason=_smart_add_disabled_reason,
        group="Add",
        description="Click an object for the model to outline.",
    )
    merge_handler = ToolHandler(
        label="Merge",
        name="Merge",
        shortcut="M",
        options_pane=panes["Merge"],
        enabled_when=_merge_enabled,
        disabled_reason=_projection_read_only_or("Select two or more objects."),
        group="Select-and-mutate",
    )
    split_handler = ToolHandler(
        label="Split",
        name="Split",
        shortcut="Shift+M",
        options_pane=panes["Split"],
        enabled_when=_split_enabled,
        disabled_reason=_projection_read_only_or("Select one object."),
        group="Select-and-mutate",
    )
    delete_handler = ToolHandler(
        label="Delete",
        name="Delete",
        shortcut="Del",
        options_pane=panes["Delete"],
        enabled_when=_delete_enabled,
        disabled_reason=_projection_read_only_or("Select an object."),
        group="Select-and-mutate",
    )
    closed_contour_handler = ToolHandler(
        label="Fit to points",
        name="Closed contour",
        shortcut="C",
        options_pane=panes["Closed contour"],
        enabled_when=_closed_target_enabled,
        disabled_reason=_projection_read_only_or("Pick Nucleus to fit points."),
        group="Add",
        description="Click points around the nucleus; an outline is fitted through them.",
    )
    cilium_trace_handler = ToolHandler(
        label="Trace mask",
        name="Trace mask",
        shortcut="T",
        options_pane=panes["Trace mask"],
        enabled_when=_cilium_target_enabled,
        disabled_reason=_projection_read_only_or("Pick Cilium and press Add new to trace."),
        group="Add",
        description="Click along the cilium, base to tip.",
    )
    brush_handler = ToolHandler(
        label="Brush",
        name="Brush",
        shortcut="B",
        options_pane=panes["Brush"],
        enabled_when=_brush_or_erase_enabled,
        disabled_reason=_projection_read_only_or("Select one object, or press Add new, to paint."),
        group="Edit",
        is_cancellable_tool=False,
        description="Drag on the image to paint.",
    )
    erase_handler = ToolHandler(
        label="Erase",
        name="Erase",
        shortcut="E",
        options_pane=panes["Erase"],
        enabled_when=_brush_or_erase_enabled,
        disabled_reason=_projection_read_only_or("Select one object, or press Add new, to erase."),
        group="Edit",
        is_cancellable_tool=False,
        description="Drag on the image to erase.",
    )
    fill_handler = ToolHandler(
        label="Fill",
        name="Fill",
        shortcut="L",
        options_pane=panes["Fill"],
        enabled_when=_fill_enabled,
        disabled_reason=_projection_read_only_or("Fill works on cilia."),
        group="Edit",
        is_cancellable_tool=False,
    )

    tool_hooks: dict[str, Callable[[], None]] = {
        "Click-add": lambda: activate_smart_add(panes["Click-add"]),
        "Merge": lambda: activate_instance_edit(panes["Merge"], "merge"),
        "Split": lambda: activate_instance_edit(panes["Split"], "split"),
        "Outline": lambda: activate_livewire_outline(panes["Outline"]),
        "Closed contour": activate_closed_contour,
        "Trace mask": activate_cilium_trace,
    }
    return (
        {
            "cilium": (
                smart_add_handler,
                merge_handler,
                split_handler,
                delete_handler,
                brush_handler,
                cilium_trace_handler,
                erase_handler,
                fill_handler,
            ),
            "nucleus": (
                smart_add_handler,
                merge_handler,
                split_handler,
                delete_handler,
                closed_contour_handler,
                # A nucleus stroke is closed and its inside filled when it
                # is released, which the tile's tooltip says.
                replace(brush_handler, description="Drag on the image to paint; strokes are filled in."),
                erase_handler,
            ),
        },
        tool_hooks,
    )
