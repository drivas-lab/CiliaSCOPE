"""Selection-highlight contour overlay for the cilium and nucleus masks.

A napari Labels layer's ``selected_label`` attribute routes brush
operations but does not change how the selected instance is painted
on the canvas. Without an extra visual signal, an annotator who
clicks a cilium to begin a parent-link gesture cannot tell from the
canvas which instance they have selected.

The manager attaches a ``MaskOutlineOverlay`` in ``selection_animated``
mode to the active target's mask layer, tracing the boundary of every
selected instance as a stroke whose dashes alternate dark and light along
arclength. The alternation means at least one half of the stroke is
high-contrast against any underlying pixel, whatever channel-to-LUT
mapping the annotator chose, and the dash motion carries the attention
cue.

``state.selected_ids`` is the single source of truth for which instances
have been deliberately selected. Code paths that highlight an instance
(the click-to-select callback, the parent-review autocenter) write
``state.selected_ids`` and keep the mask layer's ``selected_label`` in
sync for downstream brush and next-id consumers. When no target is
chosen in Masks, the manager uses ``state.selected_ids`` plus the synced
``selected_label`` when available, then falls back to whichever mask
contains those ids. A non-zero ``selected_label`` alone is never treated
as a selection, because napari initialises it to ``1`` for a freshly
added Labels layer. The contour carries no annotation data and is not
exported; it is derived state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from qtpy.QtCore import QTimer

from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.mask_events import MaskLayerEventSubscription
from ciliascope_napari.shared.layers.layer_identity import layer_still_present
from ciliascope_napari.shared.layers.layer_writes import set_active_layer

OVERLAY_NAME = "CiliaSCOPE selection outline (not saved)"
_SELECTION_OUTLINE_KEY = "mask_outline_selection"
_EDIT_HALO_KEY = "mask_outline_edit"


_TRACKED_EVENTS = ("selected_label", "data")

_CILIUM_TARGET = "cilium"
_NUCLEUS_TARGET = "nucleus"


def _overlay_models_for_layer(layer: Any):
    raw_layer = getattr(layer, "__wrapped__", layer)
    return getattr(raw_layer, "_overlays", None)


@dataclass(frozen=True)
class _SelectionGeometrySource:
    active_target: str
    anchor_layer: Any
    geometry_kind: str


class SelectionOverlayManager:
    """Maintain the contour overlay for the active target's selection.

    ``bind`` reads the current cilium and nucleus mask layers from
    state and (re)connects event listeners on both, since either layer can
    fire the events that trigger an overlay refresh. ``refresh``
    re-runs the contour computation without touching the
    subscriptions; it is the entry point for selection signals that
    live outside napari's own event system (the Masks radio
    writes ``state.active_annotate_target`` and ``state.selected_ids``
    and then calls ``refresh``). ``clear`` removes the overlay layer
    and disconnects everything; the widget calls it on close.
    """

    def __init__(self, *, viewer: Any, state: Any, qt_parent: Any = None) -> None:
        self._viewer = viewer
        self._state = state
        self._overlay: Any = None
        self._overlay_anchor_layer: Any = None
        self._cilium_subscription = MaskLayerEventSubscription(
            dict.fromkeys(_TRACKED_EVENTS, self._refresh_overlay)
        )
        self._nucleus_subscription = MaskLayerEventSubscription(
            dict.fromkeys(_TRACKED_EVENTS, self._refresh_overlay)
        )
        self._in_edit_halo: Any = None
        self._in_edit_halo_layer: Any = None
        self._in_edit_halo_instance_id: int | None = None
        self._current_phase = 0
        # Parent the animation timer to a QObject when one is supplied
        # so its destruction is deterministic. Without a Qt parent, the
        # timer's lifetime is purely Python-ref-counted; a residual
        # reference from a subscription, the viewer, or a slot
        # closure can outlive ``clear()`` and the widget's
        # ``deleteLater()``, leaving the timer firing on a
        # half-disposed overlay until the QApplication exits. With a
        # Qt parent (the host widget), Qt destroys the timer as a
        # child before the parent is freed and discards any pending
        # ``timeout`` events, so the tick chain cannot survive widget
        # teardown even if ``clear()`` is bypassed by a rejected
        # ``closeEvent``.
        self._animation_timer = QTimer(qt_parent) if qt_parent is not None else QTimer()
        phase_period = max(
            1,
            tokens.selection_animation_period_ms // tokens.selection_animation_phase_count,
        )
        self._animation_timer.setInterval(phase_period)
        self._animation_timer.timeout.connect(self._advance_phase)
        # Re-entrancy guard. Removing the managed overlay layer fires
        # napari's ``events.removed``, which the widget routes to
        # ``selection_overlay.bind()``. Without this flag, that path
        # would recurse: bind → refresh → remove → bind → refresh →
        # remove → ... until Python blows the stack. Every public
        # entry point and every event-slot entry point checks the
        # flag and bails on re-entry; the outermost call completes
        # the work and the inner re-entries no-op.
        self._refreshing = False
        self._frozen = False

    def freeze(self) -> None:
        """Suppress the selection outline and let the in-edit halo show.

        While frozen, ``bind()`` is a no-op and the selection-outline
        path is skipped. The selection overlay on every known mask
        layer is hidden so a pre-edit contour does not float over an
        in-progress edit and mislead the annotator about the current
        boundary. The in-edit halo overlay, attached separately by
        ``show_in_edit_halo``, remains visible.
        """
        self._frozen = True
        for layer in self._known_label_layers():
            overlays = _overlay_models_for_layer(layer)
            if overlays is None:
                continue
            sel = overlays.get(_SELECTION_OUTLINE_KEY)
            if sel is not None:
                try:
                    sel.visible = False
                except (AttributeError, RuntimeError, ValueError):
                    pass

    def thaw_and_refresh(self) -> None:
        """Hide the in-edit halo on every known mask layer, then refresh.

        Called on edit-session save or cancel. The selection overlay
        is restored to its current-selection state by ``refresh()``;
        the in-edit overlay is hidden across both cilium and nucleus
        mask layers so a residual halo from one target does not survive
        a target switch during the same edit session.
        """
        self._retire_in_edit_halo(clear_context=True)
        for layer in self._known_label_layers():
            overlays = _overlay_models_for_layer(layer)
            if overlays is None:
                continue
            edit = overlays.get(_EDIT_HALO_KEY)
            if edit is not None:
                try:
                    edit.visible = False
                    edit.instance_ids = ()
                except (AttributeError, RuntimeError, ValueError):
                    pass
        self._frozen = False
        self.refresh()

    def bind(self) -> None:
        """Reconnect to the current cilium and nucleus masks.

        Idempotent. Safe to call after every state mutation that
        could have replaced a mask layer or cleared one.
        """
        if self._frozen or self._refreshing:
            return
        self._refreshing = True
        try:
            self._cilium_subscription.connect(self._state.layers.mask_layer)
            self._nucleus_subscription.connect(self._state.layers.nucleus_mask_layer)
            self._refresh_overlay_inner()
        finally:
            self._refreshing = False

    def refresh(self) -> None:
        """Recompute the overlay contour against the current state.

        Called when ``state.active_annotate_target`` or
        ``state.selected_ids`` mutates without a layer replacement.
        The mask-layer subscriptions still drive ``selected_label``
        and ``data`` events; this method covers the second selection
        signal that lives outside napari's own event system. During an
        edit session, the selection outline stays frozen and this
        method refreshes only the static in-edit halo.
        """
        if self._refreshing:
            return
        self._refreshing = True
        try:
            if self._frozen:
                self._refresh_in_edit_halo_inner()
            else:
                self._refresh_overlay_inner()
        finally:
            self._refreshing = False

    def clear(self) -> None:
        """Remove the overlay layer and disconnect all listeners."""
        if self._refreshing:
            return
        self._refreshing = True
        try:
            self._cilium_subscription.disconnect()
            self._nucleus_subscription.disconnect()
            self._retire_overlay()
            self._retire_in_edit_halo(clear_context=True)
            self._frozen = False
            self._start_or_stop_animation(selected_count=0)
        finally:
            self._refreshing = False

    @property
    def overlay(self) -> Any:
        """The per-layer ``MaskOutlineOverlay`` model, if attached."""
        return self._overlay

    @property
    def in_edit_halo(self) -> Any:
        """The static in-edit ``MaskOutlineOverlay`` model, if attached."""
        return self._in_edit_halo

    def is_visible(self) -> bool:
        """Return whether the managed overlay layer is present and visible."""
        return self._overlay is not None and bool(getattr(self._overlay, "visible", True))

    def in_edit_halo_is_visible(self) -> bool:
        """Return whether the in-edit halo overlay is attached and visible."""
        return self._in_edit_halo is not None and bool(getattr(self._in_edit_halo, "visible", True))

    def show_in_edit_halo(
        self,
        *,
        layer: Any,
        instance_id: int | None,
    ) -> None:
        """Attach the per-layer in-edit halo overlay for an active edit session."""
        try:
            resolved_id = int(instance_id)
        except (TypeError, ValueError):
            self.clear_in_edit_halo()
            return
        if resolved_id <= 0:
            self.clear_in_edit_halo()
            return
        overlays = _overlay_models_for_layer(layer)
        if overlays is None:
            self.clear_in_edit_halo()
            return
        from ciliascope_napari.shared.overlays.mask_outline_overlay import MaskOutlineOverlay

        overlay = overlays.get(_EDIT_HALO_KEY)
        if not isinstance(overlay, MaskOutlineOverlay):
            overlay = MaskOutlineOverlay(
                instance_ids=(resolved_id,),
                mode="edit_static",
                visible=True,
            )
            overlays[_EDIT_HALO_KEY] = overlay
        else:
            overlay.instance_ids = (resolved_id,)
            overlay.visible = True
        self._in_edit_halo = overlay
        self._in_edit_halo_layer = layer
        self._in_edit_halo_instance_id = resolved_id

    def clear_in_edit_halo(self) -> None:
        """Remove the in-edit halo layer and forget its edit context."""
        self._retire_in_edit_halo(clear_context=True)

    def _refresh_overlay(self, _event: Any = None) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            del _event
            if self._frozen:
                self._refresh_in_edit_halo_inner()
            else:
                self._refresh_overlay_inner()
        finally:
            self._refreshing = False

    def _refresh_overlay_inner(self) -> None:
        source = self._resolve_selection_source()
        if source is None:
            self._retire_overlay()
            return
        mask_layer = source.anchor_layer
        if self._overlay_anchor_layer is not None and self._overlay_anchor_layer is not mask_layer:
            # The active target switched to a different mask layer.
            # Hide the overlay on the previous anchor so a stale
            # selection contour does not linger on the off-target
            # layer's canvas.
            self._retire_overlay()
        if source.geometry_kind == "nucleus-object-mask":
            self._retire_overlay()
            self._restore_active_layer(mask_layer)
            return
        selected_ids = tuple(_resolve_selected_ids(mask_layer=mask_layer, state=self._state))
        from ciliascope_napari.shared.overlays.mask_outline_overlay import MaskOutlineOverlay

        overlays = _overlay_models_for_layer(mask_layer)
        if overlays is None:
            self._retire_overlay()
            return
        overlay = overlays.get(_SELECTION_OUTLINE_KEY)
        if not isinstance(overlay, MaskOutlineOverlay):
            overlay = MaskOutlineOverlay(
                instance_ids=selected_ids,
                mode="selection_animated",
                visible=bool(selected_ids) and not self._frozen,
            )
            overlays[_SELECTION_OUTLINE_KEY] = overlay
        else:
            overlay.instance_ids = selected_ids
            overlay.visible = bool(selected_ids) and not self._frozen
        self._overlay = overlay
        self._overlay_anchor_layer = mask_layer
        self._restore_active_layer(mask_layer)
        self._start_or_stop_animation(selected_count=len(selected_ids))

    def _refresh_in_edit_halo_inner(self) -> None:
        """In-edit halo refresh under the per-layer overlay design.

        The vispy adapter for ``MaskOutlineOverlay`` listens to the
        Labels layer's ``set_data`` and ``paint`` events directly, so
        on-canvas geometry stays current without the manager rebuilding
        it. The remaining responsibility here is to confirm the
        overlay model is still attached and that its instance_ids
        still reflect the active edit-session instance; ``show_in_edit_halo``
        sets that state, and the freeze/thaw mutex clears it.
        """

        mask_layer = self._in_edit_halo_layer
        instance_id = self._in_edit_halo_instance_id
        if mask_layer is None or instance_id is None:
            self._retire_in_edit_halo(clear_context=False)
            return
        overlays = _overlay_models_for_layer(mask_layer)
        if overlays is None:
            self._retire_in_edit_halo(clear_context=True)
            return
        from ciliascope_napari.shared.overlays.mask_outline_overlay import MaskOutlineOverlay

        overlay = overlays.get(_EDIT_HALO_KEY)
        if not isinstance(overlay, MaskOutlineOverlay):
            overlay = MaskOutlineOverlay(
                instance_ids=(int(instance_id),),
                mode="edit_static",
                visible=True,
            )
            overlays[_EDIT_HALO_KEY] = overlay
        else:
            if overlay.instance_ids != (int(instance_id),):
                overlay.instance_ids = (int(instance_id),)
            overlay.visible = True
        self._in_edit_halo = overlay

    def _resolve_selection_source(self) -> _SelectionGeometrySource | None:
        """Pick the selected target and the geometry source to outline.

        Returns the target id (``"cilium"`` or ``"nucleus"``) plus
        the layer used for overlay ordering and active-layer
        restoration. Label-backed selections read geometry from that
        layer. Object-backed nucleus selections keep the read-only
        projection as the anchor layer but trace the selected object's
        binary mask from ``state.nucleus_object_masks``.

        When ``state.active_annotate_target`` is ``None`` (Masks › Parent
        links or Masks › Basal bodies is active, or no target has been
        chosen in Masks yet) the overlay falls back to whichever mask contains the
        instances named in ``state.selected_ids``, cilium first.
        ``selected_label`` only disambiguates an existing
        ``state.selected_ids`` selection; it is never a deliberate
        selection signal on its own because napari initialises it to
        ``1`` by default.
        """
        primary_layer = self._state.layers.mask_layer
        primary_is_nucleus = _primary_schema_id(self._state) == (NUCLEUS_INSTANCE.schema_id)
        cilium_layer = None if primary_is_nucleus else primary_layer
        nucleus_layer = self._state.layers.nucleus_mask_layer
        if nucleus_layer is None and primary_is_nucleus:
            nucleus_layer = primary_layer
        object_backed_nucleus = bool(
            getattr(self._state, "object_backed_projection_read_only", False)
        )
        nucleus_geometry_kind = "nucleus-object-mask" if object_backed_nucleus else "label-mask"
        target = getattr(self._state, "active_annotate_target", None)
        if target == _CILIUM_TARGET:
            if cilium_layer is None:
                return None
            return _SelectionGeometrySource(
                active_target=_CILIUM_TARGET,
                anchor_layer=cilium_layer,
                geometry_kind="label-mask",
            )
        if target == _NUCLEUS_TARGET:
            if nucleus_layer is None:
                return None
            return _SelectionGeometrySource(
                active_target=_NUCLEUS_TARGET,
                anchor_layer=nucleus_layer,
                geometry_kind=nucleus_geometry_kind,
            )
        if target is not None:
            return None
        # ``None``: route the overlay to whichever mask the current
        # ``state.selected_ids`` belong to. The click callback and the
        # parent-review autocenter both write ``selected_label`` on
        # the mask they touched, so a selected id whose value matches
        # one mask's ``selected_label`` and not the other's points to
        # that mask unambiguously even if the same instance id exists
        # in both masks.
        selected_ids = _positive_selected_ids(getattr(self._state, "selected_ids", ()) or ())
        if not selected_ids:
            return None
        selected_ids_set = set(selected_ids)
        cilium_label = (
            int(getattr(cilium_layer, "selected_label", 0) or 0) if cilium_layer is not None else 0
        )
        nucleus_label = (
            int(getattr(nucleus_layer, "selected_label", 0) or 0)
            if nucleus_layer is not None and not object_backed_nucleus
            else 0
        )
        cilium_match = cilium_label > 0 and cilium_label in selected_ids_set
        nucleus_match = nucleus_label > 0 and nucleus_label in selected_ids_set
        active_object_id = getattr(self._state, "active_nucleus_object_id", None)
        try:
            active_object_id = int(active_object_id)
        except (TypeError, ValueError):
            active_object_id = 0
        nucleus_object_match = (
            object_backed_nucleus
            and nucleus_layer is not None
            and active_object_id in selected_ids_set
            and not cilium_match
        )
        if cilium_match and (nucleus_match or nucleus_object_match):
            return None
        if cilium_match and cilium_layer is not None:
            return _SelectionGeometrySource(
                active_target=_CILIUM_TARGET,
                anchor_layer=cilium_layer,
                geometry_kind="label-mask",
            )
        if nucleus_match and nucleus_layer is not None:
            return _SelectionGeometrySource(
                active_target=_NUCLEUS_TARGET,
                anchor_layer=nucleus_layer,
                geometry_kind="label-mask",
            )
        if nucleus_object_match and nucleus_layer is not None:
            return _SelectionGeometrySource(
                active_target=_NUCLEUS_TARGET,
                anchor_layer=nucleus_layer,
                geometry_kind="nucleus-object-mask",
            )
        # Last-ditch: pick whichever mask physically contains the
        # selected ids, but refuse equal-id ambiguity.
        seeds = getattr(self._state, "selected_instance_seeds_yx", {}) or {}
        cilium_contains = cilium_layer is not None and any(
            (target_id, instance_id) in seeds
            for target_id in (_CILIUM_TARGET,)
            for instance_id in selected_ids_set
        )
        nucleus_contains = nucleus_layer is not None and any(
            (target_id, instance_id) in seeds
            for target_id in (_NUCLEUS_TARGET,)
            for instance_id in selected_ids_set
        )
        if cilium_contains and nucleus_contains:
            return None
        if cilium_contains:
            return _SelectionGeometrySource(
                active_target=_CILIUM_TARGET,
                anchor_layer=cilium_layer,
                geometry_kind="label-mask",
            )
        if nucleus_contains:
            return _SelectionGeometrySource(
                active_target=_NUCLEUS_TARGET,
                anchor_layer=nucleus_layer,
                geometry_kind=nucleus_geometry_kind,
            )
        return None

    def _retire_overlay(self) -> None:
        anchor = self._overlay_anchor_layer
        overlay = self._overlay
        if anchor is not None:
            overlays = _overlay_models_for_layer(anchor)
            if overlays is not None:
                attached = overlays.get(_SELECTION_OUTLINE_KEY)
                if attached is overlay or isinstance(attached, type(overlay)):
                    try:
                        attached.visible = False
                        attached.instance_ids = ()
                    except (AttributeError, RuntimeError, ValueError):
                        pass
        self._overlay = None
        self._overlay_anchor_layer = None
        self._start_or_stop_animation(selected_count=0)

    def _retire_in_edit_halo(self, *, clear_context: bool) -> None:
        layer = self._in_edit_halo_layer
        if layer is not None:
            overlays = _overlay_models_for_layer(layer)
            if overlays is not None:
                attached = overlays.get(_EDIT_HALO_KEY)
                if attached is not None:
                    try:
                        attached.visible = False
                        attached.instance_ids = ()
                    except (AttributeError, RuntimeError, ValueError):
                        pass
        self._in_edit_halo = None
        if clear_context:
            self._in_edit_halo_layer = None
            self._in_edit_halo_instance_id = None

    def _advance_phase(self) -> None:
        """Drive the dash-phase animation by mutating the overlay model.

        The per-layer ``MaskOutlineOverlay`` carries a ``dash_phase``
        integer; the vispy adapter's ``_on_phase_change`` handler rebuilds
        the per-vertex dash-color array from the new phase without
        recomputing contour geometry. ``dash_phase`` cycles through
        ``selection_animation_phase_count`` values, but the adapter reads
        only the parity, so the visible blink runs at half the tick rate.
        """

        if self._frozen:
            return
        self._current_phase = (self._current_phase + 1) % tokens.selection_animation_phase_count
        overlay = self._overlay
        if overlay is None:
            return
        try:
            overlay.dash_phase = int(self._current_phase)
        except (AttributeError, RuntimeError, ValueError):
            self._animation_timer.stop()

    def _start_or_stop_animation(self, *, selected_count: int) -> None:
        should_animate = 0 < selected_count <= tokens.selection_max_animated_instances
        if should_animate and not self._animation_timer.isActive():
            self._animation_timer.start()
        elif not should_animate and self._animation_timer.isActive():
            self._animation_timer.stop()

    def stop_animation(self) -> None:
        """Halt the dash-phase animation timer without retiring the overlay.

        Called from the host widget's close path before the
        prepare-sample-change guard, which may reject the close and
        leave the widget open. The next selection event will restart
        the timer through ``_start_or_stop_animation``. Idempotent.
        """

        if self._animation_timer.isActive():
            self._animation_timer.stop()

    def _known_label_layers(self) -> list[Any]:
        """Return the cilium and nucleus Labels layers held by ``state``.

        The freeze/thaw mutex walks both because an edit session
        targets one mask layer at a time but the user can switch
        which target is active; hiding the per-layer overlays on
        every known mask layer is what guarantees no stale outline
        survives the switch.
        """

        layers: list[Any] = []
        registry = getattr(self._state, "layers", None)
        if registry is None:
            return layers
        for layer in (registry.mask_layer, registry.nucleus_mask_layer):
            if layer is not None:
                layers.append(layer)
        return layers

    def _restore_active_layer(self, layer: Any) -> None:
        ctrl = getattr(self, "_interaction_controller", None)
        if ctrl is not None and not ctrl.is_owner("annotate_selection"):
            return
        self._restore_specific_active_layer(layer)

    def _restore_specific_active_layer(self, layer: Any) -> None:
        layers = getattr(self._viewer, "layers", None)
        if layers is None or layer is None:
            return
        if self._layer_still_present(layer):
            set_active_layer(self._viewer, layer)

    def _layer_still_present(self, layer: Any) -> bool:
        return layer_still_present(self._viewer, layer)


def _resolve_selected_ids(*, mask_layer: Any, state: Any) -> tuple[int, ...]:
    """Return ``state.selected_ids`` as the deliberate-selection signal.

    Drops zero and any non-positive entries. Returns a sorted tuple
    so the contour order is deterministic across refreshes.

    ``mask_layer.selected_label`` is intentionally not included.
    napari initialises ``selected_label`` to ``1`` for a freshly
    added Labels layer; treating that default as a selection would
    paint a phantom halo on instance 1 of every loaded sample. Code
    paths that intend to highlight an instance (the click-to-select
    callback, the parent-review autocenter) write
    ``state.selected_ids`` directly.
    """
    del mask_layer  # not consulted; see docstring
    extra_ids = tuple(getattr(state, "selected_ids", ()) or ())
    union: set[int] = set()
    for value in extra_ids:
        try:
            instance_id = int(value)
        except (TypeError, ValueError):
            continue
        if instance_id > 0:
            union.add(instance_id)
    return tuple(sorted(union))


def _is_positive_int_like(value: Any) -> bool:
    try:
        return int(value) > 0
    except (TypeError, ValueError):
        return False


def _positive_selected_ids(values: tuple[Any, ...]) -> tuple[int, ...]:
    return tuple(int(value) for value in values if _is_positive_int_like(value))


def _primary_schema_id(state: Any) -> str | None:
    schema = getattr(state, "schema", None)
    return getattr(schema, "schema_id", None) if schema is not None else None
