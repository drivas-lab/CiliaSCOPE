"""Sample layer insertion, removal, and drag-drop coordination."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qtpy.QtCore import QTimer

from ciliascope.io.calibration.image_pixel_size import files_calibration
from ciliascope.errors import CiliaScopeError
from ciliascope.io.source.channel_conventions import read_convention_stains
from ciliascope.io.source.loaders import (
    ChannelSiblingTiffLoader,
    PackedChannelTiffLoader,
    channel_sibling_marker_id_for,
    channels_from_marker_ids,
    find_loader_for,
    resolve_channel_sibling_tiffs,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.overlays.object_overlap.controller import (
    ObjectOverlapController,
)
from ciliascope_napari.shared.overlays.object_overlap.target_spec import (
    cilium_target_spec,
    nucleus_target_spec,
)
from ciliascope_napari.shared.viewer.sample_layers import LoadedSample, add_sample_layers
from ciliascope.state.registries.basal_body_registry import BasalBodyFullSnapshotToken
from ciliascope.state.registries.identity_provenance import (
    IdentityFullSnapshotToken,
)
from ciliascope.state.registries.layer_registry import LayerSnapshotToken
from ciliascope.state.registries.link_registry import LinkFullSnapshotToken
from ciliascope.state.registries.prediction_registry import (
    PredictionFullSnapshotToken,
)
from ciliascope.state.registries.selection import SelectionSnapshotToken
from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoadApplicationPort,
)


# Said on the Source block's error line: the layer is not opened, so there
# is no pixel-size field on screen to type a value into.
_SEVERAL_FILE_LAYER = (
    "This layer was built from several files, so its pixel size cannot be "
    "read and it was not opened. Open the files with Other ways to open, "
    "then Open image files."
)


def _regenerated_instance_mask_message(*, cilium: bool) -> str:
    # The mask layer is drawn from the objects the image holds, so deleting
    # the layer loses nothing: it is drawn again, with its records kept.
    if cilium:
        return "Cilium mask restored."
    return "Nucleus mask restored."


# Pixel-size state lives on PixelSizeRegistry; sample layer removal only
# restores layer-bound annotation state and does not capture it here.
# Filter-parameter state lives on FilterParamRegistry; it survives a
# sample-layer removal undo by design (a freshly added layer should not
# erase the filter knobs the annotator was tuning).
# Cohort-metadata state lives on CohortMetadataRegistry; it likewise
# survives sample-layer removal undo (microscope / protocol / cell line
# do not change because an annotator restored a layer).
@dataclass(frozen=True)
class _RegenRequest:
    """A protected instance-mask layer marked for regeneration on removal.

    The instance mask is a derived projection of the per-object store, so a
    direct deletion is allowed to proceed and the projection is rebuilt on the
    ``removed`` event from the surviving store, with every companion record left
    intact. The request carries the target the layer projected and the layer
    object so the ``removed`` handler can re-add it and re-derive its pixels.
    """

    target: str
    layer: object


@dataclass(frozen=True)
class SampleLayerRemovalSnapshot:
    layer: object
    cilium_current_removed: bool
    nucleus_current_removed: bool
    image_current_removed: bool
    cancelled: bool
    schema: object
    layers_token: LayerSnapshotToken
    image_layer: object
    image_layers: tuple[object, ...] | None
    link_full_snapshot_token: LinkFullSnapshotToken
    basal_body_full_snapshot_token: BasalBodyFullSnapshotToken
    prediction_snapshot: PredictionFullSnapshotToken
    identity_snapshot: IdentityFullSnapshotToken
    cilium_polylines: tuple[object, ...]
    selection_snapshot: SelectionSnapshotToken


class SampleLayerLifecycleCoordinator:
    def __init__(
        self,
        *,
        state: Any,
        viewer: Any,
        viewer_layer_controller: ViewerLayerController | None = None,
        sample_loader_section: Any,
        sample_load_application_port: SampleLoadApplicationPort,
        instance_edit_section: Any,
        linking_section: Any,
        basal_body_section: Any,
        closed_contour_section: Any,
        get_export_section: Callable[[], Any],
        run_section: Any,
        lifecycle: Any,
        smart_add_coordinator: Any,
        livewire_tool: Any,
        brush_recorder: Any,
        workspace_undo_coordinator: Any,
        mask_coordinator: Any,
        selection_overlay: Any,
        nucleus_object_editor: Any,
        nucleus_object_overlay: Any,
        cilium_overlap_overlay: Any,
        edit_session_coordinator: Callable[[], Any | None],
        channel_sibling_drag_drop_chooser: Callable[[Path, tuple[Path, ...]], str],
        prepare_sample_change: Callable[..., object],
        set_transient_status: Callable[[str], None],
        connect_mask_content_events: Callable[[], None],
        disconnect_mask_events: Callable[[], None],
        disconnect_nucleus_mask_events: Callable[[], None],
        suppress_mask_events: Callable[[], Any],
        on_annotation_mutated: Callable[[], None],
        refresh_save_empty_state: Callable[[], None],
        refresh_workspace_undo_button: Callable[[], None],
        removal_snapshots: dict[int, SampleLayerRemovalSnapshot],
        hold_until_workspace_chosen: Callable[[Any], bool] = lambda _layer: False,
        reader_layers_changed: Callable[[], None] = lambda: None,
    ) -> None:
        self._state = state
        self._viewer = viewer
        self._viewer_layer_controller = viewer_layer_controller
        # Held so the Load-tab channel roster can be repopulated when a
        # napari-side layer removal reduces the loaded channel set.
        self._sample_loader_section = sample_loader_section
        self._sample_load_application = sample_load_application_port
        self._instance_edit_section = instance_edit_section
        self._linking_section = linking_section
        self._basal_body_section = basal_body_section
        self._closed_contour_section = closed_contour_section
        self._get_export_section = get_export_section
        self._run_section = run_section
        self._lifecycle = lifecycle
        self._smart_add_coordinator = smart_add_coordinator
        self._livewire_tool = livewire_tool
        self._brush_recorder = brush_recorder
        self._workspace_undo_coordinator = workspace_undo_coordinator
        self._mask_coordinator = mask_coordinator
        self._selection_overlay = selection_overlay
        self._nucleus_object_editor = nucleus_object_editor
        self._nucleus_object_overlay = nucleus_object_overlay
        self._cilium_overlap_overlay = cilium_overlap_overlay
        self._edit_session_coordinator = edit_session_coordinator
        self._channel_sibling_drag_drop_chooser = channel_sibling_drag_drop_chooser
        self._prepare_sample_change = prepare_sample_change
        self._set_transient_status = set_transient_status
        # Holds a dropped image on the canvas while the workspace folder is
        # still to be chosen, returning True when it did; the image is taken
        # up with the others napari has open once the folder is chosen.
        self._hold_until_workspace_chosen = hold_until_workspace_chosen
        # Told when a layer napari's reader opened leaves the canvas.
        self._reader_layers_changed = reader_layers_changed
        self._connect_mask_content_events = connect_mask_content_events
        self._disconnect_mask_events_callback = disconnect_mask_events
        self._disconnect_nucleus_mask_events_callback = disconnect_nucleus_mask_events
        self._suppress_mask_events = suppress_mask_events
        self._on_annotation_mutated = on_annotation_mutated
        self._refresh_save_empty_state = refresh_save_empty_state
        self._refresh_workspace_undo_button = refresh_workspace_undo_button
        # Nesting depth of layer additions the shell makes itself (sample
        # loads, restored layers). While positive, viewer insert events are
        # not treated as user drag-and-drop.
        self.insert_suppression = 0
        # Nesting depth of sample retirement. While positive, removed layers
        # belong to the outgoing sample and are let go rather than guarded.
        self._retirement_depth = 0
        self._removal_snapshots = removal_snapshots
        # Protected instance-mask layers marked for regeneration during the
        # current removing -> removed cycle. Keyed by id(layer); popped on the
        # removed event. Distinct from _removal_snapshots, which still backs the
        # image-layer-decline veto (source data, not a derived projection).
        self._regen_requests: dict[int, _RegenRequest] = {}

    def connect_sample_layer_removal_guard(self) -> None:
        layers = getattr(self._viewer, "layers", None)
        if layers is None:
            return
        events = getattr(layers, "events", None)
        if events is None:
            return
        inserted = getattr(events, "inserted", None)
        removing = getattr(events, "removing", None)
        removed = getattr(events, "removed", None)
        if inserted is not None:
            inserted.connect(self.on_layer_inserted)
        if removing is not None:
            removing.connect(self.guard_sample_layer_removed)
        if removed is not None:
            removed.connect(self.on_layer_removed)

    def on_layer_inserted(self, event: Any) -> None:
        if self.insert_suppression:
            return
        layer = getattr(event, "value", None)
        if layer is None:
            return
        source = getattr(layer, "source", None)
        if source is None:
            return
        if getattr(source, "path", None) is None:
            return
        if getattr(source, "reader_plugin", None) is None:
            return
        self.handle_layer_inserted(layer)

    def _reader_loaded_layers(self) -> list[tuple[Path, object]]:
        """The layers napari's reader opened from one file each, with that file."""

        candidates: list[tuple[Path, object]] = []
        for layer in tuple(getattr(self._viewer, "layers", ())):
            source = getattr(layer, "source", None)
            source_path = getattr(source, "path", None)
            reader_plugin = getattr(source, "reader_plugin", None)
            if not source_path or not reader_plugin:
                continue
            if isinstance(source_path, (list, tuple)):
                continue
            candidates.append((Path(source_path), layer))
        return candidates

    def reader_loaded_layer_count(self) -> int:
        """How many images napari's reader has open that the dock would take up."""

        return len(self._reader_loaded_layers())

    def adopt_existing_reader_loaded_layers(self) -> None:
        if self._state.image_layer is not None or self._state.image_layers:
            return
        candidates = self._reader_loaded_layers()
        if not candidates:
            return
        picked = self._sample_load_application.active_convention()
        try:
            loaded, in_force = loaded_sample_from_existing_layers(
                candidates,
                channel_conventions=(self._sample_load_application.active_conventions()),
                picked_convention=picked,
            )
        except (ValueError, OSError, CiliaScopeError) as err:
            self._sample_load_application.fail(user_facing_failure("Load", err))
            return
        self._show_convention_that_read(picked, in_force)
        for _path, layer in candidates:
            if layer in loaded.image_layers and self._viewer_layer_controller is not None:
                self._viewer_layer_controller.adopt_existing_layer(
                    layer,
                    transaction=LayerTransaction.READER_LAYER_ADOPTION,
                    role="image",
                )
        self._sample_load_application.apply_loaded_sample(loaded)

    def _removing_event_layer(self, event: Any) -> Any | None:
        """Resolve the layer for a napari ``removing`` event.

        napari's ``removing`` event carries only the integer ``index`` of
        the layer about to be removed; the layer object itself rides on the
        later ``removed`` event, after the list has already popped it. The
        layer is still present at that index while ``removing`` fires, so
        resolve it from the index here. A ``value`` is honored when one is
        present, so this also accepts the ``removed`` shape and any caller
        that supplies the layer directly.
        """

        layer = getattr(event, "value", None)
        if layer is not None:
            return layer
        index = getattr(event, "index", None)
        if index is None:
            return None
        layers = getattr(self._viewer, "layers", None)
        if layers is None:
            return None
        try:
            return layers[index]
        except (IndexError, KeyError, TypeError):
            return None

    def guard_sample_layer_removed(self, event: Any) -> None:
        removed_layer = self._removing_event_layer(event)
        if removed_layer is None:
            return
        if self._retirement_depth != 0:
            # A sample swap retires its layers for real; let the histories go.
            self._clear_histories_for_removed_layer(removed_layer)
            return
        cilium_current_removed = same_layer(removed_layer, self._state.layers.mask_layer) or (
            self._state.layers.mask_layer is None
            and same_layer(
                removed_layer,
                self._workspace_undo_coordinator.workspace_mask_layer,
            )
        )
        nucleus_current_removed = (
            same_layer(removed_layer, self._state.layers.nucleus_mask_layer)
            or (
                self._state.layers.nucleus_mask_layer is None
                and same_layer(
                    removed_layer,
                    self._workspace_undo_coordinator.workspace_nucleus_mask_layer,
                )
            )
            or (
                self._state.object_backed_projection_read_only
                and (getattr(removed_layer, "metadata", {}) or {}).get("ciliascope_layer_role")
                == "nucleus-object-projection"
            )
        )
        if cilium_current_removed or nucleus_current_removed:
            # The cilium and nucleus instance masks are derived projections of
            # the per-object store, not disposable scratch and not user-owned
            # source data, so deleting one must lose nothing. Let the deletion
            # proceed: the removed event re-adds the layer, re-derives its
            # pixels from the surviving store, and leaves every companion
            # (links, basal bodies, polylines, schema, the object
            # dicts) untouched. Switching or clearing the sample is a Load-tab
            # action with its own save/discard semantics.
            target = "cilium" if cilium_current_removed else "nucleus"
            self._regen_requests[id(removed_layer)] = _RegenRequest(
                target=target, layer=removed_layer
            )
            self._set_transient_status(
                _regenerated_instance_mask_message(cilium=cilium_current_removed)
            )
            return
        self._clear_histories_for_removed_layer(removed_layer)
        image_current_removed = any(
            same_layer(removed_layer, layer)
            for layer in tuple(self._state.image_layers or ())
        )
        if not image_current_removed:
            return
        outcome = self._prepare_sample_change(
            "remove the current layer",
            continuation=lambda: self.remove_layer_if_present(removed_layer),
        )
        allowed = outcome == "proceed"
        self._removal_snapshots[id(removed_layer)] = self.snapshot_sample_layer_removal(
            removed_layer,
            cilium_current_removed=False,
            nucleus_current_removed=False,
            image_current_removed=image_current_removed,
            cancelled=not allowed,
        )

    def sample_layer_removal_cancelled(self, layer: Any) -> bool:
        # A protected instance-mask layer being regenerated reports as cancelled
        # so the per-section removed handlers (link, basal, run, instance-edit)
        # skip their own teardown: the projection is coming back and its
        # companions are preserved, exactly as the image-decline veto suppresses
        # them. The regen request stays in place until this coordinator's own
        # removed handler pops it, which fires after those section handlers.
        if id(layer) in self._regen_requests:
            return True
        snapshot = self._removal_snapshots.get(id(layer))
        return bool(snapshot is not None and snapshot.cancelled)

    def snapshot_sample_layer_removal(
        self,
        layer: Any,
        *,
        cilium_current_removed: bool,
        nucleus_current_removed: bool,
        image_current_removed: bool,
        cancelled: bool,
    ) -> SampleLayerRemovalSnapshot:
        return SampleLayerRemovalSnapshot(
            layer=layer,
            cilium_current_removed=cilium_current_removed,
            nucleus_current_removed=nucleus_current_removed,
            image_current_removed=image_current_removed,
            cancelled=cancelled,
            schema=self._state.schema,
            layers_token=self._state.layers.record_snapshot(),
            image_layer=self._state.image_layer,
            image_layers=self._state.image_layers,
            link_full_snapshot_token=self._state.link.record_full_snapshot(),
            basal_body_full_snapshot_token=(self._state.basal_body.record_full_snapshot()),
            prediction_snapshot=(self._state.prediction.record_full_snapshot()),
            identity_snapshot=(self._state.identity.record_full_snapshot()),
            cilium_polylines=tuple(self._state.cilium_polylines),
            selection_snapshot=self._state.selection.record_snapshot(),
        )

    def restore_cancelled_sample_layer_removal(
        self,
        snapshot: SampleLayerRemovalSnapshot,
    ) -> None:
        self.restore_removed_layer(snapshot.layer)
        self._state.schema = snapshot.schema
        self._state.layers.restore_snapshot(snapshot.layers_token)
        self._state.image_layer = snapshot.image_layer
        self._state.image_layers = snapshot.image_layers
        self._state.link.restore_full_snapshot(snapshot.link_full_snapshot_token)
        self._state.basal_body.restore_full_snapshot(snapshot.basal_body_full_snapshot_token)
        self._state.prediction.restore_full_snapshot(snapshot.prediction_snapshot)
        self._state.identity.restore_full_snapshot(snapshot.identity_snapshot)
        self._state.cilium_polylines = tuple(snapshot.cilium_polylines)
        self._state.selection.restore_snapshot(snapshot.selection_snapshot)
        self._connect_mask_content_events()
        self._selection_overlay.bind()
        self._refresh_sample_bound_sections()

    def _regenerate_protected_instance_mask(self, regen: _RegenRequest) -> None:
        """Restore a deleted instance-mask projection from the per-object store.

        The instance mask is a derived projection, so deleting it must lose
        nothing. Re-add the layer (it retains the integer projection, including
        non-object-backed instances and the annotator's latest direct edits),
        re-derive the object-backed ids from the surviving store so the store
        stays authoritative for the overlap masks it carries, and leave every
        companion record (parent links, basal bodies, polylines,
        schema, and the object dicts) untouched -- none was cleared, so none
        needs restoring. ``derive_projection_and_overlay`` preserves
        non-object-backed pixels, so implicit instances and direct edits the
        store does not carry survive the re-derive.

        The re-derive is a programmatic redraw of a derived projection, not a
        user edit, so it runs under ``suppress_mask_events``: rewriting the
        integer labels back from the store changes ``layer.data`` whenever the
        lowest-id-wins projection differs from the surviving array, which would
        otherwise fire the still-connected mask-content handler and invalidate
        exactly the parent links and basal bodies this regeneration exists to
        preserve.
        """

        self.restore_removed_layer(regen.layer)
        spec = (
            cilium_target_spec() if regen.target == "cilium" else nucleus_target_spec()
        )
        with self._suppress_mask_events():
            ObjectOverlapController(spec).derive_projection_and_overlay(self._state)
        self._connect_mask_content_events()
        self._selection_overlay.bind()
        self._nucleus_object_overlay.refresh()
        self._cilium_overlap_overlay.refresh()
        self._refresh_sample_bound_sections()

    def on_layer_removed(self, event: Any) -> None:
        removed_layer = getattr(event, "value", None)
        self._reader_layers_changed()
        self._smart_add_coordinator.clear_preview_layer_reference_if(removed_layer)
        retiring_sample = self._retirement_depth != 0
        regen = self._regen_requests.pop(id(removed_layer), None)
        if regen is not None:
            self._regenerate_protected_instance_mask(regen)
            return
        snapshot = self._removal_snapshots.pop(id(removed_layer), None)
        if snapshot is not None and snapshot.cancelled:
            self.restore_cancelled_sample_layer_removal(snapshot)
            return
        if snapshot is not None:
            cilium_current_removed = snapshot.cilium_current_removed
            nucleus_current_removed = snapshot.nucleus_current_removed
            image_current_removed = snapshot.image_current_removed
        else:
            cilium_current_removed = same_layer(
                removed_layer, self._state.layers.mask_layer
            ) or (
                self._state.layers.mask_layer is None
                and same_layer(
                    removed_layer,
                    self._workspace_undo_coordinator.workspace_mask_layer,
                )
            )
            nucleus_current_removed = same_layer(
                removed_layer, self._state.layers.nucleus_mask_layer
            ) or (
                self._state.layers.nucleus_mask_layer is None
                and same_layer(
                    removed_layer,
                    self._workspace_undo_coordinator.workspace_nucleus_mask_layer,
                )
            )
            image_current_removed = any(
                same_layer(removed_layer, layer)
                for layer in tuple(self._state.image_layers or ())
            )
        self._clear_histories_for_removed_layer(removed_layer)
        if retiring_sample and not (cilium_current_removed or nucleus_current_removed):
            return
        if cilium_current_removed:
            self._smart_add_coordinator.uninstall_smart_add_callbacks()
            self._basal_body_section.cancel_basal_body_run(discard_results=True)
            self._state.layers.set_mask_layer(None)
            self._state.schema = None
            self._state.clear_object_annotation_state()
            self._state.link.clear()
            self._state.basal_body.clear()
            self._disconnect_mask_events()
            self._brush_recorder.clear_snapshot("cilium")
        if nucleus_current_removed:
            self._smart_add_coordinator.uninstall_smart_add_callbacks()
            self._state.layers.set_nucleus_mask_layer(None)
            self._state.clear_object_annotation_state()
            self._state.link.clear()
            self._disconnect_nucleus_mask_events()
            self._brush_recorder.clear_snapshot("nucleus")
        if image_current_removed:
            old_image_layers = self._state.image_layers or ()
            removed_index = next(
                (
                    index
                    for index, layer in enumerate(old_image_layers)
                    if same_layer(layer, removed_layer)
                ),
                None,
            )
            remaining_image_layers = tuple(
                layer
                for layer in old_image_layers
                if not same_layer(layer, removed_layer)
            )
            self._state.image_layers = remaining_image_layers or None
            # Keep every per-channel record aligned with the reduced layer
            # set: the removed channel's path, stain and plane go, and each
            # later channel keeps its own (a middle-channel removal would
            # otherwise give every channel after it the stain of the one
            # before).
            if removed_index is not None:
                self._state.drop_channel(removed_index)
            if same_layer(self._state.image_layer, removed_layer):
                self._state.image_layer = (
                    remaining_image_layers[0] if remaining_image_layers else None
                )
        if self._state.layers.mask_layer is None:
            self._state.schema = None
            self._disconnect_mask_events()
            self._brush_recorder.clear_snapshot("cilium")
        if cilium_current_removed or nucleus_current_removed or image_current_removed:
            if not retiring_sample:
                # A person deleting a layer of the open image is an edit of
                # that image. The loader taking the layers down to show
                # another image is not.
                self._on_annotation_mutated()
            self._lifecycle.clear_sample_edit_history()
            self._nucleus_object_editor.clear()
            self._nucleus_object_overlay.refresh()
            self._cilium_overlap_overlay.refresh()
        self._selection_overlay.bind()
        if not (cilium_current_removed or nucleus_current_removed or image_current_removed):
            return
        if retiring_sample:
            return
        self._refresh_sample_bound_sections()

    def begin_sample_layer_retirement(self) -> None:
        self._retirement_depth += 1

    def end_sample_layer_retirement(self) -> None:
        self._retirement_depth = max(0, self._retirement_depth - 1)

    def sample_layer_retirement_active(self) -> bool:
        return self._retirement_depth != 0

    def restore_removed_layer(self, layer: Any) -> None:
        if layer is None:
            return
        layers = getattr(self._viewer, "layers", None)
        if layers is None or layer in layers:
            return
        self.insert_suppression += 1
        try:
            if self._viewer_layer_controller is not None:
                self._viewer_layer_controller.adopt_existing_layer(
                    layer,
                    transaction=LayerTransaction.USER_LAYER_EDIT,
                    role=None,
                    reason="restore cancelled layer removal",
                )
            else:
                layers.append(layer)
        finally:
            self.insert_suppression -= 1

    def handle_layer_inserted(self, layer: Any) -> None:
        source_path = layer.source.path
        if isinstance(source_path, (list, tuple)):
            self._sample_load_application.fail(_SEVERAL_FILE_LAYER)
            return
        if self._hold_until_workspace_chosen(layer):
            return
        source_path = Path(source_path)
        outcome = self._prepare_sample_change(
            "load a dropped file",
            continuation=lambda: self._handle_layer_inserted_after_guard(layer),
            cancellation=lambda: self.remove_layer_if_present(layer),
        )
        if outcome == "cancel":
            self.remove_layer_if_present(layer)
            return
        if outcome != "proceed":
            return
        self._handle_layer_inserted_after_guard(layer)

    def _handle_layer_inserted_after_guard(self, layer: Any) -> None:
        source_path = layer.source.path
        if isinstance(source_path, (list, tuple)):
            self._sample_load_application.fail(_SEVERAL_FILE_LAYER)
            return
        source_path = Path(source_path)
        active_conventions = self._sample_load_application.active_conventions()
        try:
            channel_siblings = resolve_channel_sibling_tiffs(
                source_path,
                channel_conventions=active_conventions,
            )
        except CiliaScopeError as err:
            self.remove_layer_if_present(layer)
            self._sample_load_application.fail(user_facing_failure("Load", err))
            return
        if channel_siblings is not None and len(channel_siblings) > 1:
            choice = self._channel_sibling_drag_drop_chooser(source_path, channel_siblings)
            if choice == "load_all":
                self.queue_channel_sibling_drag_drop_sample(
                    source_path=source_path,
                    dropped_layer=layer,
                )
                return
            if choice != "single_file":
                raise ValueError(
                    "channel_sibling_drag_drop_chooser must return "
                    "'load_all' or 'single_file'"
                )
        # A packed RGB-overlay export shares the small-axis shape of an OME
        # multichannel acquisition; resolve through the same registry the Load
        # tab uses so an OME file routes to the OME loader and only a genuine
        # packed overlay reaches the splitting path. Routing on the loader's
        # own ``can_load`` would skip that precedence and stamp an OME file
        # overlay-derived.
        resolved_loader = find_loader_for(
            (source_path,),
            channel_conventions=active_conventions,
        )
        if isinstance(resolved_loader, PackedChannelTiffLoader):
            self.queue_packed_overlay_drag_drop_sample(
                source_path=source_path,
                dropped_layer=layer,
            )
            return
        # The pixel size every way in asks for. A file with no calibration,
        # whose sources contradict each other, or whose pixel-size metadata
        # cannot be read has no value yet: it is still opened, and the Load
        # images tab asks the person to type the pixel size or to choose,
        # giving the reason found here where the metadata cannot be read.
        # Only a file that cannot be read as an image is turned away here. Nothing opens, so the reason goes on the Source block's
        # error line, the line shown before anything is open, and the image
        # already open (if any) keeps its pixel size.
        try:
            pixel_size = files_calibration(
                (source_path,), channel_conventions=active_conventions
            )
        except (ValueError, OSError, CiliaScopeError) as err:
            self._sample_load_application.fail(user_facing_failure("Load", err))
            return
        self._sample_load_application.retire_previous_sample(
            skip_layers=(layer,),
            include_untracked=True,
        )
        single_marker_id = channel_sibling_marker_id_for(
            source_path,
            channel_conventions=active_conventions,
            sibling_paths=channel_siblings,
        )
        convention = self._sample_load_application.active_convention()
        channel_paths = channel_siblings or (source_path,)
        convention_marker = (
            read_convention_stains(convention, tuple(p.name for p in channel_paths))[
                channel_paths.index(source_path)
            ]
            if convention is not None
            else None
        )
        if single_marker_id is not None and convention_marker == single_marker_id:
            inferred_marker_ids: tuple[str | None, ...] = (single_marker_id,)
        else:
            inferred_marker_ids = (None,)
        loaded = LoadedSample(
            image_layer=layer,
            image_layers=(layer,),
            calibration=pixel_size.calibration,
            source_paths=(source_path,),
            sample_id_suggestion=source_path.stem,
            channels=channels_from_marker_ids(inferred_marker_ids),
            pixel_size_unavailable=pixel_size.unavailable,
        )
        if self._viewer_layer_controller is not None:
            self._viewer_layer_controller.adopt_existing_layer(
                layer,
                transaction=LayerTransaction.READER_LAYER_ADOPTION,
                role="image",
            )
        self._sample_load_application.apply_loaded_sample(loaded)

    def _show_convention_that_read(self, picked: Any, in_force: Any) -> None:
        """Show the convention channel files were read under when the picked one gave way.

        A picked convention that reads none of the opened file names leaves
        the stains to the convention that pairs the files; the convention
        list then shows that one.
        """

        if picked is not None and in_force is not None and in_force.name != picked.name:
            self._sample_load_application.show_convention_in_force(in_force)

    def load_channel_sibling_drag_drop_sample(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        outcome = self._prepare_sample_change(
            "load channel sibling TIFFs",
            continuation=lambda: self._load_channel_sibling_after_guard(
                source_path=source_path,
                dropped_layer=dropped_layer,
            ),
            cancellation=lambda: self.remove_layer_if_present(dropped_layer),
        )
        if outcome == "cancel":
            self.remove_layer_if_present(dropped_layer)
            return
        if outcome != "proceed":
            return
        self._load_channel_sibling_after_guard(
            source_path=source_path,
            dropped_layer=dropped_layer,
        )

    def _load_channel_sibling_after_guard(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        picked = self._sample_load_application.active_convention()
        loader = ChannelSiblingTiffLoader(
            channel_conventions=self._sample_load_application.active_conventions(),
            picked_convention=picked,
        )
        # Channel files whose pixel-size metadata is present but cannot be
        # read are still read as one image, with no calibration. It opens as
        # every way in opens it: the Load images tab settles its pixel size
        # from the files, finds none, and asks for one, saying why. It is
        # measured only at a value a person enters for it.
        read = loader.read((source_path,))
        self._show_convention_that_read(
            picked, loader.convention_in_force((source_path,))
        )
        self.insert_suppression += 1
        try:
            loaded = add_sample_layers(
                self._sample_load_application.sample_load_viewer(),
                read,
                marker_colormaps=self._sample_load_application.current_marker_colormaps(),
                marker_gamma=self._sample_load_application.current_marker_gamma(),
                marker_contrast_percentiles=(
                    self._sample_load_application.current_marker_contrast_percentiles()
                ),
            )
        finally:
            self.insert_suppression -= 1
        self._sample_load_application.retire_previous_sample(
            skip_layers=loaded.image_layers,
            include_untracked=True,
        )
        self.remove_layer_if_present(dropped_layer)
        self._sample_load_application.apply_loaded_sample(loaded)

    def queue_channel_sibling_drag_drop_sample(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        QTimer.singleShot(
            0,
            lambda: self.load_channel_sibling_drag_drop_sample_safe(
                source_path=source_path,
                dropped_layer=dropped_layer,
            ),
        )

    def load_channel_sibling_drag_drop_sample_safe(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        try:
            self.load_channel_sibling_drag_drop_sample(
                source_path=source_path,
                dropped_layer=dropped_layer,
            )
        except (ValueError, OSError, CiliaScopeError) as err:
            # Damaged pixel-size metadata is read as no pixel size, and the
            # image opens and asks for one. A file that cannot be read as an
            # image is said on the Source error line rather than left to
            # escape into the event loop.
            self._sample_load_application.fail(user_facing_failure("Load", err))

    def load_packed_overlay_drag_drop_sample(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        outcome = self._prepare_sample_change(
            "load a packed overlay",
            continuation=lambda: self._load_packed_overlay_after_guard(
                source_path=source_path,
                dropped_layer=dropped_layer,
            ),
            cancellation=lambda: self.remove_layer_if_present(dropped_layer),
        )
        if outcome == "cancel":
            self.remove_layer_if_present(dropped_layer)
            return
        if outcome != "proceed":
            return
        self._load_packed_overlay_after_guard(
            source_path=source_path,
            dropped_layer=dropped_layer,
        )

    def _load_packed_overlay_after_guard(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        loader = PackedChannelTiffLoader(
            channel_conventions=self._sample_load_application.active_conventions(),
        )
        read = loader.read((source_path,))
        self.insert_suppression += 1
        try:
            loaded = add_sample_layers(
                self._sample_load_application.sample_load_viewer(),
                read,
            )
        finally:
            self.insert_suppression -= 1
        self._sample_load_application.retire_previous_sample(
            skip_layers=loaded.image_layers,
            include_untracked=True,
        )
        self.remove_layer_if_present(dropped_layer)
        self._sample_load_application.apply_loaded_sample(loaded)

    def queue_packed_overlay_drag_drop_sample(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        QTimer.singleShot(
            0,
            lambda: self.load_packed_overlay_drag_drop_sample_safe(
                source_path=source_path,
                dropped_layer=dropped_layer,
            ),
        )

    def load_packed_overlay_drag_drop_sample_safe(
        self,
        *,
        source_path: Path,
        dropped_layer: Any,
    ) -> None:
        try:
            self.load_packed_overlay_drag_drop_sample(
                source_path=source_path,
                dropped_layer=dropped_layer,
            )
        except (ValueError, OSError, CiliaScopeError) as err:
            # Damaged pixel-size metadata is read as no pixel size, and the
            # overlay opens and asks for one. A file that cannot be read as
            # an image is said on the Source error line rather than left to
            # escape into the event loop.
            self._sample_load_application.fail(user_facing_failure("Load", err))

    def remove_layer_if_present(self, layer: Any) -> None:
        if self._viewer_layer_controller is not None:
            self._viewer_layer_controller.remove_layer(
                layer,
                transaction=LayerTransaction.USER_LAYER_EDIT,
                reason="remove dropped reader layer",
                missing_ok=True,
            )
            return
        try:
            self._viewer.layers.remove(layer)
        except ValueError:
            pass

    def _clear_histories_for_removed_layer(self, removed_layer: Any) -> None:
        self._smart_add_coordinator.clear_preview_layer_reference_if(removed_layer)
        self._nucleus_object_editor.clear_for_removed_layer(removed_layer)
        if same_layer(removed_layer, self._nucleus_object_overlay.layer):
            self._nucleus_object_overlay.clear_removed_layer_reference()
        if same_layer(removed_layer, self._cilium_overlap_overlay.layer):
            self._cilium_overlap_overlay.clear_removed_layer_reference()
        edit_session = self._edit_session_coordinator()
        if edit_session is not None:
            edit_session.session.clear_history_for_layer(removed_layer)
        self._instance_edit_section.clear_history_for_layer(removed_layer)
        self._linking_section.clear_history_for_layer(removed_layer)
        self._basal_body_section.clear_history_for_layer(removed_layer)
        self._closed_contour_section.clear_history_for_layer(removed_layer)
        self._brush_recorder.clear_history_for_layer(removed_layer)
        self._smart_add_coordinator.clear_history_for_layer(removed_layer)
        self._livewire_tool.clear_history_for_layer(removed_layer)
        self._refresh_workspace_undo_button()

    def _disconnect_mask_events(self) -> None:
        self._disconnect_mask_events_callback()

    def _disconnect_nucleus_mask_events(self) -> None:
        self._disconnect_nucleus_mask_events_callback()

    def _refresh_sample_bound_sections(self) -> None:
        self._refresh_load_tab_channel_roster()
        self._run_section.refresh_controls()
        self._linking_section.refresh_controls()
        self._basal_body_section.refresh_controls()
        self._instance_edit_section.on_schema_selected()
        self._get_export_section().on_schema_selected()
        self._refresh_save_empty_state()
        self._mask_coordinator.refresh_workflow_summary()

    def _refresh_load_tab_channel_roster(self) -> None:
        """Rebuild the Load-tab channel roster from the current layer set.

        A napari-side image-layer removal reduces ``state.image_layers``; the
        roster of per-channel rows must follow so it never lists a channel the
        viewer no longer holds. Repopulating from the reduced layer set also
        re-surfaces the unassigned-channel rows for whatever remains.
        """
        section = self._sample_loader_section
        if section is None:
            return
        controller = self._viewer_layer_controller
        if controller is not None and controller.current_transaction in (
            LayerTransaction.SAMPLE_RETIREMENT,
            LayerTransaction.SAMPLE_LOAD,
        ):
            # A sample swap retires every channel layer in turn. Repopulating
            # the roster mid-teardown would re-index the layers still being
            # removed and rename them to the wrong marker. The incoming sample
            # rebuilds the roster itself, so it only follows a user-initiated
            # single-channel removal here.
            return
        populate = getattr(section, "populate_channel_markers", None)
        if callable(populate):
            populate()
        populate_unassigned = getattr(
            section, "_populate_unassigned_channel_rows", None
        )
        if callable(populate_unassigned):
            populate_unassigned()


def loaded_sample_from_existing_layers(
    candidates: list[tuple[Path, object]],
    *,
    channel_conventions: tuple[Any, ...] | None = None,
    picked_convention: Any = None,
) -> tuple[LoadedSample, Any]:
    """The sample formed by images napari's reader already opened.

    Returns it with the naming convention its channel stains were read
    under: ``picked_convention`` when that reads the file names, otherwise
    the convention that pairs the files, and ``None`` when the files are not
    the paired channel files of one image. Files whose pixel-size metadata
    cannot be read form a sample with no calibration. Raises
    :class:`UnreadableImageFile` for a file that cannot be read as an image.
    """

    path_to_layer = {path: layer for path, layer in candidates}
    paths = tuple(path for path, _layer in candidates)
    if len(paths) > 1:
        loader = ChannelSiblingTiffLoader(
            channel_conventions=channel_conventions,
            picked_convention=picked_convention,
        )
        try:
            # Channel files whose pixel-size metadata cannot be read are
            # described with no calibration, as reading them gives.
            metadata = loader.metadata(paths, refuse_unreadable_pixel_size=False)
        except (ValueError, OSError):
            # Not the channel files of one image.
            metadata = None
        if metadata is not None and set(metadata.source_paths) == set(paths):
            ordered_paths = tuple(metadata.source_paths)
            image_layers = tuple(path_to_layer[path] for path in ordered_paths)
            _reset_existing_image_layer_contrast(image_layers)
            return (
                LoadedSample(
                    image_layer=image_layers[0],
                    image_layers=image_layers,
                    calibration=metadata.calibration,
                    source_paths=ordered_paths,
                    sample_id_suggestion=metadata.sample_id_suggestion,
                    channels=metadata.channels,
                    pixel_size_unavailable=metadata.pixel_size_unavailable,
                ),
                loader.convention_in_force(paths),
            )

    # The pixel size every way in asks for. Sources that contradict each
    # other, and metadata that cannot be read, give no value here, and the
    # Load images tab asks the person for one, saying why the metadata
    # cannot be read where it cannot.
    pixel_size = files_calibration(paths, channel_conventions=channel_conventions)
    image_layers = tuple(layer for _path, layer in candidates)
    _reset_existing_image_layer_contrast(image_layers)
    inferred_marker_ids = tuple(
        channel_sibling_marker_id_for(
            path,
            channel_conventions=channel_conventions,
        )
        for path in paths
    )
    sample_id = paths[0].stem if len(paths) == 1 else paths[0].parent.name
    return (
        LoadedSample(
            image_layer=image_layers[0],
            image_layers=image_layers,
            calibration=pixel_size.calibration,
            source_paths=paths,
            sample_id_suggestion=sample_id,
            channels=channels_from_marker_ids(inferred_marker_ids),
            pixel_size_unavailable=pixel_size.unavailable,
        ),
        None,
    )


def _reset_existing_image_layer_contrast(image_layers: tuple[object, ...]) -> None:
    for layer in image_layers:
        reset = getattr(layer, "reset_contrast_limits", None)
        if callable(reset):
            reset()
