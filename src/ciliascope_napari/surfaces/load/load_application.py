"""Loaded-sample viewer layer application boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ciliascope.contracts.channels import SpecOverrides
from ciliascope.io.source.loaders import logical_channel_layer_paths
from ciliascope.knowledge.channels.input_bindings import cilium_channel_name_kept
from ciliascope_napari.shared.debug.session_log import (
    log_layer_inventory,
    log_loaded_sample_semantics,
    log_retire_decision,
    log_sample_load_phase,
    log_state_sample_semantics,
)
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
    ViewerLayerController,
)


class _SampleLoadViewerAdapter:
    """Duck-typed viewer surface for core sample loaders."""

    def __init__(
        self,
        viewer: Any,
        controller: Callable[[], ViewerLayerController | None],
    ) -> None:
        self._viewer = viewer
        self._controller = controller

    def add_image(self, data: Any, **kwargs: Any) -> Any:
        controller = self._controller()
        if controller is None:
            return self._viewer.add_image(data, **kwargs)
        return controller.add_image_layer(
            data,
            transaction=LayerTransaction.SAMPLE_LOAD,
            reason="raw sample load",
            **kwargs,
        )


@dataclass(frozen=True)
class SampleLoadApplicationController:
    viewer: Any
    viewer_layer_controller: Callable[[], ViewerLayerController | None]

    def sample_load_viewer(self) -> object:
        return _SampleLoadViewerAdapter(
            self.viewer,
            self.viewer_layer_controller,
        )

    def add_image_layer(
        self,
        data: Any,
        *,
        name: Any,
        transaction: LayerTransaction,
        **kwargs: Any,
    ) -> Any:
        controller = self.viewer_layer_controller()
        if controller is not None:
            return controller.add_image_layer(
                data,
                name=name,
                transaction=transaction,
                **kwargs,
            )
        kwargs.pop("reason", None)
        return self.viewer.add_image(data, name=name, **kwargs)

    def add_labels_layer(
        self,
        data: Any,
        *,
        name: str,
        transaction: LayerTransaction,
        schema_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        controller = self.viewer_layer_controller()
        if controller is not None:
            return controller.add_labels_layer(
                data,
                name=name,
                transaction=transaction,
                schema_id=schema_id,
                **kwargs,
            )
        kwargs.pop("reason", None)
        return self.viewer.add_labels(data, name=name, **kwargs)

    def remove_layer(
        self,
        layer: Any,
        *,
        transaction: LayerTransaction,
        reason: str,
    ) -> Any | None:
        controller = self.viewer_layer_controller()
        if controller is not None:
            return controller.remove_layer(
                layer,
                transaction=transaction,
                reason=reason,
                missing_ok=True,
            )
        try:
            self.viewer.layers.remove(layer)
        except ValueError:
            return None
        return layer

    def clear_layers(
        self,
        *,
        transaction: LayerTransaction,
        reason: str,
    ) -> tuple[Any, ...]:
        controller = self.viewer_layer_controller()
        if controller is not None:
            return controller.clear_layers(transaction=transaction, reason=reason)
        # Remove each layer individually over a fixed snapshot rather than
        # calling ``layers.clear()``. napari's ``clear`` is a
        # ``while self: pop()`` loop; if the protected-instance-mask guard
        # re-adds a canonical layer in response to its removal, that loop
        # never empties and hangs. Iterating a fixed list also lets the guard
        # do its job: a generic clear is not a sample retirement, so a
        # protected mask is re-added and survives rather than being torn down.
        removed: list[Any] = []
        for layer in tuple(self.viewer.layers):
            try:
                self.viewer.layers.remove(layer)
            except ValueError:
                continue
            if not any(existing is layer for existing in self.viewer.layers):
                removed.append(layer)
        return tuple(removed)

    def discard_loaded_sample(self, loaded: Any) -> tuple[object, ...]:
        """Remove layers created by a load that failed validation."""
        removed: list[object] = []
        for layer in tuple(getattr(loaded, "image_layers", ())):
            discarded = self.remove_layer(
                layer,
                transaction=LayerTransaction.SAMPLE_RETIREMENT,
                reason="discard failed sample load",
            )
            if discarded is not None:
                removed.append(discarded)
        return tuple(removed)

    def retire_previous_sample(
        self,
        *,
        image_layers: tuple[object, ...],
        mask_layer: object | None,
        nucleus_mask_layer: object | None,
        skip_layers: tuple[object, ...],
        include_untracked: bool = False,
        started: Callable[[], None],
        finished: Callable[[], None],
    ) -> tuple[object, ...]:
        to_remove: list[object] = []
        for previous in image_layers:
            if previous is None or previous in skip_layers:
                continue
            to_remove.append(previous)
        if mask_layer is not None and mask_layer not in skip_layers:
            to_remove.append(mask_layer)
        if nucleus_mask_layer is not None and nucleus_mask_layer not in skip_layers:
            to_remove.append(nucleus_mask_layer)
        if include_untracked:
            for layer in tuple(getattr(self.viewer, "layers", ())):
                if layer in skip_layers or layer in to_remove:
                    continue
                if _looks_like_user_sample_layer(layer):
                    to_remove.append(layer)
        removed: list[object] = []
        log_layer_inventory(self.viewer, "retire:before")
        log_retire_decision(
            include_untracked=include_untracked,
            mask_layer=mask_layer,
            nucleus_mask_layer=nucleus_mask_layer,
            skip_layers=skip_layers,
            image_layers=image_layers,
            to_remove=to_remove,
        )
        started()
        try:
            for layer in to_remove:
                retired = self.remove_layer(
                    layer,
                    transaction=LayerTransaction.SAMPLE_RETIREMENT,
                    reason="retire previous sample",
                )
                if retired is not None:
                    removed.append(retired)
        finally:
            finished()
        log_layer_inventory(self.viewer, "retire:after")
        return tuple(removed)

    def apply_loaded_sample(
        self,
        loaded: Any,
        *,
        state: Any,
        clear_error: Callable[[], None],
        discover_and_apply_pixel_size_calibration: Callable[[Any], None],
        show_pixel_size_recovery_ui: Callable[[bool], None],
        clear_summary: Callable[[], None],
        apply_layer_names_from_state: Callable[[], None],
        apply_annotation_manifest_annotator_claim: Callable[[], None],
        populate_unassigned_channel_rows: Callable[[], None],
        emit_sample_loaded: Callable[[tuple[Any, ...], Any], None],
    ) -> None:
        log_loaded_sample_semantics(loaded, stage="pre-apply")
        state.identity.apply_fresh_load(
            sample_id=loaded.sample_id_suggestion,
            source_paths=tuple(loaded.source_paths),
            channel_marker_assignments=loaded.channels.assignments,
        )
        state.channel_layer_paths = tuple(
            getattr(loaded, "channel_layer_paths", None)
            or logical_channel_layer_paths(
                tuple(loaded.source_paths),
                image_layer_count=len(tuple(loaded.image_layers)),
                source_plane_indices=getattr(loaded, "source_plane_indices", None),
            )
        )
        state.pixel_size.apply_fresh_load(loaded.calibration)
        state.image_layer = loaded.image_layer
        state.image_layers = tuple(loaded.image_layers)
        state.replace_channels(loaded.channels)
        # An image opened from its files starts from its own overrides: none
        # carried over from the image open before, the channel named for it
        # as the one the cilium model reads while that channel still carries
        # a cilium stain, and its opt-out of basal-body suggestions.
        state.spec_overrides = SpecOverrides(
            cilium_bootstrap_channel_index=cilium_channel_name_kept(
                loaded.channels,
                state.marker_library(),
                getattr(loaded, "cilium_model_channel", None),
            ),
            basal_body_suggestion_disabled=bool(
                getattr(loaded, "basal_body_suggestion_disabled", False)
            ),
        )
        state.overlay_derived = bool(getattr(loaded, "overlay_derived", False))
        state.overlay_source_plane_indices = getattr(
            loaded, "source_plane_indices", None
        )
        state.overlay_source_plane_count = getattr(
            loaded, "source_plane_count", None
        )
        state.schema = None
        state.layers.clear_after_cancel()
        state.clear_object_annotation_state()
        state.link.clear()
        state.basal_body.clear()
        state.prediction.clear_all()
        state.cilium_polylines = ()

        clear_error()
        discover_and_apply_pixel_size_calibration(loaded)
        log_state_sample_semantics(state, stage="post-apply")
        log_sample_load_phase("before", "pixel-size-recovery-ui")
        show_pixel_size_recovery_ui(state.pixel_size.value is None)
        log_sample_load_phase("after", "pixel-size-recovery-ui")
        log_sample_load_phase("before", "summary-clearing")
        clear_summary()
        log_sample_load_phase("after", "summary-clearing")
        log_sample_load_phase("before", "layer-name-application")
        apply_layer_names_from_state()
        log_sample_load_phase("after", "layer-name-application")
        log_sample_load_phase("before", "annotator-claim-application")
        apply_annotation_manifest_annotator_claim()
        log_sample_load_phase("after", "annotator-claim-application")
        log_sample_load_phase("before", "unassigned-channel-row-population")
        populate_unassigned_channel_rows()
        log_sample_load_phase("after", "unassigned-channel-row-population")
        log_sample_load_phase("before", "sample-loaded-signal")
        emit_sample_loaded(tuple(loaded.source_paths), loaded.calibration)
        log_sample_load_phase("after", "sample-loaded-signal")
        log_sample_load_phase("before", "layer-inventory")
        log_layer_inventory(self.viewer, "post-sample-load")
        log_sample_load_phase("after", "layer-inventory")


def _looks_like_user_sample_layer(layer: object) -> bool:
    metadata = getattr(layer, "metadata", {}) or {}
    role = metadata.get("ciliascope_layer_role")
    if isinstance(role, str) and role.startswith("derived-"):
        return False
    class_name = layer.__class__.__name__
    if class_name in {"Image", "Labels"}:
        return True
    if hasattr(layer, "reset_contrast_limits"):
        return True
    return False
