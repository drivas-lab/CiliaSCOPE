"""Shared mechanics for Link and Basal review-ID badge overlays."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.layers.points import (
    BADGE_TEXT_SIZE_PX,
    REVIEW_ID_TEXT_FILL_OFFSETS,
    REVIEW_ID_TEXT_SIZE_PX,
    add_points_layer,
    badge_text_spec,
    outlined_badge_text_payload,
    repeated_badge_text_payload,
    set_point_border_color,
    set_sliced_layer_data,
    set_point_border_width,
    set_point_face_color,
)
from ciliascope_napari.shared.overlays import review_overlay_primitives

_LAYER_SETTER_EXCEPTIONS = (AttributeError, RuntimeError, ReferenceError, TypeError)

TextPayloadKind = Literal["outline", "fill"]


def add_transient_points_layer(
    *,
    viewer: Any,
    viewer_layer_controller: Any | None,
    data: Any,
    size: float,
    face_color: tokens.CanvasColor,
    border_color: tokens.CanvasColor,
    border_width: float | None,
    name: str,
    reason: str,
) -> Any:
    if viewer_layer_controller is None:
        return add_points_layer(
            viewer,
            data,
            size=size,
            face_color=face_color,
            border_color=border_color,
            border_width=border_width,
            name=name,
        )

    from ciliascope_napari.shared.viewer.viewer_layer_controller import LayerTransaction

    layer = viewer_layer_controller.add_points_layer(
        data,
        size=size,
        name=name,
        transaction=LayerTransaction.TRANSIENT_OVERLAY,
        reason=reason,
    )
    set_point_face_color(layer, face_color)
    set_point_border_color(layer, border_color)
    if border_width is not None:
        set_point_border_width(layer, border_width)
    return layer


def add_transient_shapes_layer(
    *,
    viewer: Any,
    viewer_layer_controller: Any | None,
    data: Any,
    shape_type: str,
    edge_width: float,
    edge_color: Any,
    face_color: Any,
    name: str,
    reason: str,
) -> Any:
    if viewer_layer_controller is None:
        return viewer.add_shapes(
            data,
            shape_type=shape_type,
            edge_width=edge_width,
            edge_color=edge_color,
            face_color=face_color,
            name=name,
        )

    from ciliascope_napari.shared.viewer.viewer_layer_controller import LayerTransaction

    return viewer_layer_controller.add_shapes_layer(
        data,
        shape_type=shape_type,
        edge_width=edge_width,
        edge_color=edge_color,
        face_color=face_color,
        name=name,
        transaction=LayerTransaction.TRANSIENT_OVERLAY,
        reason=reason,
    )


def remove_transient_layer(
    *,
    viewer: Any,
    viewer_layer_controller: Any | None,
    layer: Any,
    reason: str,
    fallback_name: str | None = None,
) -> None:
    if viewer_layer_controller is not None:
        from ciliascope_napari.shared.viewer.viewer_layer_controller import LayerTransaction

        removed = viewer_layer_controller.remove_layer(
            layer,
            transaction=LayerTransaction.TRANSIENT_OVERLAY,
            reason=reason,
            missing_ok=True,
        )
        if removed is None and fallback_name is not None:
            viewer_layer_controller.remove_layer(
                fallback_name,
                transaction=LayerTransaction.TRANSIENT_OVERLAY,
                reason=reason,
                missing_ok=True,
            )
        return

    try:
        viewer.layers.remove(layer)
    except (ValueError, KeyError):
        if fallback_name is None:
            return
        try:
            viewer.layers.remove(fallback_name)
        except (ValueError, KeyError, TypeError):
            return


def set_metadata_role(layer: Any, role: str) -> None:
    try:
        layer.metadata["ciliascope_layer_role"] = role
    except _LAYER_SETTER_EXCEPTIONS:
        return


def set_layer_visible(layer: Any, visible: bool) -> None:
    try:
        layer.visible = visible
    except _LAYER_SETTER_EXCEPTIONS:
        return


def hide_layers_and_move_active(
    *,
    viewer: Any,
    layers: Sequence[Any | None],
    fallback_layer: Any | None,
) -> None:
    for layer in layers:
        if layer is not None:
            set_layer_visible(layer, False)
    review_overlay_primitives.move_active_layer_off_hidden(
        viewer,
        tuple(layers),
        fallback_layer,
    )


def show_existing_layers(layers: Sequence[Any | None]) -> None:
    for layer in layers:
        if layer is not None:
            set_layer_visible(layer, True)


def marker_color_signature(
    marker_ids: Sequence[str],
    *,
    load_preferences: Callable[[], Any],
) -> tuple[tuple[str, tuple[object, ...]], ...]:
    marker_colors = load_preferences().resolved_channel_marker_colors(tuple(marker_ids))
    return tuple(
        (marker_id, tuple(marker_colors.get(marker_id, ())))
        for marker_id in marker_ids
    )


def single_marker_color_signature(
    marker_id: str,
    *,
    load_preferences: Callable[[], Any],
) -> tuple[object, ...]:
    return marker_color_signature(
        (marker_id,),
        load_preferences=load_preferences,
    )[0][1]


def refresh_badge_text_layer(
    *,
    viewer: Any,
    viewer_layer_controller: Any | None,
    current_layer: Any | None,
    data: np.ndarray,
    labels: list[str],
    payload_kind: TextPayloadKind,
    active: bool,
    name: str,
    reason: str,
    remove_reason: str | None = None,
    text_color: tokens.CanvasColor,
    text_size: int = REVIEW_ID_TEXT_SIZE_PX,
    metadata_role: str | None = None,
    rebuild: bool = False,
    remove_layer: Callable[[Any, str], None],
    text_anchor: str = "center",
    offset_scale: float = 1.0,
) -> Any | None:
    """Create, update or remove one layer of a review tab's ID labels.

    The labels keep ``text_size`` screen pixels at every zoom. The repeated
    copies that draw the outline or thicken the fill sit a set number of
    screen pixels apart; ``offset_scale`` is data units per screen pixel at
    the camera's zoom.
    """
    resolved_remove_reason = reason if remove_reason is None else remove_reason
    if not active:
        if current_layer is not None:
            remove_layer(current_layer, resolved_remove_reason)
        return None

    if payload_kind == "outline":
        text_data, text_labels = outlined_badge_text_payload(data, labels, offset_scale)
    else:
        text_data, text_labels = repeated_badge_text_payload(
            data,
            labels,
            REVIEW_ID_TEXT_FILL_OFFSETS,
            offset_scale,
        )
    if len(text_labels) == 0:
        if current_layer is not None:
            remove_layer(current_layer, resolved_remove_reason)
        return None

    if rebuild and current_layer is not None:
        remove_layer(current_layer, resolved_remove_reason)
        current_layer = None
    if current_layer is not None and len(getattr(current_layer, "data", ())) != len(
        text_data
    ):
        remove_layer(current_layer, resolved_remove_reason)
        current_layer = None

    if current_layer is None:
        current_layer = add_transient_points_layer(
            viewer=viewer,
            viewer_layer_controller=viewer_layer_controller,
            data=text_data,
            size=1.0,
            face_color=tokens.transparent,
            border_color=tokens.transparent,
            border_width=0.0,
            name=name,
            reason=reason,
        )
        if metadata_role is not None:
            set_metadata_role(current_layer, metadata_role)
    else:
        set_sliced_layer_data(current_layer, text_data)
        current_layer.name = name

    current_layer.features = {
        "label": np.asarray(text_labels, dtype=object),
    }
    current_layer.text = badge_text_spec(
        string_feature="label",
        color=text_color,
        size=text_size,
        anchor=text_anchor,
        scaling=False,
    )
    set_layer_visible(current_layer, True)
    return current_layer


def apply_id_points_layer(
    *,
    viewer: Any,
    viewer_layer_controller: Any | None,
    current_layer: Any | None,
    data: np.ndarray,
    name: str,
    labels: Sequence[str],
    feature_extras: dict[str, Sequence[object]],
    face_colors: Sequence[tokens.CanvasColor],
    symbols: Sequence[str],
    active: bool,
    text_size: int = BADGE_TEXT_SIZE_PX,
    reason: str,
) -> Any:
    """Create or update the review-ID points layer and apply badge styling.

    Owns the styling sequence shared by the link and basal review-ID
    overlays: layer features (label plus per-overlay extra columns), the
    transparent badge text spec, per-point face colors and symbols, the
    transparent point border, and active-state visibility. Callers supply
    the per-overlay data (which symbol, which feature columns, which face
    colors); this function owns only the assignment order.
    """
    if current_layer is None:
        current_layer = add_transient_points_layer(
            viewer=viewer,
            viewer_layer_controller=viewer_layer_controller,
            data=data,
            size=1.0,
            face_color=tokens.transparent,
            border_color=tokens.transparent,
            border_width=0.0,
            name=name,
            reason=reason,
        )
    else:
        set_sliced_layer_data(current_layer, data)
        current_layer.name = name

    features: dict[str, np.ndarray] = {"label": np.asarray(labels, dtype=object)}
    for key, values in feature_extras.items():
        features[key] = np.asarray(values, dtype=object)
    current_layer.features = features

    current_layer.text = badge_text_spec(
        string_feature="label",
        color=tokens.transparent,
        size=text_size,
    )
    current_layer.face_color = [tokens.as_napari_color(color) for color in face_colors]
    set_point_border_color(current_layer, tokens.transparent)
    current_layer.symbol = list(symbols)
    set_layer_visible(current_layer, active)
    return current_layer
