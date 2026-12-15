"""napari Points-layer helpers: creation, styling, data replacement and badge text."""

from __future__ import annotations

from typing import Any

import numpy as np

from ciliascope_napari.shared.chrome import visual_tokens as tokens

ColorToken = tokens.CanvasColor

# Font size of the transparent text on a badge's points layer, in screen
# pixels at zoom 1; that text scales with zoom like the badge it sits on.
BADGE_TEXT_SIZE_PX = 18
# Font size of a review tab's visible ID labels, in screen pixels at every
# zoom. A label that grew with zoom was a third of the canvas wide at the
# zoom a single cilium is reviewed at, and too small to read across a field.
REVIEW_ID_TEXT_SIZE_PX = 15

# Offsets, in screen pixels, of the synthetic text stroke. napari exposes
# text size and colour through TextManager, but not a glyph outline, so the
# label is repeated around its anchor in the dark outline colour. The
# labels keep one screen size, so their offsets are given in screen pixels
# and converted to data units at the camera's zoom.
BADGE_TEXT_OUTLINE_OFFSET_PX = 1.0
BADGE_TEXT_OUTLINE_OFFSETS: tuple[tuple[float, float], ...] = (
    (-BADGE_TEXT_OUTLINE_OFFSET_PX, -BADGE_TEXT_OUTLINE_OFFSET_PX),
    (-BADGE_TEXT_OUTLINE_OFFSET_PX, 0.0),
    (-BADGE_TEXT_OUTLINE_OFFSET_PX, BADGE_TEXT_OUTLINE_OFFSET_PX),
    (0.0, -BADGE_TEXT_OUTLINE_OFFSET_PX),
    (0.0, BADGE_TEXT_OUTLINE_OFFSET_PX),
    (BADGE_TEXT_OUTLINE_OFFSET_PX, -BADGE_TEXT_OUTLINE_OFFSET_PX),
    (BADGE_TEXT_OUTLINE_OFFSET_PX, 0.0),
    (BADGE_TEXT_OUTLINE_OFFSET_PX, BADGE_TEXT_OUTLINE_OFFSET_PX),
)
# The light fill is drawn a few times a fraction of a screen pixel apart,
# which thickens the strokes of a small font.
REVIEW_ID_TEXT_FILL_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.4, 0.0),
    (0.4, 0.0),
    (0.0, -0.4),
    (0.0, 0.4),
)


def repeated_badge_text_payload(
    data: np.ndarray,
    labels: list[str],
    offsets: tuple[tuple[float, float], ...],
    offset_scale: float = 1.0,
) -> tuple[np.ndarray, list[str]]:
    """Repeat each label at every offset; ``offset_scale`` converts offsets to data units."""

    if len(labels) == 0:
        return np.empty((0, 2), dtype=np.float64), []
    points = np.asarray(data, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(
            f"badge text payload requires an (N, 2+) points array; got shape {points.shape!r}"
        )
    if len(points) != len(labels):
        raise ValueError(
            "badge text payload requires one label per point; "
            f"got {len(labels)} labels for {len(points)} points"
        )
    repeated_points: list[np.ndarray] = []
    repeated_labels: list[str] = []
    for row_offset, col_offset in offsets:
        shifted = points.copy()
        shifted[:, 0] += row_offset * offset_scale
        shifted[:, 1] += col_offset * offset_scale
        repeated_points.append(shifted)
        repeated_labels.extend(labels)
    return np.concatenate(repeated_points, axis=0), repeated_labels


def outlined_badge_text_payload(
    data: np.ndarray,
    labels: list[str],
    offset_scale: float = 1.0,
) -> tuple[np.ndarray, list[str]]:
    return repeated_badge_text_payload(
        data, labels, BADGE_TEXT_OUTLINE_OFFSETS, offset_scale
    )


def add_points_layer(
    viewer,
    data,
    *,
    size: float,
    face_color: ColorToken,
    border_color: ColorToken,
    border_width: float | None = None,
    name: str,
):
    """Create a Points layer across napari keyword-renames.

    napari 0.7 names the point outline ``border_color``; earlier napari
    called it ``edge_color``. Passing either spelling as a viewer keyword
    breaks under the other API, so the layer is created with the stable
    arguments and then styled through whichever attribute exists.
    """
    layer = viewer.add_points(data, size=size, name=name)
    set_point_face_color(layer, face_color)
    set_point_border_color(layer, border_color)
    if border_width is not None:
        set_point_border_width(layer, border_width)
    return layer


def set_sliced_layer_data(layer: Any, data: Any) -> None:
    """Replace a Points or Vectors layer's data and re-slice it straight away.

    napari re-slices a layer on a data change only while the layer is
    visible: ``Layer.refresh`` skips ``set_view_slice`` for a hidden layer,
    and with asynchronous slicing it defers the slice even for a visible
    one. Points and Vectors draw through view arrays that index ``data``
    with the view indices of the last slice, so a layer that loses entries
    while hidden keeps indices past its new end. The canvas reads those
    view arrays on every colour, size or width change, and the read then
    fails with ``IndexError: index N is out of bounds for axis 0 with size
    N``. Slicing right after the assignment keeps the view indices inside
    the new data whether or not the layer is shown; napari re-slices again
    on its own when a hidden layer is shown.
    """
    layer.data = data
    layer.set_view_slice()


def badge_text_spec(
    *,
    string_feature: str,
    color: ColorToken | list,
    size: int = BADGE_TEXT_SIZE_PX,
    anchor: str = "center",
    scaling: bool = True,
) -> dict[str, Any]:
    """Return a napari ``Points.text`` dict for instance-id badge text.

    All overlay badges in the link and basal sections share the same
    contract: text is read from a per-point feature column, anchored at
    the badge center, and rendered in the supplied colour. With
    ``scaling`` the glyphs grow with zoom (``size`` is in screen pixels at
    zoom 1); without it they keep ``size`` screen pixels at every zoom.
    `color` accepts either a single token (uniform colour for the whole
    layer) or a per-point list of RGBA tuples / lists -- the per-point
    form is what the channel-aware contrast wiring uses to give cilium
    badges and nucleus badges their own contrast colour.
    """
    if isinstance(color, list):
        color_payload: object = [
            list(entry) if not isinstance(entry, str) else entry
            for entry in color
        ]
    else:
        color_payload = tokens.as_napari_color(color)
    return {
        "string": string_feature,
        "size": size,
        "color": color_payload,
        "anchor": anchor,
        "scaling": scaling,
    }


def _color_for_napari(color: ColorToken) -> ColorToken | list[float]:
    return tokens.as_napari_color(color)


_POINT_SETTER_EXCEPTIONS = (
    AttributeError,
    RuntimeError,
    ReferenceError,
    TypeError,
    ValueError,
)


def set_point_face_color(layer: Any, color: ColorToken) -> None:
    if not hasattr(layer, "face_color"):
        return
    value = _color_for_napari(color)
    try:
        layer.face_color = value
    except _POINT_SETTER_EXCEPTIONS:
        return


def set_point_border_color(layer: Any, color: ColorToken) -> None:
    value = _color_for_napari(color)
    for attr in ("border_color", "edge_color"):
        if not hasattr(layer, attr):
            continue
        try:
            setattr(layer, attr, value)
            return
        except _POINT_SETTER_EXCEPTIONS:
            continue


def set_point_border_width(layer: Any, width: float) -> None:
    for attr in ("border_width", "edge_width"):
        if not hasattr(layer, attr):
            continue
        try:
            setattr(layer, attr, width)
            return
        except _POINT_SETTER_EXCEPTIONS:
            continue
