"""Mask schema section for the annotation dock widget.

This UI intentionally exposes only instance-style schemas for manual
annotation and correction inside napari. That is narrower than the full
training-data surface of the project: semantic/binary masks may still be
materialized later for training jobs through importers or dataset-build
steps. Future readers should not infer from this widget alone that the
project intends to train only on instance masks.

The section is constructed as an unparented QWidget so the rest of the
plugin holds a single ``MaskSchemaSection`` instance; it is never added
to a layout, and the Annotate widget defensively calls ``setVisible(False)``
on it during tab build to prevent Qt from rendering it as an orphan
top-level window. The schema combo is consumed as a state-carrier by
callers (target routing, Save for training's inline cilium-primary action)
that select a schema and invoke the create entry points directly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, get_mask_schema, list_mask_schemas
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    apply_cilium_label_layer_style,
    apply_review_label_layer_style,
    create_nucleus_companion_layer,
)
from ciliascope.preferences.preferences_model import UserPreferences


class MaskSchemaSection(QWidget):
    """Pick an instance-annotation MaskSchema and create a Labels layer.

    When the primary schema is ``cilium-instance`` the section also
    exposes a companion-creation entry point for the
    ``nucleus-instance`` mask. The parent-nucleus linking tool needs
    both id spaces available in the same sample, which is why the
    companion mask lives in the same sample package rather than a
    sibling one.
    """

    schema_selected = Signal(object)  # MaskSchema

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        cilium_label_style: Callable[[object], None] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        # Without a host-supplied style (a section built on its own), the
        # cilium layer is styled from default preferences rather than the
        # preference file, so no second preference reader exists beside
        # the session store.
        self._cilium_label_style = cilium_label_style or (
            lambda layer: apply_cilium_label_layer_style(
                layer, UserPreferences(), state=self.state
            )
        )
        self._build_ui()

    def _build_ui(self) -> None:
        # The section is never displayed; only ``schema_combo`` is
        # consulted by callers as a state-carrier. A single-widget
        # layout keeps the section a valid ``QWidget`` for tests that
        # construct it directly without dragging in the layout
        # overhead of a visible form.
        self.schema_combo = DockComboBox(self)
        for schema in list_mask_schemas():
            if schema.foreground_kind != "instance":
                continue
            self.schema_combo.addItem(schema.schema_id)
        allow_narrow_width(self.schema_combo)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.schema_combo)

    def can_create_primary_mask(self) -> bool:
        """True when a fresh primary mask can be created.

        Requires a loaded image and no existing primary mask. Mirrors
        the gate that callers (target routing, the Save-tab inline
        action) apply before invoking ``_create_mask``.
        """
        return self.state.image_layer is not None and self.state.layers.mask_layer is None

    def can_create_nucleus_companion(self) -> bool:
        """True when a nucleus companion mask can be created.

        Requires a loaded image, no existing nucleus mask, and a
        primary slot that is either empty or already holding a cilium
        instance schema. Refuses when the primary mask itself is the
        nucleus, since that role is already occupied.
        """
        if self.state.image_layer is None:
            return False
        if self.state.layers.nucleus_mask_layer is not None:
            return False
        if self.state.layers.mask_layer is None:
            return True
        return (
            self.state.schema is not None
            and self.state.schema.schema_id == CILIUM_INSTANCE.schema_id
        )

    def _create_mask(self) -> None:
        if not self.can_create_primary_mask():
            return
        schema = get_mask_schema(self.schema_combo.currentText())
        h, w = self._image_hw()

        mask_data = np.zeros((h, w), dtype=np.uint16)
        mask_layer = self.viewer.add_labels(
            mask_data,
            name=f"{schema.schema_id} mask",
        )
        mask_layer.brush_size = schema.default_brush_size_px
        mask_layer.selected_label = 1
        if schema.schema_id == CILIUM_INSTANCE.schema_id:
            self._cilium_label_style(mask_layer)
        else:
            apply_review_label_layer_style(mask_layer)
        self.viewer.layers.selection.active = mask_layer

        self.state.schema = schema
        self.state.layers.set_mask_layer(mask_layer)
        self.schema_selected.emit(schema)

    def _create_nucleus_companion(self) -> None:
        if not self.can_create_nucleus_companion():
            return
        h, w = self._image_hw()

        mask_layer = create_nucleus_companion_layer(self.viewer, height=h, width=w)
        self.viewer.layers.selection.active = mask_layer

        self.state.layers.set_nucleus_mask_layer(mask_layer)
        self.schema_selected.emit(self.state.schema)

    def _image_hw(self) -> tuple[int, int]:
        image_shape = tuple(self.state.image_layer.data.shape)
        if len(image_shape) == 3:
            return image_shape[1], image_shape[2]
        return image_shape[-2], image_shape[-1]
