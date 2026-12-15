"""Instance-mask edit controls with metadata-aware undo."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from qtpy.QtCore import Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)
from ciliascope.contracts.mask_schemas import (
    CILIUM_INSTANCE,
    NUCLEUS_INSTANCE,
    NUCLEUS_SEMANTIC_BINARY,
)

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels, label_ids
from ciliascope.data.polyline_geometry import rasterize_polyline_centerline
from ciliascope.instance_edit import (
    delete_instances,
    hull_merge_nucleus_instances,
    line_split_instance,
    merge_instances,
    object_record_ops,
    relationship_records,
)
from ciliascope.instance_edit.normalize import SplitRecord, split_multicomponent_ids_except
from ciliascope.name_lists import some_names
from ciliascope_napari.surfaces.annotate.object_names import count_phrase, objects_phrase
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import refusal_or_failure, user_facing_failure
from ciliascope_napari.shared.copy.main_mask_condition import main_mask_not_per_cilium
from ciliascope_napari.shared.layers.layer_helpers import (
    connect_viewer_layer_removed,
    layer_removal_cancelled_by_widget,
    module_available,
)
from ciliascope_napari.shared.layers.layer_identity import same_layer
from ciliascope_napari.shared.layers.layer_writes import (
    set_selected_label,
)
from ciliascope_napari.shared.overlays.mask_layer_styling import apply_review_label_layer_style
from ciliascope_napari.shared.overlays.object_projection_ui import (
    NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON,
    active_nucleus_projection_is_read_only,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.session_signals import SessionSignals
from ciliascope.state.edit_history import (
    AnnotationEditDelta,
    EditHistory,
    LabelDelta,
)

_CILIUM_TARGET = "cilium"
_NUCLEUS_TARGET = "nucleus"
_SPLIT_LINE_LAYER_NAME = "Cut line (temporary)"
_SPLIT_PREVIEW_LAYER_NAME = "Cut preview (not saved)"
_SPLIT_CUT_GUIDE_LAYER_NAME = "Cut guide (temporary)"
_MERGE_SOURCE_DEFAULT = "legacy_filled_merge"
_MERGE_SOURCE_NUCLEUS_HULL = "nucleus_hull_merge"

PaneRole = Literal["merge", "split"]
_PANE_ROLES: frozenset[str] = frozenset({"merge", "split"})
_MERGE_WHILE_SPLITTING = "Merge is unavailable while splitting; cancel the split first."


def _objects(target: str | None, ids) -> str:
    """Objects as the dock names them: ``cilium 3``, ``nuclei 3 and 5``, ``12 cilia``."""

    noun = "nucleus" if target == _NUCLEUS_TARGET else "cilium"
    return objects_phrase(noun, (int(value) for value in ids))


@dataclass(frozen=True)
class _UndoEntry:
    token: int
    target: str
    layer: object


@dataclass(frozen=True)
class _ObjectUndoSnapshot:
    target: str
    masks: dict[int, BBoxMask | None]
    records: dict[int, object | None]


class InstanceEditSection(QWidget):
    """Merge, split, delete, and undo selected instance ids."""

    edit_applied = Signal()
    # Emitted after a successful merge / split / delete pushes a delta
    # onto the section's per-target EditHistory. The widget connects
    # this to the workspace-wide undo dispatcher so Ctrl+Z can replay
    # mask edits chronologically across tools. Not emitted on undo
    # (which removes from history), to keep the dispatcher's record
    # log monotone and avoid an infinite re-record loop.
    edit_recorded = Signal()
    # Emitted whenever ``state.selected_ids`` changes between two
    # ``refresh_controls`` calls. The widget reads this to refresh
    # the tool palette gating so Merge / Split / Delete tiles
    # re-evaluate after the click-to-select callback writes
    # ``state.selected_ids`` rather than waiting for a sample,
    # schema, or edit-lifecycle hook to fire.
    selection_changed = Signal()
    # Emitted whenever the in-flight line-split state changes: when
    # the user enters or leaves split mode, or when the drawn line
    # makes a preview available or stale. The multi-instance actions
    # panel reads this so the Apply / Cancel buttons enable in step
    # with the section's internal state rather than waiting for the
    # next selection-driven refresh.
    split_state_changed = Signal()

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        set_layer_data: Callable[[object, np.ndarray], None] | None = None,
        interaction_controller=None,
        preference_signals: SessionSignals | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.state = state
        self._interaction_controller = interaction_controller
        self._set_layer_data = set_layer_data
        self._preference_signals = preference_signals
        self._histories = {
            _CILIUM_TARGET: EditHistory(max_ops=32),
            _NUCLEUS_TARGET: EditHistory(max_ops=32),
        }
        self.split_line_layer = None
        self.split_preview_layer = None
        self.split_cut_guide_layer = None
        self._split_preview: dict[str, object] | None = None
        self._split_mode = False
        self._split_line_data_emitter = None
        self._last_known_selection: tuple[int, ...] = ()
        self._undo_entries: list[_UndoEntry] = []
        self._object_undo_snapshots: dict[int, _ObjectUndoSnapshot] = {}
        self._history_layers_by_target: dict[str, object | None] = {
            _CILIUM_TARGET: None,
            _NUCLEUS_TARGET: None,
        }
        self._next_undo_token = 0
        self._latest_workspace_token: int | None = None
        # The Merge and Split tool panes host this one section in turn and
        # set the role on activation; before either pane hosts it the
        # section is not visible, so the initial role is only a starting
        # layout.
        self._pane_role: PaneRole = "merge"
        self._current_target: str | None = None
        self._build_ui()
        self._connect_layer_events()
        self.refresh_controls()

    def set_pane_role(self, role: PaneRole) -> None:
        """Record which tool option pane currently hosts this section.

        The Merge pane shows only the merge control and the Split pane only
        the split-line controls; the section is hosted by no other pane.
        """
        if role not in _PANE_ROLES:
            raise ValueError(
                f"instance editing is hosted only by the Merge or Split pane, got {role!r}"
            )
        self._pane_role = role
        self.refresh_controls()

    @property
    def history(self) -> EditHistory:
        return self._histories[self._require_current_target_id()]

    def _build_ui(self) -> None:
        group = QGroupBox("Instance editing", self)
        layout = QVBoxLayout(group)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Target", self))
        self.target_display_label = QLabel("Cilium (from Masks)", self)
        self.target_display_label.setWordWrap(True)
        target_row.addWidget(self.target_display_label)
        target_row.addStretch()

        self.selected_ids_label = QLabel("Selected ids: (none)", self)
        self.selected_ids_label.setWordWrap(True)

        button_column = QVBoxLayout()
        button_column.setSpacing(2)
        self.draw_split_line_button = set_button_role(
            QPushButton("Draw split line", self), "primary"
        )
        self.draw_split_line_button.clicked.connect(self.activate_split_line_layer)
        self.clear_split_line_button = set_button_role(
            QPushButton("Clear split line", self), "destructive"
        )
        self.clear_split_line_button.clicked.connect(self.clear_split_line)
        self.merge_button = set_button_role(QPushButton("Merge selected", self), "primary")
        self.merge_button.clicked.connect(self.merge_selected)
        self.confirm_split_button = set_button_role(QPushButton("Apply split", self), "primary")
        self.confirm_split_button.clicked.connect(self.confirm_split)
        self.cancel_split_button = set_button_role(QPushButton("Cancel split", self), "secondary")
        self.cancel_split_button.clicked.connect(self.cancel_split)
        button_column.addWidget(self.draw_split_line_button)
        button_column.addWidget(self.clear_split_line_button)
        button_column.addWidget(self.merge_button)
        button_column.addWidget(self.confirm_split_button)
        button_column.addWidget(self.cancel_split_button)

        self.status_label = QLabel("idle", self)
        self.status_label.setWordWrap(True)
        self.merge_shortcut = QShortcut(QKeySequence("Ctrl+M"), self)
        self.merge_shortcut.activated.connect(self.merge_selected)

        layout.addLayout(target_row)
        layout.addWidget(self.selected_ids_label)
        layout.addLayout(button_column)
        layout.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(group)

    def on_sample_loaded(self) -> None:
        self.clear_history()
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.refresh_controls()

    def on_package_loaded(self) -> None:
        self.clear_history()
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.refresh_controls()

    def on_schema_selected(self) -> None:
        # Schema change can swap the resolved target out from under
        # an in-flight split preview, leaving the user with a preview
        # that targets a different mask. Mirror the explicit
        # target-change reset.
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.refresh_controls()

    def on_run_applied(self) -> None:
        # The masks change underneath any in-flight split preview, so
        # the preview is stale. Clear the preview and exit split mode
        # so the user starts fresh against the new mask.
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.refresh_controls()

    def refresh_controls(self) -> None:
        self.sync_target_from_state()
        layer = self.current_target_layer()
        has_target = layer is not None
        # The click-to-select callback on the cilium and nucleus mask layers
        # owns ``state.selected_ids``. This section only reads the value
        # through ``selected_instance_ids`` to gate Merge / Split / Delete;
        # it never writes the selection.
        state_selection = tuple(getattr(self.state, "selected_ids", ()) or ())
        # Re-emit ``selection_changed`` when state.selected_ids has
        # mutated since the last refresh so the widget's tool-palette
        # gating can re-evaluate. The signal fires regardless of
        # whether the section has a target layer, because the palette
        # tiles read state directly and need to know the moment a
        # click writes a new selection.
        if state_selection != self._last_known_selection:
            self._last_known_selection = state_selection
            self.selection_changed.emit()
        selected = state_selection if has_target else ()
        split_dependency_issue = self._split_dependency_issue()
        line_point_count = self._split_line_point_count()
        has_preview = self._split_preview is not None
        in_split_mode = self._split_mode
        projection_read_only = active_nucleus_projection_is_read_only(self.state)
        editable_target = has_target and not projection_read_only
        # The Merge pane shows the merge control only; the Split pane shows
        # the line-drawing controls only.
        split_controls_pane = self._pane_role == "split"
        merge_controls_pane = self._pane_role == "merge"

        self.draw_split_line_button.setEnabled(editable_target and in_split_mode)
        self.draw_split_line_button.setVisible(in_split_mode and split_controls_pane)
        self.clear_split_line_button.setEnabled(
            editable_target and in_split_mode and line_point_count > 0
        )
        self.clear_split_line_button.setVisible(in_split_mode and split_controls_pane)
        self.merge_button.setEnabled(editable_target and not in_split_mode and len(selected) >= 2)
        self.merge_button.setVisible(not in_split_mode and merge_controls_pane)
        self.confirm_split_button.setEnabled(has_preview and not projection_read_only)
        self.confirm_split_button.setVisible(in_split_mode and split_controls_pane)
        self.cancel_split_button.setEnabled(in_split_mode and not projection_read_only)
        self.cancel_split_button.setVisible(in_split_mode and split_controls_pane)
        self.selected_ids_label.setText(self._selected_ids_summary(selected))

        if projection_read_only:
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
        elif not has_target:
            self.status_label.setText(self._target_unavailable_message())
        elif in_split_mode:
            self.status_label.setText(
                self._split_mode_status(
                    selected=selected,
                    split_dependency_issue=split_dependency_issue,
                    has_preview=has_preview,
                    line_point_count=line_point_count,
                )
            )
        elif not selected:
            self.status_label.setText("Click an object on the target mask to select it.")
        else:
            self.status_label.setText(
                f"Selected {_objects(self._current_target_id(), selected)}."
            )

        if projection_read_only:
            self.merge_button.setToolTip(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.draw_split_line_button.setToolTip(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.clear_split_line_button.setToolTip(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.confirm_split_button.setToolTip(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.cancel_split_button.setToolTip(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            return
        self.draw_split_line_button.setToolTip(
            "Draw a line across the selected object."
        )
        self.clear_split_line_button.setToolTip(
            "Remove the drawn split line without changing the mask."
        )
        self.confirm_split_button.setToolTip("Cut the object along the line.")
        self.cancel_split_button.setToolTip("Leave the object as it is.")
        if self._current_target_id() == _NUCLEUS_TARGET:
            self.merge_button.setToolTip(
                "Join the selected nuclei into one by filling the convex hull of "
                "their union. Background between and around them inside that "
                "outline becomes part of the nucleus."
            )
        else:
            self.merge_button.setToolTip("Join touching cilia into one.")

    def _selected_ids_summary(self, selected: tuple[int, ...]) -> str:
        if not selected:
            return "Selected ids: (none)"
        return "Selected ids: " + some_names(selected)

    def _split_mode_status(
        self,
        *,
        selected: tuple[int, ...],
        split_dependency_issue: str | None,
        has_preview: bool,
        line_point_count: int = 0,
    ) -> str:
        if split_dependency_issue is not None:
            return split_dependency_issue
        if has_preview:
            return (
                "Cut ready: Apply cut or Cancel cut."
            )
        if line_point_count > 0 and line_point_count < 2:
            return "Draw a longer line across the object."
        if line_point_count >= 2:
            return "Cutting…"
        if not selected:
            return "Select one object to cut."
        if len(selected) > 1:
            return f"Select one object to cut, not {len(selected)}."
        return "Draw a line across the object."

    def current_target_layer(self):
        target = self._current_target_id()
        if target is None:
            return None
        return self._target_layer(target)

    def _target_layer(self, target: str | None):
        if target not in {_CILIUM_TARGET, _NUCLEUS_TARGET}:
            return None
        if target == _NUCLEUS_TARGET:
            if self.state.layers.nucleus_mask_layer is not None:
                return self.state.layers.nucleus_mask_layer
            if self._primary_schema_id() == NUCLEUS_INSTANCE.schema_id:
                return self.state.layers.mask_layer
            return None
        if self._primary_schema_id() == CILIUM_INSTANCE.schema_id:
            return self.state.layers.mask_layer
        return None

    def _primary_schema_id(self) -> str | None:
        return self.state.schema.schema_id if self.state.schema is not None else None

    def _target_unavailable_message(self) -> str:
        target = self._current_target_id()
        if target is None:
            return "Choose a target in Masks before editing objects."
        if self.state.layers.mask_layer is None:
            return f"No {target} mask is open."
        # Objects are edited one label at a time, so a target is editable only
        # on a mask that gives each object its own label: the main mask when
        # its schema is the target's instance schema, or for nuclei a
        # separate nucleus mask. A semantic (binary) mask marks every object
        # with one value and cannot be edited object by object.
        if target == _CILIUM_TARGET:
            sentence = (
                "Cilia cannot be edited on this image: its main mask "
                f"{main_mask_not_per_cilium(self._primary_schema_id())}."
            )
            if self._target_layer(_NUCLEUS_TARGET) is not None:
                sentence += " Choose Nucleus as the target."
            return sentence
        if target == _NUCLEUS_TARGET:
            if self._primary_schema_id() == NUCLEUS_SEMANTIC_BINARY.schema_id:
                sentence = (
                    "Nuclei cannot be edited on this image: its main mask marks "
                    "every nucleus with one value."
                )
            else:
                sentence = "Nuclei cannot be edited on this image: it has no nucleus mask."
            if self._target_layer(_CILIUM_TARGET) is not None:
                return sentence + (
                    " Choose Cilium as the target, or draw or find nuclei first."
                )
            return sentence + " Draw or find nuclei first."
        return f"No {target} mask is open."

    def ensure_split_line_layer(self):
        if self.split_line_layer is not None:
            return self.split_line_layer
        self.split_line_layer = self.viewer.add_shapes(
            [],
            shape_type="path",
            edge_width=4,
            edge_color=tokens.as_napari_color(tokens.selector_white),
            face_color=tokens.as_napari_color(tokens.transparent),
            name=_SPLIT_LINE_LAYER_NAME,
        )
        self._connect_split_line_events()
        return self.split_line_layer

    def activate_split_line_layer(self) -> None:
        layer = self.ensure_split_line_layer()
        self.viewer.layers.selection.active = layer
        for mode in ("add_path", "add_line"):
            try:
                layer.mode = mode
                break
            except ValueError:
                # napari releases without the path tool reject "add_path".
                continue
        self.refresh_controls()

    def clear_split_line(self) -> None:
        self._clear_split_line()
        self._clear_split_preview()
        self.refresh_controls()

    def activate_for_split(self) -> bool:
        """Enter split mode with line drawing active.

        Returns True when split mode is armed, False when the canvas-
        owner contract has not been satisfied. The bool return matches
        CanvasOwner.begin's contract. On False, the status label
        explains why; the refusal is never silent.
        """

        controller = self._interaction_controller
        if controller is not None and controller.current_owner_id != "instance_edit":
            self.status_label.setText(
                "Select one object first."
            )
            return False
        self._split_mode = True
        self.activate_split_line_layer()
        self.refresh_controls()
        self.split_state_changed.emit()
        return True

    def selected_instance_ids(self) -> tuple[int, ...]:
        """Return the deliberately-selected instance ids from state.

        The click-to-select callback on the cilium and nucleus mask layers
        writes ``state.selected_ids`` (Ctrl-click extends), and Merge /
        Split / Delete read it. It is the only selection signal.
        """
        return tuple(self.state.selected_ids)

    def merge_selected(self) -> bool:
        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.refresh_controls()
            return False
        if self._split_mode:
            # The Merge button is hidden in split mode but the Ctrl+M
            # keyboard shortcut still routes here. Refuse the merge so
            # the keyboard path matches the visible state.
            self.status_label.setText(_MERGE_WHILE_SPLITTING)
            return False
        ids = self.selected_instance_ids()
        if len(ids) < 2:
            self.status_label.setText("Select at least two objects to merge.")
            return False
        layer = self.current_target_layer()
        if layer is None:
            self.refresh_controls()
            return False
        old = np.asarray(layer.data)
        target_id = self._require_current_target_id()
        if target_id == _NUCLEUS_TARGET:
            return self.hull_merge_selected()
        try:
            new = merge_instances(old, instance_ids=ids)
        except ValueError:
            if not self._selected_ids_can_merge_from_object_masks(
                ids=ids,
                label_mask=old,
                target=target_id,
            ):
                self.status_label.setText(
                    "These cilia do not touch. Draw the gap with Brush on one of them, then Merge."
                )
                return False
            new = object_record_ops.relabel_disconnected_merge(old, ids)
        target = min(ids)
        nucleus_target = target_id == _NUCLEUS_TARGET
        parent_keys, basal_keys = relationship_records.record_keys_cleared_by_edit(
            nucleus_target=nucleus_target,
            parent_links=self.state.link.links,
            instance_ids=ids,
        )
        if nucleus_target:
            basal_before: dict[int, object] = {}
            record_union = None
        else:
            record_union, conflict = relationship_records.cilium_merge_record_union(
                parent_links=self.state.link.links,
                basal_body_annotations=self.state.basal_body.annotations,
                ids=ids,
                survivor_id=target,
            )
            if conflict is not None:
                self.status_label.setText(conflict)
                return False
            basal_before = self._basal_snapshot(basal_keys)
        if not self._push_and_apply(
            layer,
            old=old,
            new=new,
            parent_keys=parent_keys,
            basal_keys=basal_keys,
            basal_before=basal_before,
            merge_source=_MERGE_SOURCE_DEFAULT,
            object_snapshot_ids=ids,
        ):
            return False
        if nucleus_target:
            for key in parent_keys:
                link = self.state.link.links[key]
                if link.parent_nucleus_id != target:
                    self.state.link.set_link(
                        key,
                        replace(link, parent_nucleus_id=target),
                    )
        else:
            assert record_union is not None
            self._apply_cilium_merge_record_union(
                parent_keys=parent_keys,
                basal_keys=basal_keys,
                survivor_id=target,
                record_union=record_union,
            )
        self._merge_object_records(
            target=target_id,
            instance_ids=ids,
            survivor_id=target,
            label_mask=old,
        )
        self._select_surviving_instance(layer, target)
        self._clear_split_preview()
        self.edit_applied.emit()
        self.refresh_controls()
        merged = _objects(target_id, ids)
        self.status_label.setText(f"Merged {merged} into one.")
        return True

    def hull_merge_selected(self) -> bool:
        """Merge the selected nuclei into the convex hull of their union.

        This is the nucleus Merge action: it takes no radius, always
        produces one simply-connected body, and refuses (without
        mutating the mask) when the hull would engulf an unselected
        nucleus. The save-time connectivity reconnect keeps its own
        radius-closing path; hull merge is for the deliberate "these
        two labels are one nucleus" declaration.
        """

        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.refresh_controls()
            return False
        if self._split_mode:
            self.status_label.setText(_MERGE_WHILE_SPLITTING)
            return False
        if self._current_target_id() != _NUCLEUS_TARGET:
            self.status_label.setText(
                "This merge joins nuclei only; set the target to Nucleus "
                "to use it."
            )
            return False
        ids = self.selected_instance_ids()
        if len(ids) < 2:
            self.status_label.setText("Select at least two nuclei to merge.")
            return False
        layer = self.current_target_layer()
        if layer is None:
            self.refresh_controls()
            self.status_label.setText("No nucleus mask is open to merge in.")
            return False
        old = np.asarray(layer.data)
        try:
            new = hull_merge_nucleus_instances(old, instance_ids=ids)
        except ValueError as err:
            # A refusal is a sentence written for the annotator (which
            # nucleus the merged outline would cover); it is said as is.
            self.status_label.setText(refusal_or_failure("Merge", err))
            return False
        target = min(ids)
        parent_keys = relationship_records.parent_keys_for_nucleus_ids(
            self.state.link.links, ids
        )
        if not self._push_and_apply(
            layer,
            old=old,
            new=new,
            parent_keys=parent_keys,
            basal_keys=(),
            basal_before={},
            merge_source=_MERGE_SOURCE_NUCLEUS_HULL,
            object_snapshot_ids=ids,
        ):
            return False
        for key in parent_keys:
            link = self.state.link.links[key]
            if link.parent_nucleus_id != target:
                self.state.link.set_link(
                    key,
                    replace(link, parent_nucleus_id=target),
                )
        self._merge_object_records(
            target=_NUCLEUS_TARGET,
            instance_ids=ids,
            survivor_id=target,
            label_mask=old,
        )
        self._select_surviving_instance(layer, target)
        self._clear_split_preview()
        self.edit_applied.emit()
        self.refresh_controls()
        self.status_label.setText(f"Merged {_objects(_NUCLEUS_TARGET, ids)} into one nucleus.")
        return True

    def split_selected(self) -> None:
        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.refresh_controls()
            return
        dependency_issue = self._split_dependency_issue()
        if dependency_issue is not None:
            self._split_mode = True
            self.refresh_controls()
            self.status_label.setText(dependency_issue)
            return
        # Entering split mode is itself a valid action even before a
        # line is drawn; the guided status text walks the user from
        # there. If a line is already drawn, auto-preview before the
        # refresh so the preview is in place when buttons enable.
        self._split_mode = True
        self.ensure_split_line_layer()
        error = self._try_auto_preview_split()
        self.refresh_controls()
        if error is not None:
            self.status_label.setText(error)

    def _try_auto_preview_split(self) -> str | None:
        """Refresh the split preview from the drawn split line.

        Returns ``None`` on success or when the preview is simply not
        ready yet (missing dependency, no selection, fewer than two
        line points, no target layer). Returns an error string when
        the line-split call itself rejects the line, so the caller
        can surface the rejection in the status label after the rest
        of the UI refreshes.
        """

        if not self._split_mode:
            return None
        if self._split_dependency_issue() is not None:
            return None
        layer = self.current_target_layer()
        if layer is None:
            return None
        ids = self.selected_instance_ids()
        if len(ids) != 1:
            return None
        old = np.asarray(layer.data).copy()
        line_points = self._split_line_points()
        if line_points.shape[0] < 2:
            return None
        reserved_ids = self._reserved_object_ids(self._require_current_target_id())
        line_pixels: tuple[tuple[int, int], ...]
        try:
            line_pixels = self._rasterize_split_line(line_points)
            new = line_split_instance(
                old,
                instance_id=ids[0],
                line_pixels=line_pixels,
                reserved_ids=reserved_ids,
            )
        except ValueError as err:
            try:
                line_pixels = self._rasterize_split_line(line_points, thicken=False)
                new = line_split_instance(
                    old,
                    instance_id=ids[0],
                    line_pixels=line_pixels,
                    reserved_ids=reserved_ids,
                )
            except ValueError:
                self._clear_split_preview()
                return refusal_or_failure("Split", err)
        if len(self._fresh_instance_ids(old=old, new=new)) < 2:
            self._clear_split_preview()
            return (
                "Draw the split line all the way across the selected "
                "instance so it creates two pieces."
            )
        cut_pixels = self._line_pixels_mask(old.shape, line_pixels) & (old == ids[0])
        self._show_split_preview(
            old=old,
            new=new,
            instance_id=ids[0],
            cut_pixels=cut_pixels,
        )
        return None

    def confirm_split(self) -> None:
        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.refresh_controls()
            return
        if self._split_preview is None:
            self.status_label.setText("Draw a line across the object first.")
            self.refresh_controls()
            return
        layer = self.current_target_layer()
        if layer is None:
            # Preview existed (Apply is gated on it) and is now gone;
            # tell the panel so its Apply/Cancel surface tears down in
            # lockstep with the section.
            self._clear_split_preview()
            self.refresh_controls()
            self.split_state_changed.emit()
            return
        preview_target = self._split_preview["target"]
        current_target = self._require_current_target_id()
        if preview_target != current_target:
            self.status_label.setText(
                "The split preview's target changed; cancel and draw a new line."
            )
            return
        old = np.asarray(self._split_preview["old"])
        new = np.asarray(self._split_preview["new"])
        instance_id = int(self._split_preview["instance_id"])
        target = current_target
        if not np.array_equal(np.asarray(layer.data), old):
            self._clear_split_preview()
            self.status_label.setText(
                "The split preview is out of date because the mask changed; draw a new line."
            )
            self.refresh_controls()
            self.split_state_changed.emit()
            return
        fresh_ids = self._fresh_instance_ids(old=old, new=new)
        parent_keys, basal_keys = relationship_records.record_keys_cleared_by_edit(
            nucleus_target=current_target == _NUCLEUS_TARGET,
            parent_links=self.state.link.links,
            instance_ids=(instance_id,),
            fresh_ids=fresh_ids,
        )
        basal_before = self._basal_snapshot(basal_keys)
        if not self._push_and_apply(
            layer,
            old=old,
            new=new,
            parent_keys=parent_keys,
            basal_keys=basal_keys,
            basal_before=basal_before,
            object_snapshot_ids=(instance_id, *fresh_ids),
        ):
            return
        self._clear_records(parent_keys=parent_keys, basal_keys=basal_keys)
        self._split_object_records(
            target=target,
            instance_id=instance_id,
            fresh_ids=fresh_ids,
            new_label_mask=new,
        )
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.edit_applied.emit()
        self.refresh_controls()
        self.split_state_changed.emit()
        self.status_label.setText(f"Cut {_objects(self._current_target_id(), (instance_id,))} in two.")

    def split_disconnected_fragments(
        self,
        *,
        after_apply: Callable[[tuple[SplitRecord, ...]], None] | None = None,
    ) -> tuple[SplitRecord, ...]:
        """Give each disconnected piece of an object on the target mask a label of its own.

        The same split the package reader, the working-copy restore and the
        edit session's Split fragments apply: the largest piece of a label
        keeps it and every other piece takes a new label past the highest
        one. An object with its own object mask is left alone, because the
        label image can show it in pieces where another object covers its
        middle. The edit goes on the undo history like a merge or a delete.

        ``after_apply`` is called with the split records once the mask
        holds the split and before the edit is announced, so the caller can
        bring the split objects' records into line first. Returns the
        records, empty when nothing was split or the edit was refused; the
        status label then says why.
        """

        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            return ()
        layer = self.current_target_layer()
        if layer is None:
            self.refresh_controls()
            return ()
        target = self._require_current_target_id()
        old = np.asarray(layer.data)
        if old.ndim != 2:
            return ()
        reserved = self._reserved_object_ids(target)
        new, splits = split_multicomponent_ids_except(old, protected_ids=set(reserved))
        if not splits:
            self.status_label.setText("No object is in disconnected pieces.")
            return ()
        fresh_ids = tuple(int(value) for record in splits for value in record.new_ids)
        if set(fresh_ids) & set(reserved):
            # A new label must not be one an object mask already owns; such
            # an object can be absent from the label image, where a lower
            # label covers it.
            self.status_label.setText(
                "The pieces were not split because a new label would repeat one "
                "that an overlapped object holds."
            )
            return ()
        sources = tuple(int(record.source_id) for record in splits)
        if target == _CILIUM_TARGET:
            parent_keys = tuple(key for key in sources if key in self.state.link.links)
            basal_keys = tuple(
                key for key in sources if key in self.state.basal_body.annotations
            )
        else:
            parent_keys, basal_keys = (), ()
        if not self._push_and_apply(
            layer,
            old=old,
            new=new,
            parent_keys=parent_keys,
            basal_keys=basal_keys,
            basal_before=self._basal_snapshot(basal_keys),
        ):
            return ()
        self.state.invalidate_label_cache(target)
        self._clear_split_preview()
        if after_apply is not None:
            after_apply(tuple(splits))
        self.edit_applied.emit()
        self.refresh_controls()
        pieces = len(fresh_ids)
        self.status_label.setText(
            f"Split {pieces} disconnected fragment{'s' if pieces != 1 else ''} "
            "into separate labels."
        )
        return tuple(splits)

    def cancel_split(self) -> None:
        self._clear_split_preview()
        self._remove_split_line_layer()
        self._split_mode = False
        self.refresh_controls()
        self.split_state_changed.emit()
        self.status_label.setText("Cut cancelled; the mask is unchanged.")

    @property
    def is_in_split_mode(self) -> bool:
        """True while the line-split flow is armed but not yet saved."""

        return bool(self._split_mode)

    @property
    def split_preview_ready(self) -> bool:
        """True when a split preview is in place and ready to apply."""

        return self._split_preview is not None

    def delete_selected(self) -> bool:
        if active_nucleus_projection_is_read_only(self.state):
            self.status_label.setText(NUCLEUS_OBJECT_PROJECTION_READ_ONLY_REASON)
            self.refresh_controls()
            return False
        ids = self.selected_instance_ids()
        if not ids:
            self.status_label.setText("Select at least one label to delete.")
            return False
        layer = self.current_target_layer()
        if layer is None:
            self.refresh_controls()
            return False
        was_in_split = self._split_mode
        old = np.asarray(layer.data)
        target = self._require_current_target_id()
        try:
            new = delete_instances(old, instance_ids=ids)
        except ValueError as err:
            if not self._selected_ids_can_delete_from_object_masks(
                ids=ids,
                label_mask=old,
                target=target,
            ):
                # Failure path: split state is unchanged so the in-flight
                # line and preview survive for the user to retry the
                # delete or finish the split.
                self.status_label.setText(user_facing_failure("Delete", err))
                return False
            new = old.copy()
            new[np.isin(old, tuple(int(value) for value in ids))] = 0
        parent_keys, basal_keys = relationship_records.record_keys_cleared_by_edit(
            nucleus_target=target == _NUCLEUS_TARGET,
            parent_links=self.state.link.links,
            instance_ids=ids,
        )
        basal_before = self._basal_snapshot(basal_keys)
        # The keys are every id the delete touches; only those holding a
        # record lose one, so only those are counted as cleared. They are
        # counted before the mask changes, which may clear them.
        cleared_parent_count = sum(1 for key in parent_keys if key in self.state.link.links)
        cleared_basal_count = sum(
            1 for key in basal_keys if key in self.state.basal_body.annotations
        )
        if not self._push_and_apply(
            layer,
            old=old,
            new=new,
            parent_keys=parent_keys,
            basal_keys=basal_keys,
            basal_before=basal_before,
            object_snapshot_ids=ids,
        ):
            # Same rule on the push/apply failure path: preserve the
            # in-flight split so the user can resolve the underlying
            # condition (mask too large for the undo history, layer
            # detached) and retry.
            return False
        # Delete saved. The instance the user was preparing to
        # split is gone, so the split preview and the drawn-line layer
        # must come down with it. Doing this only after the commit
        # means a failed delete preserves the in-flight split for the
        # user to recover from.
        if was_in_split:
            self._clear_split_preview()
            self._remove_split_line_layer()
            self._split_mode = False
        self._clear_records(parent_keys=parent_keys, basal_keys=basal_keys)
        self._clear_object_records(target=target, instance_ids=ids)
        self._clear_split_preview()
        self._clear_current_selection(layer)
        self.edit_applied.emit()
        self.refresh_controls()
        if was_in_split:
            self.split_state_changed.emit()
        self.status_label.setText(
            self._delete_status_message(
                ids=ids,
                cleared_parent_count=cleared_parent_count,
                cleared_basal_count=cleared_basal_count,
            )
        )
        return True

    def latest_workspace_token(self) -> int | None:
        return self._latest_workspace_token

    def clear_history(self) -> None:
        self._clear_histories()

    def undo(self, token: object | None = None) -> bool:
        entry = self._resolve_undo_entry(token)
        if entry is None:
            if token is None:
                self.status_label.setText("No mask edit is available to undo.")
            return False
        target = entry.target
        layer = self._target_layer(target)
        if layer is None:
            self._discard_undo_entry(entry.token)
            self.refresh_controls()
            return False
        if not same_layer(entry.layer, layer):
            self._discard_undo_entry(entry.token)
            return False
        history = self._histories[target]
        if history.depth() == 0:
            self._discard_undo_entry(entry.token)
            self.status_label.setText("No mask edit is available to undo.")
            return False
        self._restore_object_undo_snapshot(entry.token)
        history.undo(
            layer.data,
            state=self.state,
        )
        self.state.invalidate_label_cache(target)
        self._prune_relationships_to_current_labels()
        self._undo_entries.pop()
        layer.refresh()
        self._clear_split_preview()
        self.edit_applied.emit()
        self.refresh_controls()
        self.status_label.setText("Mask edit undone.")
        return True

    def can_undo(self, token: object | None = None) -> bool:
        entry = self._find_undo_entry(token)
        if entry is None:
            return False
        layer = self._target_layer(entry.target)
        if layer is None or not same_layer(entry.layer, layer):
            return False
        return self._histories[entry.target].depth() > 0

    def _push_and_apply(
        self,
        layer,
        *,
        old: np.ndarray,
        new: np.ndarray,
        parent_keys: tuple[int, ...],
        basal_keys: tuple[int, ...],
        basal_before: dict[int, object],
        merge_source: str | None = None,
        object_snapshot_ids: tuple[int, ...] = (),
    ) -> bool:
        changed = np.where(old != new)
        target = self._require_current_target_id()
        object_snapshot = self._snapshot_object_records(
            target=target,
            instance_ids=object_snapshot_ids,
        )
        relationship_cilium_ids = (
            frozenset(int(key) for key in (*parent_keys, *basal_keys))
            if target == _CILIUM_TARGET
            else None
        )
        delta = AnnotationEditDelta(
            label_delta=LabelDelta.from_pixel_change(old, changed),
            link_session_token=self.state.link.record_session_snapshot(),
            basal_body_session_token=(
                self.state.basal_body.record_session_snapshot() if basal_keys else None
            ),
            relationship_cilium_ids=relationship_cilium_ids,
            merge_source=merge_source,
        )
        self._prepare_history_for_layer(target, layer)
        if not self._histories[target].push(delta):
            self.status_label.setText(
                "The edit is too large for the undo history, so no mask changed."
            )
            return False
        if np.can_cast(new.dtype, old.dtype, casting="safe"):
            next_data = new.astype(old.dtype, copy=False)
        else:
            next_data = new
        if self._set_layer_data is None:
            layer.data = next_data
        else:
            self._set_layer_data(layer, next_data)
        token = self._next_undo_token
        self._next_undo_token += 1
        if object_snapshot is not None:
            self._object_undo_snapshots[token] = object_snapshot
        self._undo_entries.append(_UndoEntry(token=token, target=target, layer=layer))
        self._prune_undo_entries_to_history_depth()
        self._latest_workspace_token = token
        # The push succeeded; surface the recorded edit so the
        # workspace dispatcher can replay it chronologically with
        # undo entries from other tools.
        self.edit_recorded.emit()
        return True

    def _clear_records(
        self,
        *,
        parent_keys: tuple[int, ...],
        basal_keys: tuple[int, ...],
    ) -> None:
        if self._current_target_id() == _NUCLEUS_TARGET:
            # Nucleus-target instance edits invalidate the parent-link
            # records for cilia previously linked to the removed nucleus.
            # The basal-body axis is empty (basal_keys is always () on
            # this path) and the per-key remove fires one listener cycle
            # per key, which the section-side observer expects.
            for key in parent_keys:
                self.state.link.remove_link(key)
            return
        affected = {int(key) for key in (*parent_keys, *basal_keys)}
        self.state.relationships.notify_cilium_ids_disappeared(cilium_ids=affected)

    def _clear_object_records(self, *, target: str, instance_ids: tuple[int, ...]) -> None:
        if target == _CILIUM_TARGET:
            object_masks = self.state.cilium_object_masks
            object_records = self.state.cilium_objects
        elif target == _NUCLEUS_TARGET:
            object_masks = self.state.nucleus_object_masks
            object_records = self.state.nucleus_objects
        else:
            return
        for instance_id in instance_ids:
            key = int(instance_id)
            object_masks.pop(key, None)
            object_records.pop(key, None)

    def _merge_object_records(
        self,
        *,
        target: str,
        instance_ids: tuple[int, ...],
        survivor_id: int,
        label_mask: np.ndarray,
    ) -> None:
        object_masks, object_records, id_field = self._object_state_for_target(target)
        object_record_ops.merge_object_records(
            object_masks=object_masks,
            object_records=object_records,
            id_field=id_field,
            instance_ids=instance_ids,
            survivor_id=survivor_id,
            label_mask=label_mask,
        )

    def _split_object_records(
        self,
        *,
        target: str,
        instance_id: int,
        fresh_ids: tuple[int, ...],
        new_label_mask: np.ndarray,
    ) -> None:
        object_masks, object_records, id_field = self._object_state_for_target(target)
        object_record_ops.split_object_records(
            object_masks=object_masks,
            object_records=object_records,
            id_field=id_field,
            instance_id=instance_id,
            fresh_ids=fresh_ids,
            new_label_mask=new_label_mask,
        )

    def _reserved_object_ids(self, target: str) -> tuple[int, ...]:
        """Ids backed by the per-object dict but possibly hidden in the
        projection, which a fresh split label must not reuse.

        An instance that overlaps another and loses lowest-id-wins is absent
        from the integer projection yet still owns its id in the dict; the split
        allocator reserves these so a fresh component cannot collide with one.
        """
        object_masks, object_records, _ = self._object_state_for_target(target)
        ids: set[int] = set()
        if object_masks is not None:
            ids.update(int(value) for value in object_masks)
        if object_records is not None:
            ids.update(int(value) for value in object_records)
        return tuple(sorted(ids))

    def _object_state_for_target(
        self,
        target: str,
    ) -> tuple[dict[int, BBoxMask] | None, dict[int, object] | None, str | None]:
        if target == _CILIUM_TARGET:
            return self.state.cilium_object_masks, self.state.cilium_objects, "cilium_id"
        if target == _NUCLEUS_TARGET:
            return self.state.nucleus_object_masks, self.state.nucleus_objects, "nucleus_id"
        return None, None, None

    def _snapshot_object_records(
        self,
        *,
        target: str,
        instance_ids: tuple[int, ...],
    ) -> _ObjectUndoSnapshot | None:
        if not instance_ids:
            return None
        object_masks, object_records, _ = self._object_state_for_target(target)
        if object_masks is None or object_records is None:
            return None
        ids = tuple(dict.fromkeys(int(value) for value in instance_ids))
        has_object_record = any(
            instance_id in object_masks or instance_id in object_records
            for instance_id in ids
        )
        if not has_object_record:
            return None
        return _ObjectUndoSnapshot(
            target=target,
            masks={instance_id: object_masks.get(instance_id) for instance_id in ids},
            records={
                instance_id: object_records.get(instance_id)
                for instance_id in ids
            },
        )

    def _restore_object_undo_snapshot(self, token: int) -> None:
        snapshot = self._object_undo_snapshots.pop(int(token), None)
        if snapshot is None:
            return
        object_masks, object_records, _ = self._object_state_for_target(snapshot.target)
        if object_masks is None or object_records is None:
            return
        for instance_id, mask in snapshot.masks.items():
            if mask is None:
                object_masks.pop(instance_id, None)
            else:
                object_masks[instance_id] = mask
        for instance_id, record in snapshot.records.items():
            if record is None:
                object_records.pop(instance_id, None)
            else:
                object_records[instance_id] = record

    def _apply_cilium_merge_record_union(
        self,
        *,
        parent_keys: tuple[int, ...],
        basal_keys: tuple[int, ...],
        survivor_id: int,
        record_union: relationship_records.CiliumMergeRecordUnion,
    ) -> None:
        self._clear_records(parent_keys=parent_keys, basal_keys=basal_keys)
        if record_union.parent_link is not None:
            self.state.link.set_link(int(survivor_id), record_union.parent_link)
        if record_union.basal_body_annotation is not None:
            self.state.basal_body.set_annotation(
                int(survivor_id), record_union.basal_body_annotation
            )

    def _clear_current_selection(self, layer) -> None:
        self.state.selection.clear_selection(clear_target=False)
        set_selected_label(layer, 0)

    def _select_surviving_instance(self, layer, instance_id: int) -> None:
        selected = (int(instance_id),)
        target = self._require_current_target_id()
        seed_yx = self.state.selection.seed_for(target, int(instance_id))
        seed_yx_by_id = {int(instance_id): seed_yx} if seed_yx is not None else None
        self.state.selection.replace_selection(
            target,
            selected,
            seed_yx_by_id=seed_yx_by_id,
            active_instance_id=int(instance_id),
        )
        set_selected_label(layer, int(instance_id))
        self._last_known_selection = selected

    def _delete_status_message(
        self,
        *,
        ids: tuple[int, ...],
        cleared_parent_count: int,
        cleared_basal_count: int,
    ) -> str:
        target = self._require_current_target_id()
        noun = "nucleus" if target == _NUCLEUS_TARGET else "cilium"
        # Counted, not listed: a Ctrl+click selection can hold dozens.
        sentence = f"Deleted {count_phrase(noun, len(ids))}."
        cleared: list[str] = []
        if cleared_parent_count:
            cleared.append(count_phrase("link", cleared_parent_count))
        if cleared_basal_count:
            cleared.append(count_phrase("basal body", cleared_basal_count))
        if cleared:
            sentence += f" Cleared {some_names(cleared)}."
        return f"{sentence} Ctrl+Z restores them."

    def _split_line_point_count(self) -> int:
        return int(self._split_line_points().shape[0])

    def _split_line_points(self) -> np.ndarray:
        if self.split_line_layer is None:
            return np.empty((0, 2), dtype=np.float64)
        data = getattr(self.split_line_layer, "data", ())
        if data is None or len(data) == 0:
            return np.empty((0, 2), dtype=np.float64)
        try:
            points = np.asarray(data[-1], dtype=np.float64).reshape(-1, 2)
        except Exception:
            return np.empty((0, 2), dtype=np.float64)
        return points

    def _rasterize_split_line(
        self,
        points: np.ndarray,
        *,
        thicken: bool = True,
    ) -> tuple[tuple[int, int], ...]:
        return rasterize_polyline_centerline(points, thicken=thicken)

    def _line_pixels_mask(
        self,
        shape: tuple[int, ...],
        line_pixels: tuple[tuple[int, int], ...],
    ) -> np.ndarray:
        mask = np.zeros(shape, dtype=bool)
        rows: list[int] = []
        cols: list[int] = []
        height, width = int(shape[0]), int(shape[1])
        for row, col in line_pixels:
            if 0 <= row < height and 0 <= col < width:
                rows.append(int(row))
                cols.append(int(col))
        if rows:
            mask[np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)] = True
        return mask

    def _show_split_preview(
        self,
        *,
        old: np.ndarray,
        new: np.ndarray,
        instance_id: int,
        cut_pixels: np.ndarray,
    ) -> None:
        self._clear_split_preview()
        preview = np.asarray(new).copy()
        self.split_preview_layer = self.viewer.add_labels(
            preview,
            name=_SPLIT_PREVIEW_LAYER_NAME,
        )
        apply_review_label_layer_style(self.split_preview_layer)
        self.split_preview_layer.opacity = 0.45
        self.split_cut_guide_layer = self.viewer.add_labels(
            np.asarray(cut_pixels, dtype=np.uint8),
            name=_SPLIT_CUT_GUIDE_LAYER_NAME,
        )
        self.split_cut_guide_layer.opacity = 0.85
        self._split_preview = {
            "target": self._require_current_target_id(),
            "old": np.asarray(old).copy(),
            "new": np.asarray(new).copy(),
            "instance_id": int(instance_id),
        }

    def _clear_split_preview(self) -> None:
        cut_guide_layer = self.split_cut_guide_layer
        preview_layer = self.split_preview_layer
        self.split_cut_guide_layer = None
        self.split_preview_layer = None
        self._split_preview = None
        if cut_guide_layer is not None:
            try:
                self.viewer.layers.remove(cut_guide_layer)
            except ValueError:
                pass
        if preview_layer is not None:
            try:
                self.viewer.layers.remove(preview_layer)
            except ValueError:
                pass

    def invalidate_split_preview_if_stale(self) -> None:
        """Drop the split preview when the underlying mask no longer
        matches the snapshot the preview was built against.

        Called after a workspace undo so a preview computed against a
        pre-undo mask state does not survive into the post-undo view.
        The next data event on the split-line layer will re-rasterise
        against the current mask via ``_try_auto_preview_split``.
        """

        if self._split_preview is None:
            return
        layer = self.current_target_layer()
        if layer is None:
            return
        if np.array_equal(np.asarray(layer.data), np.asarray(self._split_preview["old"])):
            return
        self._clear_split_preview()
        self.refresh_controls()
        self.split_state_changed.emit()
        self.status_label.setText(
            "The split preview was cleared because the mask changed; draw a new line."
        )

    def _clear_split_line(self) -> None:
        if self.split_line_layer is None:
            return
        self.split_line_layer.data = []

    def _split_dependency_issue(self) -> str | None:
        if not module_available("skimage"):
            return (
                "scikit-image is not installed; install the inference dependencies "
                "before splitting instances."
            )
        return None

    def _fresh_instance_ids(self, *, old: np.ndarray, new: np.ndarray) -> tuple[int, ...]:
        old_ids = foreground_labels(old)
        return tuple(label for label in label_ids(new) if label not in old_ids)

    def _basal_snapshot(self, keys: tuple[int, ...]) -> dict[int, object]:
        return {
            int(key): self.state.basal_body.annotations[int(key)]
            for key in keys
            if int(key) in self.state.basal_body.annotations
        }

    def _connect_layer_events(self) -> None:
        connect_viewer_layer_removed(self.viewer, self._on_layer_removed)

    def _on_layer_removed(self, event) -> None:
        removed = getattr(event, "value", None)
        if layer_removal_cancelled_by_widget(self.viewer, removed):
            return
        self.clear_history_for_layer(removed)
        if removed is self.split_line_layer:
            self._disconnect_split_line_events()
            self.split_line_layer = None
        split_preview_removed = removed is self.split_preview_layer
        split_cut_guide_removed = removed is self.split_cut_guide_layer
        if split_preview_removed or split_cut_guide_removed:
            self._clear_split_preview()
            self.status_label.setText(
                "The split preview was cleared because a preview layer was removed."
            )
            self.split_state_changed.emit()
        self.refresh_controls()

    def _remove_split_line_layer(self) -> None:
        if self.split_line_layer is None:
            return
        self._disconnect_split_line_events()
        try:
            self.viewer.layers.remove(self.split_line_layer)
        except ValueError:
            pass
        self.split_line_layer = None

    def _connect_split_line_events(self) -> None:
        self._disconnect_split_line_events()
        events = getattr(self.split_line_layer, "events", None)
        emitter = getattr(events, "data", None) if events is not None else None
        if emitter is None:
            return
        try:
            emitter.connect(self._on_split_line_data_changed)
        except Exception:
            return
        self._split_line_data_emitter = emitter

    def _disconnect_split_line_events(self) -> None:
        if self._split_line_data_emitter is None:
            return
        try:
            self._split_line_data_emitter.disconnect(self._on_split_line_data_changed)
        except Exception:
            pass
        self._split_line_data_emitter = None

    def _on_split_line_data_changed(self, *_args) -> None:
        error: str | None = None
        if self._split_mode:
            self._clear_split_preview()
            error = self._try_auto_preview_split()
        self.refresh_controls()
        # Auto-preview may have made a preview available (or torn one
        # down on a stale line); surface the new state so external
        # consumers (the multi-instance actions panel in particular)
        # can re-enable Apply / Cancel without waiting for the next
        # selection refresh.
        self.split_state_changed.emit()
        if error is not None:
            self.status_label.setText(error)

    def _clear_histories(self) -> None:
        for history in self._histories.values():
            history.clear()
        self._undo_entries.clear()
        self._object_undo_snapshots.clear()
        for target in self._history_layers_by_target:
            self._history_layers_by_target[target] = None
        self._latest_workspace_token = None

    def clear_history_for_layer(self, layer: object) -> None:
        for target, known_layer in tuple(self._history_layers_by_target.items()):
            if same_layer(known_layer, layer):
                self._clear_history_for_target(target)

    def _prepare_history_for_layer(self, target: str, layer: object) -> None:
        if same_layer(self._history_layers_by_target.get(target), layer):
            return
        self._clear_history_for_target(target)
        self._history_layers_by_target[target] = layer

    def _clear_history_for_target(self, target: str) -> None:
        history = self._histories.get(target)
        if history is not None:
            history.clear()
        removed_tokens = {
            entry.token for entry in self._undo_entries if entry.target == target
        }
        self._undo_entries = [entry for entry in self._undo_entries if entry.target != target]
        for token in removed_tokens:
            self._object_undo_snapshots.pop(token, None)
        self._history_layers_by_target[target] = None
        if not self._undo_entries:
            self._latest_workspace_token = None

    def _resolve_undo_entry(self, token: object | None) -> _UndoEntry | None:
        if not self._undo_entries:
            return None
        entry = self._undo_entries[-1]
        if token is None:
            return entry
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        if entry.token != expected:
            return None
        return entry

    def _find_undo_entry(self, token: object | None) -> _UndoEntry | None:
        if token is None:
            return self._resolve_undo_entry(None)
        try:
            expected = int(token)
        except (TypeError, ValueError):
            return None
        for entry in reversed(self._undo_entries):
            if entry.token == expected:
                return entry
        return None

    def _discard_undo_entry(self, token: int) -> None:
        for index in range(len(self._undo_entries) - 1, -1, -1):
            if self._undo_entries[index].token == token:
                del self._undo_entries[index]
                self._object_undo_snapshots.pop(token, None)
                return

    def _prune_relationships_to_current_labels(self) -> None:
        cilium_ids = self._current_label_ids_for_target(_CILIUM_TARGET)
        stale_parent_links = {
            int(cilium_id)
            for cilium_id in self.state.link.links
            if not self._label_exists(int(cilium_id), cilium_ids)
        }
        stale_basal_body_ids = {
            int(cilium_id)
            for cilium_id in self.state.basal_body.annotations
            if not self._label_exists(int(cilium_id), cilium_ids)
        }
        self.state.relationships.notify_cilium_ids_disappeared(
            link_ids=stale_parent_links,
            basal_body_ids=stale_basal_body_ids,
        )

    def _current_label_ids_for_target(self, target: str) -> set[int] | None:
        return self.state.live_instance_ids(target)

    def _object_mask_ids_for_target(self, target: str) -> set[int]:
        return self.state.object_mask_ids(target)

    def _selected_ids_can_delete_from_object_masks(
        self,
        *,
        ids: tuple[int, ...],
        label_mask: np.ndarray,
        target: str,
    ) -> bool:
        int_ids = tuple(int(value) for value in ids)
        if any(value <= 0 for value in int_ids):
            return False
        if len(set(int_ids)) != len(int_ids):
            return False
        live_ids = set(foreground_labels(label_mask))
        live_ids.update(self._object_mask_ids_for_target(target))
        return all(value in live_ids for value in int_ids)

    def _selected_ids_can_merge_from_object_masks(
        self,
        *,
        ids: tuple[int, ...],
        label_mask: np.ndarray,
        target: str,
    ) -> bool:
        object_masks, _, _ = self._object_state_for_target(target)
        return object_record_ops.selected_ids_can_merge_from_object_masks(
            ids=ids,
            label_mask=label_mask,
            object_masks=object_masks,
        )

    @staticmethod
    def _label_exists(label_id: int, label_ids: set[int] | None) -> bool:
        return label_ids is None or int(label_id) in label_ids

    def _prune_undo_entries_to_history_depth(self) -> None:
        live_counts = {target: history.depth() for target, history in self._histories.items()}
        kept_reversed: list[_UndoEntry] = []
        for entry in reversed(self._undo_entries):
            remaining = live_counts.get(entry.target, 0)
            if remaining <= 0:
                continue
            kept_reversed.append(entry)
            live_counts[entry.target] = remaining - 1
        self._undo_entries = list(reversed(kept_reversed))
        live_tokens = {entry.token for entry in self._undo_entries}
        for token in tuple(self._object_undo_snapshots):
            if token not in live_tokens:
                self._object_undo_snapshots.pop(token, None)

    def _current_target_id(self) -> str | None:
        target = getattr(self.state, "active_annotate_target", None)
        if target in {_CILIUM_TARGET, _NUCLEUS_TARGET}:
            return target
        return None

    def _require_current_target_id(self) -> str:
        target = self._current_target_id()
        if target is None:
            raise RuntimeError("Instance edit requires a target chosen in Masks.")
        return target

    def sync_target_from_state(self) -> None:
        target = self._current_target_id()
        if target is None:
            self.target_display_label.setText("No target (from Masks)")
        else:
            self.target_display_label.setText(f"{target.capitalize()} (from Masks)")
        self._current_target = target

    def on_active_target_changed(self) -> None:
        self._clear_split_preview()
        self._remove_split_line_layer()
        self.state.selection.clear_selection(clear_target=False)
        self._split_mode = False
        self.sync_target_from_state()
        self.refresh_controls()
        self.status_label.setText(
            "The target follows the one chosen in Masks; the mask is unchanged."
        )
