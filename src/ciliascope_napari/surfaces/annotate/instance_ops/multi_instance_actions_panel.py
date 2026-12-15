"""Multi-instance actions for Annotate selections.

This panel is the canonical surface for Merge, Split, and Delete on the
Masks tab. Wrap-merge is not offered here: it is reachable from the
save-time connectivity gate, where the refusal names the condition it
resolves.

Visibility rules:

- Delete is visible whenever at least one instance is selected.
- Merge is visible whenever at least two instances are selected.
- Split is visible whenever exactly one instance is selected.
- When the user is in the middle of an in-flight line-split (between
  clicking Split and clicking Apply or Cancel), the Merge / Split /
  Delete trio is replaced by an Apply / Cancel pair. Apply stays
  disabled, its tooltip saying what to draw, until the drawn line
  produces a usable preview.

The panel itself appears between the selection panel and the tool
palette while a selection exists; both target masks share the same
panel layout so the user surface does not change with the radio.
"""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtWidgets import (
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.status.inline_banner import InlineBanner

# Callable shape: returns (is_in_split_mode, split_preview_ready).
SplitStateGetter = Callable[[], tuple[bool, bool]]


def _default_split_state() -> tuple[bool, bool]:
    return (False, False)


def _merge_tooltip(target: str | None) -> str:
    """What Merge does to the selected objects of ``target``.

    Nuclei are merged into the convex hull of their union, so background
    between them becomes nucleus; cilia are relabelled only where they
    touch, and the pixels stay as drawn.
    """

    if target == "nucleus":
        return "Joins them into one outline; the gap between them is filled."
    return "Joins touching cilia into one."


class MultiInstanceActionsPanel(QWidget):
    """Expose Merge / Split / Delete for the current Annotate selection."""

    def __init__(
        self,
        *,
        state: AnnotationState,
        merge_selected: Callable[[], bool | None],
        delete_selected: Callable[[], bool | None],
        after_action: Callable[[], None],
        split_selected: Callable[[], None] | None = None,
        confirm_split: Callable[[], None] | None = None,
        cancel_split: Callable[[], None] | None = None,
        get_split_state: SplitStateGetter | None = None,
        set_transient_status: Callable[[str], None] | None = None,
        get_action_status_text: Callable[[], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._merge_selected = merge_selected
        self._delete_selected = delete_selected
        self._after_action = after_action
        self._split_selected = split_selected
        self._confirm_split = confirm_split
        self._cancel_split = cancel_split
        self._get_split_state = get_split_state or _default_split_state
        # The dock footer aggregates transient confirmations for every
        # workflow surface. The instance-edit section already writes a
        # per-action status line ("merged ids (12, 14)", "deleted id 12")
        # on its private status_label; route that line into the footer
        # so the annotator sees a confirmation in the place they read
        # for status. ``get_action_status_text`` reads the section's
        # latest line; ``set_transient_status`` posts it to the footer.
        self._set_transient_status = set_transient_status or (lambda _msg: None)
        self._get_action_status_text = get_action_status_text or (lambda: "")
        self.setObjectName("annotateMultiInstanceActionsPanel")
        allow_narrow_width(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.status_banner = InlineBanner("", parent=self)
        self.status_banner.setObjectName("multiInstanceStatusBanner")
        self.status_label = self.status_banner.message_label
        self.dismiss_status_button = set_button_role(
            QPushButton("Dismiss", self.status_banner), "secondary"
        )
        self.dismiss_status_button.clicked.connect(self.hide_status)
        self.status_banner.add_widget(self.dismiss_status_button)
        self.status_banner.setVisible(False)
        layout.addWidget(self.status_banner)

        self.merge_button = set_button_role(QPushButton(self), "primary")
        self.merge_button.setObjectName("multiInstanceMergeButton")
        self.merge_button.clicked.connect(self._on_merge_clicked)
        layout.addWidget(self.merge_button)

        # Secondary: with one object selected the bar's Edit button is the
        # primary action, and two filled buttons would compete.
        self.split_button = set_button_role(QPushButton(self), "secondary")
        self.split_button.setObjectName("multiInstanceSplitButton")
        self.split_button.setToolTip("Cut this object in two with a line.")
        self.split_button.clicked.connect(self._on_split_clicked)
        layout.addWidget(self.split_button)

        self.delete_button = set_button_role(QPushButton(self), "destructive")
        self.delete_button.setObjectName("multiInstanceDeleteButton")
        self.delete_button.clicked.connect(self._on_delete_clicked)
        layout.addWidget(self.delete_button)

        self.apply_split_button = set_button_role(
            QPushButton("Apply cut", self), "primary"
        )
        self.apply_split_button.setObjectName("multiInstanceApplySplitButton")
        self.apply_split_button.clicked.connect(self._on_apply_split_clicked)
        layout.addWidget(self.apply_split_button)

        self.cancel_split_button = set_button_role(
            QPushButton("Cancel cut", self), "secondary"
        )
        self.cancel_split_button.setObjectName("multiInstanceCancelSplitButton")
        self.cancel_split_button.clicked.connect(self._on_cancel_split_clicked)
        layout.addWidget(self.cancel_split_button)

        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Maximum)
        # While an edit / add session is live the bar's Save / Discard is
        # the only standing action pair; the multi-instance Split / Delete
        # would otherwise out-shout it. Suppress the whole panel for the
        # session's duration and restore it from the selection state when
        # the session ends. The last ``is_neutral`` is remembered so a
        # session-active toggle can re-evaluate without a fresh caller.
        self._session_active = False
        self._last_is_neutral = True
        self.refresh(is_neutral=True)

    def set_session_active(self, active: bool) -> None:
        """Hide the panel while an edit / add session is live, and
        restore it from the current selection when the session ends.

        Symmetric with the tool palette's Stop-tool suppression: the
        edit coordinator drives both from its single session-active
        chokepoint so the standing actions and the in-session controls
        never show at once.
        """
        self._session_active = bool(active)
        self.refresh(is_neutral=self._last_is_neutral)

    def refresh(self, *, is_neutral: bool) -> None:
        self._last_is_neutral = is_neutral
        selected_ids = tuple(int(v) for v in self._state.selected_ids if int(v) > 0)
        count = len(selected_ids)
        in_split_mode, preview_ready = self._get_split_state()
        visible = is_neutral and not self._session_active and (count >= 1 or in_split_mode)
        self.setVisible(visible)
        if not visible:
            self.merge_button.setVisible(False)
            self.split_button.setVisible(False)
            self.delete_button.setVisible(False)
            self.apply_split_button.setVisible(False)
            self.cancel_split_button.setVisible(False)
            self.hide_status()
            return

        if in_split_mode:
            # During the split flow, replace the action trio with the
            # Apply / Cancel pair; Apply's tooltip names the remaining step.
            self.merge_button.setVisible(False)
            self.split_button.setVisible(False)
            self.delete_button.setVisible(False)
            self.apply_split_button.setVisible(True)
            self.apply_split_button.setEnabled(preview_ready)
            self.apply_split_button.setToolTip(
                "" if preview_ready else "Draw a line across the object to cut it in two."
            )
            self.cancel_split_button.setVisible(True)
            return

        self.apply_split_button.setVisible(False)
        self.cancel_split_button.setVisible(False)

        # The selection chip above names what is selected, so the captions
        # carry no count of their own.
        self.delete_button.setText("Delete")
        self.delete_button.setToolTip(
            "Remove the selected objects and their links. Ctrl+Z restores them."
        )
        self.delete_button.setVisible(True)
        self.merge_button.setText("Merge")
        self.merge_button.setToolTip(_merge_tooltip(self._state.active_annotate_target))
        self.merge_button.setVisible(count >= 2)
        # Split is only meaningful for a single instance; if no split
        # wiring was provided, the button stays hidden so this panel
        # remains usable from tests that exercise Merge / Delete only.
        split_available = self._split_selected is not None and count == 1
        self.split_button.setText("Cut with a line")
        self.split_button.setVisible(split_available)

    def _on_merge_clicked(self) -> None:
        accepted = self._merge_selected()
        if accepted is True:
            self.hide_status()
            self._post_action_confirmation()
        self._after_action()

    def _on_delete_clicked(self) -> None:
        self.hide_status()
        applied = self._delete_selected()
        if applied is True:
            self._post_action_confirmation()
        self._after_action()

    def _post_action_confirmation(self) -> None:
        # Read the section's status text only after a confirmed
        # success; an early-bail action (read-only target, no
        # selection, push/apply refusal) writes its refusal message to
        # the same status_label and the dock footer would otherwise
        # surface that refusal as a success confirmation. Guard the
        # getter against teardown races: AttributeError when the
        # section is gone, RuntimeError when the wrapped Qt label has
        # been deleted but the Python proxy is still live.
        try:
            raw = self._get_action_status_text()
        except (AttributeError, RuntimeError):
            return
        message = (raw or "").strip()
        if message:
            self._set_transient_status(message)

    def _on_split_clicked(self) -> None:
        if self._split_selected is None:
            return
        self.hide_status()
        self._split_selected()
        self._after_action()

    def _on_apply_split_clicked(self) -> None:
        if self._confirm_split is None:
            return
        self.hide_status()
        self._confirm_split()
        self._after_action()

    def _on_cancel_split_clicked(self) -> None:
        if self._cancel_split is None:
            return
        self.hide_status()
        self._cancel_split()
        self._after_action()

    def show_status(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_banner.setVisible(bool(message))

    def hide_status(self) -> None:
        self.status_label.setText("")
        self.status_banner.setVisible(False)

    def status_text(self) -> str:
        return self.status_label.text()
