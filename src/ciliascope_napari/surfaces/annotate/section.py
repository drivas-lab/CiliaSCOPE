"""Composition root for the Masks workflow tab."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import numpy as np

from qtpy.QtCore import QEvent, QObject, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from ciliascope.instance_edit.normalize import multi_component_label_ids
from ciliascope.instance_edit.piece_sentences import (
    SPLIT_FRAGMENTS_ACTION,
    SPLIT_FRAGMENTS_TOOLTIP,
    disconnected_fragments_sentence,
    split_fragments_helper,
)

from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, style_section_group
from ciliascope_napari.shared.overlays.object_overlap.banner import OverlapBannerManager
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.surfaces.annotate.inactive_sections_footer import InactiveSectionsFooter
from ciliascope_napari.surfaces.annotate.instance_ops.multi_instance_actions_panel import (
    MultiInstanceActionsPanel,
)
from ciliascope_napari.surfaces.annotate.palette.tool_palette import ToolPalette
from ciliascope_napari.surfaces.annotate.save.working_copy_section import (
    RESTORE_DRAFT_LABEL,
    RESTORE_DRAFT_TOOLTIP,
)
from ciliascope_napari.surfaces.annotate.widgets import TargetRadio


@dataclass(frozen=True)
class AnnotateSectionPorts:
    state: Any
    theme_broker: Any
    sample_loader_section: Any
    mask_schema_section: Any
    nucleus_object_overlay: Any
    build_tool_palette: Callable[[], ToolPalette]
    target_changed: Callable[[str], None]
    target_requested: Callable[[str], None]
    active_mask_visibility_toggled: Callable[[], None]
    merge_selected: Callable[[], None]
    delete_selected: Callable[[], None]
    after_multi_instance_action: Callable[[], None]
    set_transient_status: Callable[[str], None]
    get_action_status_text: Callable[[], str]
    split_selected: Callable[[], None]
    confirm_split: Callable[[], None]
    cancel_split: Callable[[], None]
    get_split_state: Callable[[], Any]
    refresh_overlap_banner: Callable[[], None]
    open_surface: Callable[[str], None] = lambda _key: None
    """Route to another step by key (``predict`` opens Find objects)."""
    find_objects_availability: Callable[[], tuple[bool, str | None]] = lambda: (True, None)
    """Whether a model can find objects in this image, and the reason when not."""
    masks_present: Callable[[], bool] = lambda: True
    """Whether any editable mask in this image carries pixels."""
    masks_only_in_working_copy: Callable[[], str | None] = lambda: None
    """The sentence to show while the open image's working copy holds masks,
    or a declaration of no cilia, that the folder does not hold and the
    canvas does not show; else ``None``."""
    edit_session_active: Callable[[], bool] = lambda: False
    """Whether a mask edit session is in progress. The no-masks banner
    stays hidden mid-edit: erasing an object to zero pixels must not
    replace the live Save/Discard controls' context with a claim that
    the image was never annotated."""
    disconnected_pieces: Callable[[], tuple[str, tuple[tuple[int, int], ...]]] = (
        lambda: ("cilium", ())
    )
    """The target whose mask Split fragments acts on (``nucleus`` while
    Nucleus is the target, ``cilium`` otherwise), and ``(label, piece
    count)`` for each of its labels on the canvas whose pixels are in
    disconnected pieces."""
    split_disconnected_fragments: Callable[[], None] = lambda: None
    """Give each disconnected piece on that target's mask a label of its own."""
    save_open_edit: Callable[[], bool] = lambda: True
    """Save an open mask edit before another section takes the canvas, as
    leaving the Masks tab does; ``False`` when the save is refused and the
    edit stays open."""


_NO_SAMPLE = object()


class PaletteStretchSync(QObject):
    """Report the tool palette's shown/hidden state to a layout callback."""

    def __init__(self, palette: QWidget, on_change: Callable[[bool], None], *, parent=None) -> None:
        super().__init__(parent)
        self._on_change = on_change
        palette.installEventFilter(self)
        on_change(not palette.isHidden())

    def eventFilter(self, watched, event) -> bool:
        # ShowToParent/HideToParent fire on setVisible even while the dock
        # itself is not yet on screen; Show/Hide cover the on-screen case.
        kind = event.type()
        if kind in (QEvent.Type.Show, QEvent.Type.ShowToParent):
            self._on_change(True)
        elif kind in (QEvent.Type.Hide, QEvent.Type.HideToParent):
            self._on_change(False)
        return False


class AnnotateSection(QWidget):
    """Owns the visible Masks tab composition.

    The tab hosts the mask tools and, below them, the parent-links, basal-
    body, and save-for-training sections. Which of those is active decides
    who owns canvas interaction; the section keeps that key and announces
    changes.
    """

    sub_section_changed = Signal(str)
    """The active sub-section key: ``masks``, ``links``, ``basal``, or ``save``."""

    def __init__(
        self,
        *,
        ports: AnnotateSectionPorts,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._ports = ports
        self._active_sub_section = "masks"
        self._sub_section_groups: dict[str, Any] = {}
        allow_narrow_width(self)
        self.body_layout = QVBoxLayout(self)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(4)
        self._ports.mask_schema_section.setVisible(False)

        self._build_empty_state()
        self._build_piece_notices()
        self._build_target_controls()
        self.overlap_banner = InlineBanner(parent=self)
        self.overlap_banner.setVisible(False)
        self.body_layout.addWidget(self.overlap_banner)
        self.overlap_banner_manager = OverlapBannerManager(
            banner=self.overlap_banner,
            state=self._ports.state,
        )
        self._ports.nucleus_object_overlay.set_after_refresh_callback(
            self._ports.refresh_overlap_banner
        )
        self._build_tool_palette()
        self._build_click_refusal_line()
        self.restore_button = set_button_role(
            QPushButton(RESTORE_DRAFT_LABEL, self), "secondary"
        )
        self.restore_button.setToolTip(RESTORE_DRAFT_TOOLTIP)
        allow_narrow_width(self.restore_button)
        self.body_layout.addWidget(self.restore_button)
        self.inactive_sections_footer = InactiveSectionsFooter(self)
        self.body_layout.addWidget(self.inactive_sections_footer)
        # The tab body owns the spare height; the section takes only what its
        # controls need so the hosted groups follow it without a gap.
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    # -- empty state ---------------------------------------------------------

    def _build_empty_state(self) -> None:
        self.draw_masks_button = set_button_role(
            QPushButton("Draw masks by hand", self), "primary"
        )
        self.draw_masks_button.clicked.connect(self._start_drawing_by_hand)
        self.find_objects_button = set_button_role(
            QPushButton("Find objects", self), "secondary"
        )
        self.find_objects_button.clicked.connect(lambda: self._ports.open_surface("predict"))
        # One line, the title, above the two doors: the buttons say what
        # each door does, and Find objects is shown only when a model can
        # run on this image.
        self.empty_state = EmptyStateBanner(
            "No masks in this image yet",
            "",
            (self.draw_masks_button, self.find_objects_button),
            parent=self,
        )
        self.empty_state.reason_label.setVisible(False)
        self.empty_state.setVisible(False)
        self.body_layout.addWidget(self.empty_state)
        # Shown while the open image has stored masks that are not on the
        # canvas: drawing here is not saved to the folder, and the person
        # drawing has to see why and what to do for as long as that holds.
        self.stored_masks_notice = InlineBanner(parent=self)
        self.stored_masks_notice.setVisible(False)
        self.body_layout.addWidget(self.stored_masks_notice)
        # Shown while the open image's working copy holds masks, or a
        # declaration of no cilia, that the folder does not: an image left
        # before its pixel size was set or confirmed comes back without
        # them, one whose folder write failed comes back with the folder's
        # earlier masks, and nothing is restored or written on opening.
        # The restore action below the tools brings them back.
        self.working_copy_masks_notice = InlineBanner(parent=self, tier="neutral")
        self.working_copy_masks_notice.setVisible(False)
        self.body_layout.addWidget(self.working_copy_masks_notice)
        self._drawing_sample_id: object = _NO_SAMPLE

    def _build_piece_notices(self) -> None:
        # Shown while a label of the target's mask (the nucleus mask while
        # Nucleus is the target, the cilium mask otherwise) is in
        # disconnected pieces and no edit session is open. A label drawn
        # outside a session (with napari's own paint, or one a prediction
        # left that way) is stored as it is drawn, and an edit of it is
        # refused, so this is where the person is told that an object is one
        # connected piece and given the action that makes it so. The session
        # shows its own refusal while it is open.
        self.disconnected_pieces_notice = InlineBanner(parent=self)
        self.split_fragments_button = set_button_role(
            QPushButton(SPLIT_FRAGMENTS_ACTION, self.disconnected_pieces_notice), "primary"
        )
        self.split_fragments_button.clicked.connect(
            lambda: self._ports.split_disconnected_fragments()
        )
        self.disconnected_pieces_notice.add_widget(self.split_fragments_button)
        self._pieces_notice_target = "cilium"
        self._set_split_fragments_tooltip("cilium")
        self.disconnected_pieces_notice.setVisible(False)
        self.body_layout.addWidget(self.disconnected_pieces_notice)
        # Shown after a stored copy was read back (a working copy restored,
        # an image opened again) and disconnected pieces of a label were
        # given labels of their own. The Load images tab shows the same sentence;
        # either Acknowledge takes both down.
        self.split_on_load_notice = InlineBanner(parent=self, tier="neutral")
        # The labels a Split fragments note is about, while that note is up.
        self._split_note_labels: frozenset[int] = frozenset()
        self._split_note_target = "cilium"
        self.split_on_load_acknowledge_button = set_button_role(
            QPushButton("Acknowledge", self.split_on_load_notice), "secondary"
        )
        loader = self._ports.sample_loader_section
        self.split_on_load_acknowledge_button.clicked.connect(
            loader.mask_component_split_banner_acknowledge_button.click
        )
        self.split_on_load_notice.add_widget(self.split_on_load_acknowledge_button)
        self.split_on_load_notice.setVisible(False)
        self.body_layout.addWidget(self.split_on_load_notice)
        loader.mask_component_split_notice_changed.connect(self.show_split_on_load_notice)
        # Shown when part of a stroke made outside an edit session could not
        # be kept (an object that shares pixels with another has to stay one
        # piece). The footer says it too, for a moment; this stays until it
        # is acknowledged or the same object is drawn on again, so a person
        # who looked away still learns that some of the stroke is gone.
        self.stroke_not_kept_notice = InlineBanner(parent=self)
        self.stroke_not_kept_acknowledge_button = set_button_role(
            QPushButton("Acknowledge", self.stroke_not_kept_notice), "secondary"
        )
        self.stroke_not_kept_acknowledge_button.clicked.connect(
            lambda: self.show_stroke_not_kept_notice(None)
        )
        self.stroke_not_kept_notice.add_widget(self.stroke_not_kept_acknowledge_button)
        self.stroke_not_kept_notice.setVisible(False)
        self.body_layout.addWidget(self.stroke_not_kept_notice)

    def _set_split_fragments_tooltip(self, target: str) -> None:
        # What the action does to the records of the object it splits is
        # read on hover, before the press.
        self.split_fragments_button.setToolTip(
            f"{SPLIT_FRAGMENTS_TOOLTIP} {split_fragments_helper(target)}"
        )

    def show_stroke_not_kept_notice(self, text: str | None) -> None:
        """Show, or with ``None`` take down, the sentence about a stroke that was not kept whole."""

        self.stroke_not_kept_notice.setText(text or "")
        self.stroke_not_kept_notice.setVisible(bool(text))

    def show_split_fragments_note(
        self, text: str, split_labels, target: str = "cilium"
    ) -> None:
        """Show what Split fragments did to the records of the objects it split.

        ``split_labels`` are the labels of the ``target`` mask that were in
        pieces. The note says what happened to their records (cleared, or
        moved to the nearest piece of a nucleus), which stops being true
        when Undo takes the split back, so it is taken down as soon as one
        of those labels is in pieces again.
        """

        self.show_split_on_load_notice(text)
        self._split_note_labels = frozenset(int(label) for label in split_labels)
        self._split_note_target = target

    def show_split_on_load_notice(self, text: str) -> None:
        """Show, or with an empty text take down, the sentence about labels split on reading."""

        self._split_note_labels = frozenset()
        # The sentence can run to three: one per mask and the note that the
        # masks were saved. It is set on the label directly so the last of
        # them is not cut.
        self.split_on_load_notice.message_label.setText(text)
        self.split_on_load_notice.setVisible(bool(text))

    def refresh_disconnected_pieces_notice(self) -> None:
        """Show which objects of the target are in disconnected pieces, or take the notice down."""

        if self._ports.edit_session_active():
            target, pieces = self._pieces_notice_target, ()
        else:
            target, pieces = self._ports.disconnected_pieces()
        if target != self._pieces_notice_target:
            self._pieces_notice_target = target
            self._set_split_fragments_tooltip(target)
        text = disconnected_fragments_sentence(target, pieces)
        self.disconnected_pieces_notice.message_label.setText(text)
        self.disconnected_pieces_notice.setVisible(bool(text))
        if not self._split_note_labels:
            return
        if self._split_note_target != target:
            layer = self._ports.state.target_mask_layer(self._split_note_target)
            in_pieces = (
                ()
                if layer is None
                else multi_component_label_ids(
                    np.asarray(layer.data), known_label_ids=self._split_note_labels
                )
            )
        else:
            in_pieces = pieces
        if self._split_note_labels & {int(label) for label, _count in in_pieces}:
            self.show_split_on_load_notice("")

    def _start_drawing_by_hand(self) -> None:
        self._drawing_sample_id = self._ports.state.identity.sample_id
        self.empty_state.setVisible(False)
        if self._ports.state.active_annotate_target not in {"nucleus", "cilium"}:
            self.target_radio.activate("cilium")

    def show_stored_masks_notice(self, text: str | None) -> None:
        """Show, or with ``None`` take down, the stored-masks-not-shown sentence.

        While it is up the "no masks yet" prompt is hidden: the image has
        masks, they are just not on the canvas.
        """

        self.stored_masks_notice.setText(text or "")
        self.stored_masks_notice.setVisible(bool(text))
        self.refresh_empty_state()

    def refresh_empty_state(self) -> None:
        """Show the two doors while the image has no mask pixels, unless the
        user already chose to draw this image by hand."""

        self.refresh_disconnected_pieces_notice()
        state = self._ports.state
        loaded = state.image_layer is not None or state.identity.sample_id is not None
        idle = loaded and not self._ports.edit_session_active()
        without_masks = idle and not self._ports.masks_present()
        # Asked with masks on the canvas too: they can be the folder's
        # earlier ones while the working copy holds later ones.
        note = self._ports.masks_only_in_working_copy() if idle else None
        self.working_copy_masks_notice.setText(note or "")
        self.working_copy_masks_notice.setVisible(bool(note))
        show = (
            without_masks
            and self._drawing_sample_id != state.identity.sample_id
            and self.stored_masks_notice.isHidden()
            and not note
        )
        if show:
            available, _reason = self._ports.find_objects_availability()
            self.find_objects_button.setVisible(available)
        self.empty_state.setVisible(show)

    def empty_state_buttons(self) -> list[QPushButton]:
        return [
            button
            for button in (self.draw_masks_button, self.find_objects_button)
            if button.isVisibleTo(self.empty_state)
        ]

    def empty_state_text(self) -> str:
        return self.empty_state.title_label.text()

    def _build_target_controls(self) -> None:
        self.annotate_target_group = style_section_group(QGroupBox("Target", self))
        target_layout = QVBoxLayout(self.annotate_target_group)
        target_layout.setSpacing(6)
        self.target_radio = TargetRadio(
            state=self._ports.state,
            parent=self.annotate_target_group,
        )
        self.target_radio.target_changed.connect(self._ports.target_changed)
        self.target_radio.target_requested.connect(self._ports.target_requested)
        self.target_radio.setSizePolicy(
            self.target_radio.sizePolicy().horizontalPolicy(),
            QSizePolicy.Fixed,
        )
        target_layout.addWidget(self.target_radio)

        self.show_active_mask_only_checkbox = QCheckBox(
            "Show active mask only",
            self.annotate_target_group,
        )
        allow_narrow_width(self.show_active_mask_only_checkbox)
        self.show_active_mask_only_checkbox.toggled.connect(
            lambda _checked: self._ports.active_mask_visibility_toggled()
        )
        target_layout.addWidget(self.show_active_mask_only_checkbox)
        self.body_layout.addWidget(self.annotate_target_group)

        self.multi_instance_actions_panel = MultiInstanceActionsPanel(
            state=self._ports.state,
            merge_selected=self._ports.merge_selected,
            delete_selected=self._ports.delete_selected,
            after_action=self._ports.after_multi_instance_action,
            set_transient_status=self._ports.set_transient_status,
            get_action_status_text=self._ports.get_action_status_text,
            split_selected=self._ports.split_selected,
            confirm_split=self._ports.confirm_split,
            cancel_split=self._ports.cancel_split,
            get_split_state=self._ports.get_split_state,
            parent=self,
        )
        self.body_layout.addWidget(self.multi_instance_actions_panel)

    def _build_tool_palette(self) -> None:
        self.tool_palette = self._ports.build_tool_palette()
        self.tool_palette.hide()
        self.body_layout.addWidget(self.tool_palette, 1)

    def _build_click_refusal_line(self) -> None:
        # Says why a canvas click just now selected nothing (the click
        # landed on the other target's mask, or a drawing tool holds the
        # canvas). It is set only in answer to a click and is empty
        # otherwise.
        self.annotate_target_hint_label = QLabel("", self)
        self.annotate_target_hint_label.setWordWrap(True)
        allow_narrow_width(self.annotate_target_hint_label)
        self.annotate_target_hint_label.hide()
        self.annotate_target_hint_label.setSizePolicy(
            self.annotate_target_hint_label.sizePolicy().horizontalPolicy(),
            QSizePolicy.Maximum,
        )
        self.body_layout.addWidget(self.annotate_target_hint_label)

    def register_sub_section(self, key: str, group) -> None:
        """Attach a hosted section's disclosure group under ``key``."""

        self._sub_section_groups[key] = group
        group.toggled.connect(lambda checked, key=key: self._on_group_toggled(key, checked))

    def _on_group_toggled(self, key: str, checked: bool) -> None:
        if checked:
            self.set_active_sub_section(key)
        elif self._active_sub_section == key:
            self.set_active_sub_section("masks")

    def active_sub_section(self) -> str:
        return self._active_sub_section

    def set_active_sub_section(self, key: str) -> bool:
        """Make ``key`` the section that owns interaction, unfolding its group.

        A change of section first saves an open mask edit. When that save
        is refused the edit stays open, ``key``'s group stays folded, and
        ``False`` is returned.
        """

        if key != "masks" and key not in self._sub_section_groups:
            raise ValueError(f"no sub-section {key!r} is hosted here")
        group = self._sub_section_groups.get(key)
        if key != self._active_sub_section and not self._ports.save_open_edit():
            if group is not None and group.isChecked():
                group.setChecked(False)
            return False
        if group is not None and not group.isChecked():
            group.setChecked(True)
        if key == self._active_sub_section:
            return True
        self._active_sub_section = key
        self.sub_section_changed.emit(key)
        return True
