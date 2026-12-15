"""The header above the rail: the run's name, counts, and the run line.

The opened image folder is a run to the person working on it, and the
header names it so ("Run:"), in larger type with a Rename button beside it;
the name is edited only after Rename (or a double-click on it), Enter keeps
the new name and Esc puts the old one back. Every state change a biologist
cares about is
visible here without visiting another surface: how many images the folder
has, how many have masks and measurements, and what a background run is
doing. Per-image
artifact state lives on the surfaces that own it: the image list rows,
Masks › Save for training, and the Measure results.
"""
from __future__ import annotations

from qtpy.QtCore import QEvent, QObject, Qt, Signal
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_word,
    pixel_size_value_text,
    same_calibration,
)
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope.io.calibration.pixel_size_probes import out_of_range_statement_subject


def folder_title(name: str, statuses, *, states_known: bool = True) -> str:
    """``Batch10 · 4 images · 1 with masks · 0 measured`` from the field statuses.

    With ``states_known`` false only the number of images is said
    (``Batch10 · 4 images``): the folder's record was not read, so how many
    of its images have masks or were measured is not known.
    """

    total = len(statuses)
    noun = "image" if total == 1 else "images"
    if not states_known:
        return f"{name} · {total} {noun}"
    from ciliascope.batch.object_scope import prediction_targets_for_status
    with_masks = sum(1 for s in statuses if s.has_package and (
        prediction_targets_for_status(s) != ('nucleus', 'cilium')
        or (s.nucleus_count or 0) > 0 or (s.cilium_count or 0) > 0
        or s.prediction_roles
    ))
    measured = sum(1 for s in statuses if s.phase == "measured")
    return f"{name} · {total} {noun} · {with_masks} with masks · {measured} measured"


STOP_TEXT = "Stop after this image"
STOPPING_TEXT = "Stopping after this image…"


class FolderHeader(QWidget):
    name_changed = Signal(str)
    """The user renamed the run; carries the new name."""
    stop_requested = Signal()
    """The user asked the running folder run (or live run) to stop."""
    pixel_line_shown_changed = Signal(bool)
    """The pixel-size line came into view (True) or went out of it (False)."""

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEFolderHeader")
        allow_narrow_width(self)
        self._statuses: tuple = ()
        self._states_known = True
        self._name = ""
        # The pixel size every image of the folder resolves to (None when
        # they do not share one), and the calibrated value the line last
        # showed, so the line can be said again when the first changes.
        self._folder_calibration: float | None = None
        self._shown_calibration: tuple[float, str] | None = None
        # The open image has no pixel size at all (none stated, none refused
        # for its range).
        self._pixel_size_missing = False
        # Whether the pixel-size line was in view when last announced.
        self._pixel_line_was_shown = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(tokens.dense_row_gap_px)

        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(tokens.field_gap_px)
        self.name_label = QLabel("Run:", self)
        self.name_label.setProperty("ciliascope_run_name", True)
        name_row.addWidget(self.name_label, 0)
        # The name reads as a label until Rename is pressed, so a stray click
        # and keystroke in the header cannot rename the run.
        self._renameable = True
        self.name_edit = QLineEdit(self)
        self.name_edit.setObjectName("CiliaSCOPERunNameEdit")
        self.name_edit.setProperty("ciliascope_run_name", True)
        self.name_edit.setToolTip("Name used for measurement output folders.")
        self.name_edit.editingFinished.connect(self._on_name_edited)
        self.name_edit.installEventFilter(self)
        self.name_label.setBuddy(self.name_edit)
        allow_narrow_width(self.name_edit)
        name_row.addWidget(self.name_edit, 1)
        self.rename_button = set_button_role(QPushButton("Rename", self), "secondary")
        self.rename_button.clicked.connect(self._start_renaming)
        self._show_name_as_label()
        name_row.addWidget(self.rename_button, 0)
        layout.addLayout(name_row)

        self.counts_label = QLabel("", self)
        self.counts_label.setProperty("ciliascope_text_role", "helper")
        self.counts_label.setWordWrap(True)
        allow_narrow_width(self.counts_label)
        layout.addWidget(self.counts_label)

        self.pixel_label = QLabel("", self)
        self.pixel_label.setProperty("ciliascope_text_role", "helper")
        self.pixel_label.setToolTip("The current image's pixel size and where it was read from.")
        # The line can be a sentence (a pixel size that cannot be used), so
        # it wraps at the dock's narrow width.
        self.pixel_label.setWordWrap(True)
        allow_narrow_width(self.pixel_label)
        self.pixel_label.setVisible(False)
        layout.addWidget(self.pixel_label)

        run_row = QHBoxLayout()
        run_row.setContentsMargins(0, 0, 0, 0)
        self.run_label = QLabel("", self)
        self.run_label.setProperty("ciliascope_text_role", "helper")
        self.run_label.setWordWrap(True)
        allow_narrow_width(self.run_label)
        run_row.addWidget(self.run_label, 1)
        self.stop_button = set_button_role(QPushButton(STOP_TEXT, self), "secondary")
        self.stop_button.setToolTip(
            "Finish the image being worked on, then stop. Images already "
            "done keep their results."
        )
        self.stop_button.clicked.connect(self._on_stop_clicked)
        run_row.addWidget(self.stop_button, 0)
        self.run_row_host = QWidget(self)
        self.run_row_host.setLayout(run_row)
        self.run_row_host.setVisible(False)
        allow_narrow_width(self.run_row_host)
        layout.addWidget(self.run_row_host)

        self.setVisible(False)

    # -- folder -------------------------------------------------------------

    def set_pixel_size(
        self,
        pixel_size_um: float | None,
        source: str | None,
        *,
        out_of_range_um: float | None = None,
        out_of_range_source: str | None = None,
        accepted_range_um: tuple[float, float] | None = None,
        source_word: str | None = None,
    ) -> None:
        """Show the open image's pixel size; see :meth:`_set_pixel_size`."""

        self._set_pixel_size(
            pixel_size_um,
            source,
            out_of_range_um=out_of_range_um,
            out_of_range_source=out_of_range_source,
            accepted_range_um=accepted_range_um,
            source_word=source_word,
        )
        self._announce_pixel_line()

    def pixel_line_shown(self) -> bool:
        """Whether the header is up and its pixel-size line says something."""

        return (
            not self.isHidden()
            and not self.pixel_label.isHidden()
            and bool(self.pixel_label.text())
        )

    def _announce_pixel_line(self) -> None:
        shown = self.pixel_line_shown()
        if shown != self._pixel_line_was_shown:
            self._pixel_line_was_shown = shown
            self.pixel_line_shown_changed.emit(shown)

    def _set_pixel_size(
        self,
        pixel_size_um: float | None,
        source: str | None,
        *,
        out_of_range_um: float | None = None,
        out_of_range_source: str | None = None,
        accepted_range_um: tuple[float, float] | None = None,
        source_word: str | None = None,
    ) -> None:
        """Show the current image's calibration, re-read on every image switch.

        ``source_word`` is the word said after the value, as the Load images
        tab says it (the folder's choice, for a value a source chosen for
        the folder settled); without it the word for ``source``.

        ``out_of_range_um`` is a pixel size the image states that lies
        outside ``accepted_range_um``, the range a sample-plane pixel size
        is accepted in, and ``out_of_range_source`` where it states it
        (the pixel-size source key, any source). It cannot be used,
        so the line says what the file states and that the
        pixel size has to be entered.
        """

        self._shown_calibration = None
        self._pixel_size_missing = False
        if (
            pixel_size_um is None
            and out_of_range_um is not None
            and accepted_range_um is not None
        ):
            low, high = accepted_range_um
            subject = out_of_range_statement_subject(out_of_range_source or "")
            stated = (
                f"{subject} {pixel_size_value_text(out_of_range_um)} µm/px, "
                f"outside the accepted {low:g} to {high:g} µm/px"
            )
            self.pixel_label.setText(f"{stated}. Enter the pixel size.")
            self.pixel_label.setVisible(True)
            return
        if pixel_size_um is None:
            self._pixel_size_missing = True
            self._show_missing_pixel_size()
            return
        self._shown_calibration = (
            float(pixel_size_um),
            pixel_size_source_word(source) if source_word is None else source_word,
        )
        self._show_calibration()

    def set_folder_calibration(self, pixel_size_um: float | None) -> None:
        """Take the pixel size every image of the folder resolves to, or None.

        The line states the open image's pixel size. When that is the value
        every image of the folder resolves to, the line reads as the
        folder's, and the image list leaves it off the rows. Otherwise (an
        image with no pixel size, images that disagree, files
        not read yet, or a value typed for this image alone) the line says
        the value is this image's, so it is never read as the whole folder's.
        """

        self._folder_calibration = pixel_size_um
        if self._shown_calibration is not None:
            self._show_calibration()

    def _show_calibration(self) -> None:
        value, words = self._shown_calibration
        text = f"{pixel_size_value_text(value)} µm/px"
        text = f"{text} ({words})" if words else text
        folder_wide = self._folder_calibration is not None and same_calibration(
            self._folder_calibration, value
        )
        if self._name and not folder_wide:
            text = f"This image: {text}"
        self.pixel_label.setText(text)
        self.pixel_label.setVisible(True)

    def _show_missing_pixel_size(self) -> None:
        # An image without a pixel size cannot be measured; inside an open
        # folder the line says so rather than going blank, which would read
        # as nothing to report.
        self.pixel_label.setText(
            "This image has no pixel size. Enter it on the Load images tab."
            if self._name
            else ""
        )
        self.pixel_label.setVisible(bool(self._name))

    def pixel_size_text(self) -> str:
        return self.pixel_label.text()

    def set_folder(self, name: str | None, statuses, *, states_known: bool = True) -> None:
        """Show ``name`` and the counts derived from ``statuses``; None clears.

        ``states_known`` false says that the statuses only list the images
        (the folder's record was not read); the header then gives the number
        of images and no count of masks or measurements.
        """

        self._states_known = states_known
        if name is None:
            self._name = ""
            self._statuses = ()
            self.name_edit.setText("")
            self.counts_label.setText("")
            self.setVisible(False)
            self._announce_pixel_line()
            return
        self._name = name
        self._statuses = tuple(statuses)
        if self.name_edit.text() != name:
            self.name_edit.setText(name)
        self.counts_label.setText(self._title(name).split(" · ", 1)[1])
        self.setVisible(True)
        if self._shown_calibration is not None:
            self._show_calibration()
        elif self._pixel_size_missing:
            self._show_missing_pixel_size()
        self._announce_pixel_line()

    def _title(self, name: str) -> str:
        return folder_title(name, self._statuses, states_known=self._states_known)

    def title_text(self) -> str:
        if not self._name:
            return ""
        return self._title(self.name_edit.text().strip() or self._name)

    def set_name_editable(self, editable: bool, reason: str | None = None) -> None:
        """Allow or refuse renaming; ``reason`` says why when refused."""

        self._renameable = editable
        if not editable:
            self._show_name_as_label()
        self.rename_button.setEnabled(editable)
        self.rename_button.setToolTip(
            "" if editable else (reason or "This run cannot be renamed here.")
        )

    def is_renaming(self) -> bool:
        return not self.name_edit.isReadOnly()

    def _show_name_as_label(self) -> None:
        self.name_edit.setReadOnly(True)
        self.name_edit.setFrame(False)
        self.name_edit.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.name_edit.deselect()

    def _start_renaming(self) -> None:
        if not self._renameable:
            return
        self.name_edit.setReadOnly(False)
        self.name_edit.setFrame(True)
        self.name_edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt override)
        if watched is self.name_edit:
            if (
                event.type() == QEvent.Type.MouseButtonDblClick
                and not self.is_renaming()
            ):
                self._start_renaming()
                return True
            if (
                event.type() == QEvent.Type.ShortcutOverride
                and event.key() == Qt.Key.Key_Escape
                and self.is_renaming()
            ):
                # Esc belongs to the name while it is being edited, not to
                # the dock's own Esc shortcut.
                event.accept()
                return True
            if (
                event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key.Key_Escape
                and self.is_renaming()
            ):
                # Esc puts the name back as it was and ends the renaming.
                self.name_edit.setText(self._name)
                self._show_name_as_label()
                return True
        return super().eventFilter(watched, event)

    def _on_name_edited(self) -> None:
        if not self.is_renaming():
            return
        name = self.name_edit.text().strip()
        self._show_name_as_label()
        if not name or name == self._name:
            self.name_edit.setText(self._name)
            return
        self._name = name
        self.counts_label.setText(self._title(name).split(" · ", 1)[1])
        self.name_changed.emit(name)

    # -- run line -----------------------------------------------------------

    def set_run_text(
        self,
        text: str,
        *,
        running: bool,
        stop_text: str = STOP_TEXT,
        stop_tooltip: str | None = None,
        stopping: bool = False,
    ) -> None:
        """Show the run line and its stop button.

        ``stop_text`` and ``stop_tooltip`` are the button's label and
        tooltip, the same as the run panel's own stop button carries;
        ``stopping`` says a stop was already asked for, so the button stays
        disabled until the run ends.
        """

        self.run_label.setText(text)
        self.stop_button.setVisible(running)
        self.stop_button.setText(stop_text)
        if stop_tooltip is not None:
            self.stop_button.setToolTip(stop_tooltip)
        self.stop_button.setEnabled(running and not stopping)
        self.run_row_host.setVisible(bool(text))

    def _on_stop_clicked(self) -> None:
        # Disabled at once, so a second click cannot ask again while the run
        # finishes the image it is on.
        self.stop_button.setEnabled(False)
        self.stop_button.setText(STOPPING_TEXT)
        self.stop_requested.emit()


__all__ = ["FolderHeader", "folder_title"]
