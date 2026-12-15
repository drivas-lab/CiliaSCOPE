"""Choose which per-cilium quantities to measure, over a profile that already exists.

The person picks a profile to start from and ticks quantities; each keeps
that profile's estimator and parameters. A quantity something ticked cannot
be computed without is ticked and locked, with the quantities that need it
named on hover. Saving writes a named profile the Measure tab then offers
like any other. Which quantities need which, and the saved file, are the
core's (:mod:`ciliascope.measurement.profile_checklist`); this dialog only
asks and shows.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.measurement_profile import ALL_QUANTITIES
from ciliascope.knowledge import MeasurementProfilePreset
from ciliascope.measurement.profile_checklist import (
    QUANTITY_WORDS,
    checklist_name_problem,
    checklist_selection,
    measured_quantities,
    save_checklist_preset,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role

NOTHING_TICKED_HINT = "Tick at least one measurement to save."


def _needed_by_text(needed_by: Sequence[str]) -> str:
    names = [QUANTITY_WORDS.get(item, item).lower() for item in needed_by]
    return "needed by " + ", ".join(names)


class ProfileChecklistDialog(QDialog):
    """Saves a profile measuring the ticked quantities with a base profile's estimators."""

    def __init__(
        self,
        *,
        presets: Sequence[MeasurementProfilePreset],
        base_name: str | None = None,
        user_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CiliaSCOPEProfileChecklistDialog")
        self.setWindowTitle("Choose measurements")
        self.setModal(True)
        self._presets = tuple(presets)
        self._user_dir = user_dir
        self._ticked: set[str] = set()
        self._saved_path: Path | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(tokens.field_gap_px)
        self.base_heading = QLabel("Start from", self)
        self.base_combo = QComboBox(self)
        self.base_combo.setObjectName("CiliaSCOPEProfileChecklistBaseCombo")
        for preset in self._presets:
            label = preset.title
            if preset.status != "calibrated":
                label = f"{preset.title} (exploratory)"
            self.base_combo.addItem(label, preset.name)
        self.base_heading.setBuddy(self.base_combo)
        allow_narrow_width(self.base_combo)
        layout.addWidget(self.base_heading)
        layout.addWidget(self.base_combo)
        layout.addSpacing(tokens.related_group_gap_px)

        self.quantities_heading = QLabel("Measure", self)
        layout.addWidget(self.quantities_heading)
        # A locked quantity names on hover the ticked quantities that need it.
        checklist = QVBoxLayout()
        checklist.setSpacing(2)
        self.quantity_boxes: dict[str, QCheckBox] = {}
        for quantity in ALL_QUANTITIES:
            box = QCheckBox(QUANTITY_WORDS[quantity], self)
            box.setObjectName(f"CiliaSCOPEProfileChecklist_{quantity}")
            allow_narrow_width(box)
            checklist.addWidget(box)
            self.quantity_boxes[quantity] = box
        layout.addLayout(checklist)
        layout.addSpacing(tokens.related_group_gap_px)

        self.name_heading = QLabel("Name", self)
        self.name_edit = QLineEdit(self)
        self.name_edit.setObjectName("CiliaSCOPEProfileChecklistNameEdit")
        self.name_edit.setPlaceholderText("For example: Length and area")
        self.name_heading.setBuddy(self.name_edit)
        layout.addWidget(self.name_heading)
        layout.addWidget(self.name_edit)

        # Why saving failed, after Save was clicked. Why Save is disabled
        # beforehand is on the button's tooltip.
        self.problem_label = QLabel("", self)
        self.problem_label.setProperty("ciliascope_text_role", "hint")
        self.problem_label.setWordWrap(True)
        self.problem_label.setVisible(False)
        allow_narrow_width(self.problem_label)
        layout.addWidget(self.problem_label)

        layout.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.save_button = set_button_role(QPushButton("Save", self), "primary")
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)

        for quantity, box in self.quantity_boxes.items():
            box.toggled.connect(
                lambda checked, quantity=quantity: self._on_toggled(quantity, checked)
            )
        self.base_combo.currentIndexChanged.connect(lambda _index: self._on_base_changed())
        self.name_edit.textChanged.connect(lambda _text: self._refresh())
        self.save_button.clicked.connect(self._save)
        self.cancel_button.clicked.connect(self.reject)

        if base_name is not None:
            index = self.base_combo.findData(base_name)
            if index >= 0:
                self.base_combo.setCurrentIndex(index)
        self.resize(460, self.sizeHint().height())
        self._on_base_changed()

    def saved_path(self) -> Path | None:
        """The profile file written, once the dialog was accepted; ``None`` otherwise."""

        return self._saved_path

    def saved_name(self) -> str | None:
        """The saved profile's name, by which the Measure tab selects it."""

        return None if self._saved_path is None else self._saved_path.stem

    def base_preset(self) -> MeasurementProfilePreset | None:
        name = self.base_combo.currentData()
        return next((p for p in self._presets if p.name == name), None)

    def set_ticked(self, quantities: Sequence[str]) -> None:
        """Tick exactly ``quantities`` among those the base measures."""

        base = self.base_preset()
        available = set() if base is None else set(measured_quantities(base.profile))
        self._ticked = {q for q in quantities if q in available}
        self._refresh()

    def _on_toggled(self, quantity: str, checked: bool) -> None:
        if checked:
            self._ticked.add(quantity)
        else:
            self._ticked.discard(quantity)
        self._refresh()

    def _on_base_changed(self) -> None:
        base = self.base_preset()
        available = set() if base is None else set(measured_quantities(base.profile))
        self._ticked &= available
        self._refresh()

    def _refresh(self) -> None:
        base = self.base_preset()
        available = set() if base is None else set(measured_quantities(base.profile))
        refusal: str | None = None
        try:
            selection = (
                None if base is None else checklist_selection(base.profile, self._ticked)
            )
        except ValueError as err:
            # The base cannot be measured from a checklist (it needs a
            # quantity it declines); say so and offer nothing to save.
            selection, refusal = None, f"{base.title} cannot be used: {err}."
        needed_by = {} if selection is None else dict(selection.needed_by)
        for quantity, box in self.quantity_boxes.items():
            locked = quantity in needed_by
            box.blockSignals(True)
            box.setChecked(quantity in self._ticked or locked)
            box.blockSignals(False)
            if quantity not in available:
                box.setEnabled(False)
                box.setToolTip(
                    f"Not in {base.title if base else 'these measurements'}; "
                    "start from measurements that include it."
                )
            elif locked:
                box.setEnabled(False)
                text = _needed_by_text(needed_by[quantity])
                box.setToolTip(f"Measured because it is {text}.")
            else:
                box.setEnabled(True)
                box.setToolTip("")
        reason = refusal or self._blocking_reason(selection)
        self.save_button.setEnabled(reason is None)
        self.save_button.setToolTip(
            "Save these measurements and choose them." if reason is None else reason
        )
        # A failed save is said once; the next change of ticks or name
        # takes it away.
        self.problem_label.setText("")
        self.problem_label.setVisible(False)

    def _blocking_reason(self, selection) -> str | None:
        if selection is None:
            return "No measurements to start from."
        if not selection.measured:
            return NOTHING_TICKED_HINT
        return checklist_name_problem(self.name_edit.text(), self._presets)

    def _save(self) -> None:
        base = self.base_preset()
        if base is None:
            return
        try:
            selection = checklist_selection(base.profile, self._ticked)
        except ValueError:
            self._refresh()
            return
        if self._blocking_reason(selection) is not None:
            self._refresh()
            return
        try:
            self._saved_path = save_checklist_preset(
                selection,
                base_preset=base,
                title=self.name_edit.text(),
                existing=self._presets,
                user_dir=self._user_dir,
            )
        except (OSError, ValueError) as err:
            self.problem_label.setText(user_facing_failure("Saving the profile", err))
            self.problem_label.setVisible(True)
            return
        self.accept()


__all__ = ["NOTHING_TICKED_HINT", "ProfileChecklistDialog"]
