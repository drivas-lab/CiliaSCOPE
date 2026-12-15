"""Small widgets used by the Run surface."""

from __future__ import annotations

from collections.abc import Callable

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.inference.postprocess.nucleus_postprocess import (
    DEFAULT_MIN_NUCLEUS_DIAMETER_UM,
    TYPICAL_MAX_NUCLEUS_DIAMETER_UM,
)
from ciliascope.preferences.preferences_model import (
    CILIUM_FILTER_LENGTH_DECIMALS,
    CILIUM_FILTER_MAX_LENGTH_RANGE_UM,
    CILIUM_FILTER_MAX_MEAN_INTENSITY,
    CILIUM_FILTER_MIN_LENGTH_RANGE_UM,
    CILIUM_FILTER_MIN_AREA_RANGE_UM2,
    CILIUM_FILTER_MIN_ASPECT_RANGE,
    CILIUM_FILTER_MIN_MAJOR_RANGE_UM,
    NUCLEUS_FILTER_MAX_DIAMETER_RANGE_UM,
    NUCLEUS_FILTER_MIN_DIAMETER_RANGE_UM,
    NUCLEUS_INFERENCE_DIAMETER_RANGE_UM,
)
from ciliascope_napari.shared.chrome import LabeledSpinBoxRow, UmSpinBox
from ciliascope_napari.shared.chrome.dock_input_widgets import (
    DockDoubleSpinBox,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, center_spinbox
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_hint_role
from ciliascope_napari.shared.chrome.wrapping_controls import WrappingPushButton
from ciliascope_napari.surfaces.run.presentation import (
    RunCancelButtonState,
    RunFailureDetailsPanelState,
    RunWarningDetailsButtonState,
    present_failure_details_cleared,
    present_failure_details_populated,
    present_failure_details_toggled,
    present_warning_details_button,
)


class RunOptionsGroup(QWidget):
    """Small collapsible container for advanced run parameters.

    Accepts either a static title string or a zero-arg callable. The
    callable form lets the header reflect current state, e.g. the
    nucleus-inference group surfacing the diameter value while
    collapsed. ``expanded`` is whether it opens unfolded.
    """

    def __init__(
        self,
        title: str | Callable[[], str],
        *,
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if callable(title):
            self._title_provider: Callable[[], str] = title
        else:
            self._title_provider = lambda value=title: value
        self.header_button = QToolButton(self)
        self.header_button.setCheckable(True)
        self.header_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header_button.toggled.connect(self.set_expanded)

        self.content_widget = QWidget(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header_button)
        layout.addWidget(self.content_widget)

        self.refresh_title()
        self.set_expanded(expanded)

    @property
    def title(self) -> str:
        return self._title_provider()

    def refresh_title(self) -> None:
        self.header_button.setText(self._title_provider())

    def is_expanded(self) -> bool:
        return not self.content_widget.isHidden()

    def set_expanded(self, expanded: bool) -> None:
        if self.header_button.isChecked() != expanded:
            self.header_button.setChecked(expanded)
        self.header_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content_widget.setVisible(expanded)


class RunExecutionControls(QWidget):
    """Run, progress, warning, and failure-details controls for one target."""

    def __init__(
        self,
        *,
        run_text: str,
        replace_text: str,
        on_run_clicked: Callable[[], None],
        on_cancel_clicked: Callable[[], None],
        on_replace_clicked: Callable[[], None],
        on_warning_details_clicked: Callable[[QPushButton], None],
        on_show_details_toggled: Callable[[bool], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)

        self.run_button = set_button_role(QPushButton(run_text, self), "primary")
        self.run_button.clicked.connect(on_run_clicked)
        allow_narrow_width(self.run_button)

        self.cancel_button = set_button_role(QPushButton("Cancel", self), "secondary")
        self.cancel_button.clicked.connect(on_cancel_clicked)
        self.cancel_button.setVisible(False)
        allow_narrow_width(self.cancel_button)

        self.replace_button = set_button_role(
            WrappingPushButton(replace_text, self), "destructive"
        )
        self.replace_button.clicked.connect(on_replace_clicked)
        allow_narrow_width(self.replace_button)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        allow_narrow_width(self.progress_bar)

        self.status_label = QLabel("idle", self)
        self.status_label.setWordWrap(True)

        self.warning_details_button = set_button_role(
            QPushButton("Warning details", self),
            "secondary",
        )
        self.warning_details_button.clicked.connect(
            lambda: on_warning_details_clicked(self.warning_details_button)
        )
        self.warning_details_button.setVisible(False)
        allow_narrow_width(self.warning_details_button)

        self.show_details_button = QToolButton(self)
        self.show_details_button.setText("Show details")
        self.show_details_button.setCheckable(True)
        self.show_details_button.setVisible(False)
        self.show_details_button.toggled.connect(on_show_details_toggled)
        allow_narrow_width(self.show_details_button)

        self.details_panel = QTextEdit(self)
        self.details_panel.setReadOnly(True)
        self.details_panel.setVisible(False)
        self.details_panel.setFrameShape(QFrame.StyledPanel)
        self.details_panel.setMaximumHeight(180)
        allow_narrow_width(self.details_panel)

    def set_warning_details(
        self,
        details: str,
        *,
        button_text: str = "Details",
    ) -> None:
        self.apply_warning_details_button_state(
            present_warning_details_button(
                details=details,
                button_text=button_text,
            )
        )

    def set_status_message(
        self,
        message: str,
        *,
        tooltip: str = "",
        details_button_text: str = "Details",
    ) -> None:
        self.status_label.setText(message)
        self.status_label.setToolTip(tooltip)
        self.set_warning_details(tooltip, button_text=details_button_text)

    def set_failure_status(self, message: str, *, tooltip: str) -> None:
        self.status_label.setText(message)
        self.status_label.setToolTip(tooltip)
        self.set_warning_details("")

    def set_status_text(self, message: str) -> None:
        self.status_label.setText(message)

    def set_status_tooltip(self, tooltip: str) -> None:
        self.status_label.setToolTip(tooltip)

    def apply_warning_details_button_state(
        self,
        state: RunWarningDetailsButtonState,
    ) -> None:
        self.warning_details_button.setVisible(state.visible)
        self.warning_details_button.setEnabled(state.enabled)
        self.warning_details_button.setText(state.text)
        self.warning_details_button.setToolTip(state.tooltip)

    def apply_cancel_button_state(self, state: RunCancelButtonState) -> None:
        self.cancel_button.setText(state.text)
        self.cancel_button.setEnabled(state.enabled)
        if state.tooltip is not None:
            self.cancel_button.setToolTip(state.tooltip)
        self.cancel_button.setVisible(state.visible)

    def populate_failure_details(self, *, report: object, log_directory: str) -> None:
        self.apply_failure_details_panel_state(
            present_failure_details_populated(
                report=report,
                log_directory=log_directory,
            )
        )

    def set_failure_details_cleared(self) -> None:
        self.apply_failure_details_panel_state(present_failure_details_cleared())

    def set_failure_details_toggled(self, checked: bool) -> None:
        self.apply_failure_details_panel_state(present_failure_details_toggled(checked))

    def apply_failure_details_panel_state(
        self,
        state: RunFailureDetailsPanelState,
    ) -> None:
        if state.button_checked is not None:
            self.show_details_button.setChecked(state.button_checked)
        if state.button_visible is not None:
            self.show_details_button.setVisible(state.button_visible)
        if state.button_text is not None:
            self.show_details_button.setText(state.button_text)
        if state.panel_visible is not None:
            self.details_panel.setVisible(state.panel_visible)
        if state.panel_text is not None:
            self.details_panel.setPlainText(state.panel_text)


class RunExecutionControlsAdapter:
    """Target routing for the nucleus and cilium execution widgets of Find objects."""

    def __init__(
        self,
        *,
        nucleus: RunExecutionControls,
        cilium: RunExecutionControls,
    ) -> None:
        self._nucleus = nucleus
        self._cilium = cilium

    def controls_for_target(self, target: str) -> RunExecutionControls | None:
        if target == "nucleus":
            return self._nucleus
        if target == "cilium":
            return self._cilium
        return None

    def controls_for_cancel_button(
        self,
        button: QPushButton,
    ) -> RunExecutionControls | None:
        return self._controls_for_member(button, "cancel_button")

    def apply_cancel_button_state(
        self,
        button: QPushButton,
        state: RunCancelButtonState,
    ) -> None:
        controls = self.controls_for_cancel_button(button)
        if controls is not None:
            controls.apply_cancel_button_state(state)

    def controls_for_details(
        self,
        *,
        details_text: QTextEdit,
        details_button: QToolButton,
    ) -> RunExecutionControls | None:
        for controls in self._all_controls():
            if (
                details_text is controls.details_panel
                and details_button is controls.show_details_button
            ):
                return controls
        return None

    def populate_failure_panel(
        self,
        *,
        details_text: QTextEdit,
        details_button: QToolButton,
        report: object,
        log_directory: str,
    ) -> None:
        controls = self.controls_for_details(
            details_text=details_text,
            details_button=details_button,
        )
        if controls is not None:
            controls.populate_failure_details(
                report=report,
                log_directory=log_directory,
            )

    def clear_failure_panel(self, target: str) -> None:
        controls = self.controls_for_target(target)
        if controls is not None:
            controls.set_failure_details_cleared()

    def set_failure_details_toggled(self, target: str, checked: bool) -> None:
        controls = self.controls_for_target(target)
        if controls is not None:
            controls.set_failure_details_toggled(checked)

    def apply_failure_details_panel_state(
        self,
        *,
        details_text: QTextEdit,
        details_button: QToolButton,
        state: RunFailureDetailsPanelState,
    ) -> None:
        controls = self.controls_for_details(
            details_text=details_text,
            details_button=details_button,
        )
        if controls is not None:
            controls.apply_failure_details_panel_state(state)

    def controls_for_status_label(
        self,
        label: QLabel,
    ) -> RunExecutionControls | None:
        return self._controls_for_member(label, "status_label")

    def owned_controls_for_status_label(
        self,
        label: QLabel,
    ) -> RunExecutionControls | None:
        return self.controls_for_status_label(label)

    def set_status_visual_state(
        self,
        label: QLabel,
        message: str,
        *,
        tooltip: str = "",
        details_button_text: str = "Details",
    ) -> None:
        controls = self.owned_controls_for_status_label(label)
        if controls is not None:
            controls.set_status_message(
                message,
                tooltip=tooltip,
                details_button_text=details_button_text,
            )

    def set_status_text(self, label: QLabel, message: str) -> None:
        controls = self.owned_controls_for_status_label(label)
        if controls is not None:
            controls.set_status_text(message)

    def set_status_tooltip(self, label: QLabel, tooltip: str) -> None:
        controls = self.owned_controls_for_status_label(label)
        if controls is not None:
            controls.set_status_tooltip(tooltip)

    def set_failure_status(self, label: QLabel, message: str, *, tooltip: str) -> None:
        controls = self.owned_controls_for_status_label(label)
        if controls is not None:
            controls.set_failure_status(message, tooltip=tooltip)

    def controls_for_warning_button(
        self,
        button: QPushButton,
    ) -> RunExecutionControls | None:
        return self._controls_for_member(button, "warning_details_button")

    def apply_warning_details_button_state(
        self,
        button: QPushButton,
        state: RunWarningDetailsButtonState,
    ) -> None:
        controls = self.controls_for_warning_button(button)
        if controls is not None:
            controls.apply_warning_details_button_state(state)

    def warning_button_for_target(self, target: str) -> QPushButton | None:
        controls = self.controls_for_target(target)
        if controls is None:
            return None
        return controls.warning_details_button

    def set_warning_details(
        self,
        label: QLabel,
        details: str,
        *,
        button_text: str = "Details",
    ) -> None:
        controls = self.controls_for_status_label(label)
        if controls is not None:
            controls.set_warning_details(details, button_text=button_text)

    def _controls_for_member(
        self,
        widget: object,
        member_name: str,
    ) -> RunExecutionControls | None:
        for controls in self._all_controls():
            if widget is getattr(controls, member_name):
                return controls
        return None

    def _all_controls(self) -> tuple[RunExecutionControls, RunExecutionControls]:
        return (self._nucleus, self._cilium)


class RunNucleusDiameterControls(QWidget):
    """Nucleus inference and filter diameter controls for Find objects."""

    def __init__(
        self,
        *,
        title: str | Callable[[], str],
        inference_diameter_um: float,
        auto_diameter: bool,
        min_diameter_um: float,
        max_diameter_um: float | None,
        recover_edge_truncated: bool,
        edge_recovery_available: bool,
        min_visible_arc_angle_deg: float,
        on_inference_diameter_changed: Callable[[float], None],
        on_auto_diameter_toggled: Callable[[bool], None],
        on_filter_changed: Callable[[], None],
        on_edge_recovery_toggled: Callable[[bool], None],
        on_min_visible_arc_angle_changed: Callable[[float], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)

        # Open from the start: the nucleus size and diameter values every run
        # applies are in view without a click.
        self.nucleus_diameter_options_group = RunOptionsGroup(
            title, expanded=True, parent=self
        )
        self.nucleus_inference_options_group = self.nucleus_diameter_options_group
        self.nucleus_filter_options_group = self.nucleus_diameter_options_group
        self.diameter_form = QFormLayout(
            self.nucleus_diameter_options_group.content_widget
        )
        self.diameter_form.setContentsMargins(0, 0, 0, 0)
        self.diameter_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.diameter_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        self.nucleus_inference_diameter_spin = UmSpinBox(
            decimals=1,
            min_um=NUCLEUS_INFERENCE_DIAMETER_RANGE_UM[0],
            max_um=NUCLEUS_INFERENCE_DIAMETER_RANGE_UM[1],
            parent=self,
        )
        self.nucleus_inference_diameter_spin.setSingleStep(1.0)
        self.nucleus_inference_diameter_spin.setValue(float(inference_diameter_um))
        nucleus_diameter_tooltip = (
            "Typical nucleus diameter; the image is rescaled so it spans 30 px."
        )
        self.nucleus_inference_diameter_spin.valueChanged.connect(
            on_inference_diameter_changed
        )
        self.nucleus_inference_diameter_row = LabeledSpinBoxRow(
            "Diameter",
            nucleus_diameter_tooltip,
            spinbox=self.nucleus_inference_diameter_spin,
            parent=self,
        )
        self.nucleus_inference_diameter_label = self.nucleus_inference_diameter_row.label

        # A check box label does not wrap, so it stays short enough for the
        # narrowest dock at the platform's larger default font; it sits
        # directly under the Diameter row, which says what it estimates.
        self.nucleus_inference_auto_diameter_check = QCheckBox(
            "Native resolution (no rescaling)",
            self,
        )
        self.nucleus_inference_auto_diameter_check.setChecked(bool(auto_diameter))
        self.nucleus_inference_auto_diameter_check.setToolTip(
            "Use the image at its native resolution. Untick to rescale it by a "
            "nucleus diameter."
        )
        self.nucleus_inference_auto_diameter_check.toggled.connect(
            on_auto_diameter_toggled
        )
        allow_narrow_width(self.nucleus_inference_auto_diameter_check)
        self.nucleus_inference_diameter_spin.setEnabled(
            not self.nucleus_inference_auto_diameter_check.isChecked()
        )
        self.diameter_form.addRow(self.nucleus_inference_diameter_row)
        self.diameter_form.addRow(self.nucleus_inference_auto_diameter_check)

        self.nucleus_min_diameter_spin = DockDoubleSpinBox(self)
        center_spinbox(self.nucleus_min_diameter_spin)
        self.nucleus_min_diameter_spin.setRange(*NUCLEUS_FILTER_MIN_DIAMETER_RANGE_UM)
        self.nucleus_min_diameter_spin.setDecimals(1)
        self.nucleus_min_diameter_spin.setSingleStep(0.5)
        self.nucleus_min_diameter_spin.setSuffix(" µm")
        self.nucleus_min_diameter_spin.setValue(float(min_diameter_um))
        self.nucleus_min_diameter_spin.setKeyboardTracking(False)
        self.nucleus_min_diameter_spin.setToolTip(
            "Found nuclei narrower than this are removed; "
            f"default {DEFAULT_MIN_NUCLEUS_DIAMETER_UM:g} µm."
        )
        self.nucleus_min_diameter_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.nucleus_min_diameter_spin)

        self.nucleus_max_diameter_spin = DockDoubleSpinBox(self)
        center_spinbox(self.nucleus_max_diameter_spin)
        # Zero is shown as "off": no upper bound.
        self.nucleus_max_diameter_spin.setRange(0.0, NUCLEUS_FILTER_MAX_DIAMETER_RANGE_UM[1])
        self.nucleus_max_diameter_spin.setDecimals(1)
        self.nucleus_max_diameter_spin.setSingleStep(0.5)
        self.nucleus_max_diameter_spin.setSuffix(" µm")
        self.nucleus_max_diameter_spin.setSpecialValueText("off")
        self.nucleus_max_diameter_spin.setValue(
            0.0 if max_diameter_um is None else float(max_diameter_um)
        )
        self.nucleus_max_diameter_spin.setKeyboardTracking(False)
        self.nucleus_max_diameter_spin.setToolTip(
            "Found nuclei wider than this are removed; off keeps every size. "
            f"Nuclei are rarely over {TYPICAL_MAX_NUCLEUS_DIAMETER_UM:g} µm."
        )
        self.nucleus_max_diameter_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.nucleus_max_diameter_spin)
        self.diameter_form.addRow("min diameter", self.nucleus_min_diameter_spin)
        self.diameter_form.addRow("max diameter", self.nucleus_max_diameter_spin)

        self.nucleus_recover_edge_truncated_check = QCheckBox(
            "Keep nuclei cut by the edge",
            self,
        )
        self.nucleus_recover_edge_truncated_check.setChecked(
            bool(recover_edge_truncated)
        )
        self.nucleus_recover_edge_truncated_check.setEnabled(
            bool(edge_recovery_available)
        )
        self.nucleus_recover_edge_truncated_check.setToolTip(
            "A nucleus cut by the edge is kept when a circle fit to its visible "
            "outline passes the size filter."
        )
        self.nucleus_recover_edge_truncated_check.toggled.connect(
            on_edge_recovery_toggled
        )
        allow_narrow_width(self.nucleus_recover_edge_truncated_check)
        self.diameter_form.addRow(self.nucleus_recover_edge_truncated_check)

        self.nucleus_min_visible_arc_angle_spin = DockDoubleSpinBox(self)
        center_spinbox(self.nucleus_min_visible_arc_angle_spin)
        self.nucleus_min_visible_arc_angle_spin.setRange(30.0, 180.0)
        self.nucleus_min_visible_arc_angle_spin.setDecimals(1)
        self.nucleus_min_visible_arc_angle_spin.setSingleStep(5.0)
        self.nucleus_min_visible_arc_angle_spin.setSuffix(" deg")
        self.nucleus_min_visible_arc_angle_spin.setValue(
            float(min_visible_arc_angle_deg)
        )
        self.nucleus_min_visible_arc_angle_spin.setKeyboardTracking(False)
        self.nucleus_min_visible_arc_angle_spin.setEnabled(
            bool(edge_recovery_available) and bool(recover_edge_truncated)
        )
        self.nucleus_min_visible_arc_angle_spin.setToolTip(
            "How much of a cut nucleus's outline must show for the circle fit."
        )
        self.nucleus_min_visible_arc_angle_spin.valueChanged.connect(
            on_min_visible_arc_angle_changed
        )
        allow_narrow_width(self.nucleus_min_visible_arc_angle_spin)
        self.diameter_form.addRow(
            "min visible arc", self.nucleus_min_visible_arc_angle_spin
        )
        self.nucleus_min_visible_arc_angle_label = self.diameter_form.labelForField(
            self.nucleus_min_visible_arc_angle_spin
        )


class RunCiliumFilterControls(QWidget):
    """Cilium filter option controls for Find objects."""

    def __init__(
        self,
        *,
        on_filter_changed: Callable[[], None],
        on_revert_clicked: Callable[[], None],
        title: str | Callable[[], str] = "Cilium filters",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        allow_narrow_width(self)

        # Open from the start, so the cilium filter values are in view.
        self.cilium_filter_options_group = RunOptionsGroup(
            title, expanded=True, parent=self
        )
        self.filter_form = QFormLayout(self.cilium_filter_options_group.content_widget)
        self.filter_form.setContentsMargins(0, 0, 0, 0)
        self.filter_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.filter_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        # The major-axis and aspect-ratio values are one rule: an object is
        # removed only when it is both shorter and rounder than they say, so
        # a long thin object is kept whatever its major axis. They sit in a
        # box of their own, so the thresholds after it do not read as part of
        # the same both-at-once rule; the two controls' tooltips state it.
        self.cilium_short_and_round_box = set_hint_role(QFrame(self))
        allow_narrow_width(self.cilium_short_and_round_box)
        self.short_and_round_form = QFormLayout(self.cilium_short_and_round_box)
        self.short_and_round_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.short_and_round_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        short_and_round_tooltip = (
            "Removes an object both shorter and rounder than these; long, thin "
            "objects are kept. Either at 0 turns the rule off."
        )
        self.cilium_filter_min_major_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_min_major_spin)
        self.cilium_filter_min_major_spin.setToolTip(short_and_round_tooltip)
        self.cilium_filter_min_major_spin.setRange(*CILIUM_FILTER_MIN_MAJOR_RANGE_UM)
        self.cilium_filter_min_major_spin.setDecimals(2)
        self.cilium_filter_min_major_spin.setSingleStep(0.1)
        self.cilium_filter_min_major_spin.setSuffix(" µm")
        self.cilium_filter_min_major_spin.setSpecialValueText("off")
        self.cilium_filter_min_major_spin.setKeyboardTracking(False)
        self.cilium_filter_min_major_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.cilium_filter_min_major_spin)
        self.short_and_round_form.addRow("major axis under", self.cilium_filter_min_major_spin)

        self.cilium_filter_min_aspect_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_min_aspect_spin)
        self.cilium_filter_min_aspect_spin.setRange(*CILIUM_FILTER_MIN_ASPECT_RANGE)
        self.cilium_filter_min_aspect_spin.setDecimals(2)
        self.cilium_filter_min_aspect_spin.setSingleStep(0.1)
        self.cilium_filter_min_aspect_spin.setSpecialValueText("off")
        self.cilium_filter_min_aspect_spin.setKeyboardTracking(False)
        self.cilium_filter_min_aspect_spin.setToolTip(short_and_round_tooltip)
        self.cilium_filter_min_aspect_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.cilium_filter_min_aspect_spin)
        self.short_and_round_form.addRow(
            "aspect ratio under", self.cilium_filter_min_aspect_spin
        )
        self.filter_form.addRow(self.cilium_short_and_round_box)

        self.cilium_filter_min_area_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_min_area_spin)
        # Generous UI guardrail, not a scientific constant; four decimals
        # keep an area converted from a model's pixel floor legible.
        self.cilium_filter_min_area_spin.setRange(0.0, CILIUM_FILTER_MIN_AREA_RANGE_UM2[1])
        self.cilium_filter_min_area_spin.setDecimals(4)
        self.cilium_filter_min_area_spin.setSingleStep(0.01)
        self.cilium_filter_min_area_spin.setSuffix(" µm²")
        self.cilium_filter_min_area_spin.setKeyboardTracking(False)
        self.cilium_filter_min_area_spin.setToolTip(
            "Found objects smaller than this area are removed."
        )
        self.cilium_filter_min_area_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.cilium_filter_min_area_spin)
        self.filter_form.addRow("min object area", self.cilium_filter_min_area_spin)

        self.cilium_filter_min_mean_intensity_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_min_mean_intensity_spin)
        self.cilium_filter_min_mean_intensity_spin.setRange(
            0.0, CILIUM_FILTER_MAX_MEAN_INTENSITY
        )
        self.cilium_filter_min_mean_intensity_spin.setDecimals(3)
        self.cilium_filter_min_mean_intensity_spin.setSingleStep(0.1)
        self.cilium_filter_min_mean_intensity_spin.setKeyboardTracking(False)
        self.cilium_filter_min_mean_intensity_spin.setToolTip(
            "Found objects dimmer than this in the cilium channel, in the image's "
            "own values, are removed."
        )
        self.cilium_filter_min_mean_intensity_spin.valueChanged.connect(
            lambda _value: on_filter_changed()
        )
        allow_narrow_width(self.cilium_filter_min_mean_intensity_spin)
        self.filter_form.addRow(
            "min mean intensity", self.cilium_filter_min_mean_intensity_spin
        )

        # The length span applies after the filters above, to the traced
        # centerline of each object they kept, and before nuclei are matched
        # to cilia. The ceiling is compared against the traced length divided
        # by the most a pixel-stepped centerline can overstate a length (about
        # 8%), so a cilium is removed only when its true length must be past it.
        # The tooltip says so, or a kept cilium reading just over the ceiling
        # would look like the filter failed.
        self.cilium_min_length_tooltip = (
            "Found cilia shorter than this are removed; zero keeps every one."
        )
        self.cilium_max_length_tooltip = (
            "Found cilia longer than this, beyond the 8% a traced length can overstate, "
            "are removed."
        )
        self.cilium_filter_min_length_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_min_length_spin)
        self.cilium_filter_min_length_spin.setRange(*CILIUM_FILTER_MIN_LENGTH_RANGE_UM)
        self.cilium_filter_min_length_spin.setDecimals(CILIUM_FILTER_LENGTH_DECIMALS)
        self.cilium_filter_min_length_spin.setSingleStep(0.1)
        self.cilium_filter_min_length_spin.setSuffix(" µm")
        self.cilium_filter_min_length_spin.setKeyboardTracking(False)
        self.cilium_filter_min_length_spin.setToolTip(self.cilium_min_length_tooltip)
        allow_narrow_width(self.cilium_filter_min_length_spin)

        self.cilium_filter_max_length_spin = DockDoubleSpinBox(self)
        center_spinbox(self.cilium_filter_max_length_spin)
        self.cilium_filter_max_length_spin.setRange(*CILIUM_FILTER_MAX_LENGTH_RANGE_UM)
        self.cilium_filter_max_length_spin.setDecimals(CILIUM_FILTER_LENGTH_DECIMALS)
        self.cilium_filter_max_length_spin.setSingleStep(0.1)
        self.cilium_filter_max_length_spin.setSuffix(" µm")
        self.cilium_filter_max_length_spin.setKeyboardTracking(False)
        self.cilium_filter_max_length_spin.setToolTip(self.cilium_max_length_tooltip)
        allow_narrow_width(self.cilium_filter_max_length_spin)

        # Each length control's range follows the other's value, so the
        # ceiling can never be set at or under the floor.
        for spin in (self.cilium_filter_min_length_spin, self.cilium_filter_max_length_spin):
            spin.valueChanged.connect(lambda _value: self._keep_length_span_ordered())
            spin.valueChanged.connect(lambda _value: on_filter_changed())
        self.filter_form.addRow("min cilium length", self.cilium_filter_min_length_spin)
        self.filter_form.addRow("max cilium length", self.cilium_filter_max_length_spin)

        self.cilium_filter_revert_button = set_button_role(
            QPushButton("Reset to model defaults", self),
            "secondary",
        )
        self.cilium_filter_revert_button.clicked.connect(on_revert_clicked)
        allow_narrow_width(self.cilium_filter_revert_button)
        self.filter_form.addRow("", self.cilium_filter_revert_button)

    def _keep_length_span_ordered(self) -> None:
        """Hold the floor control under the ceiling and the ceiling over the floor.

        Each bound is limited by the other's value, one control step apart,
        so neither control can be moved past the other. Neither value moves:
        the limit set on each control is one its current value already
        satisfies.
        """

        step = 10 ** -self.cilium_filter_min_length_spin.decimals()
        floor = self.cilium_filter_min_length_spin.value()
        ceiling = self.cilium_filter_max_length_spin.value()
        self.cilium_filter_min_length_spin.setMaximum(
            min(CILIUM_FILTER_MIN_LENGTH_RANGE_UM[1], ceiling - step)
        )
        self.cilium_filter_max_length_spin.setMinimum(
            max(CILIUM_FILTER_MAX_LENGTH_RANGE_UM[0], floor + step)
        )

    def show_length_span(self, floor_um: float, ceiling_um: float) -> None:
        """Show a span in the two length controls without either clamping the other.

        The two ranges are opened first, so a span that lies wholly past the
        one shown before is shown as given; they close around the new values
        once both are set. Showing a span is not an edit, so the controls'
        change signals are held while it is shown.
        """

        spins = (self.cilium_filter_min_length_spin, self.cilium_filter_max_length_spin)
        blocked = [spin.blockSignals(True) for spin in spins]
        try:
            self.cilium_filter_min_length_spin.setRange(*CILIUM_FILTER_MIN_LENGTH_RANGE_UM)
            self.cilium_filter_max_length_spin.setRange(*CILIUM_FILTER_MAX_LENGTH_RANGE_UM)
            self.cilium_filter_min_length_spin.setValue(float(floor_um))
            self.cilium_filter_max_length_spin.setValue(float(ceiling_um))
            self._keep_length_span_ordered()
        finally:
            for spin, was_blocked in zip(spins, blocked):
                spin.blockSignals(was_blocked)
