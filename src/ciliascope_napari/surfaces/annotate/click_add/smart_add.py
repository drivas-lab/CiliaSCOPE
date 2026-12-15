"""Smart-add controls for accepting existing prediction components."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtpy.QtCore import QObject, Signal, Slot
from qtpy.QtWidgets import (
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.contracts.cilium_detection_bounds import (
    CiliumLengthBounds,
    CiliumLengthBoundsReport,
)
from ciliascope.inference.postprocess.local_prompt import LocalPromptCrop
from ciliascope.runtime.runner_contract import InferenceRunnerSpec
from ciliascope.runtime.inference_dispatch import run_supervised_inference_async
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.copy.failure_text import user_facing_failure


@dataclass(frozen=True)
class SmartAddInferenceResult:
    target: str
    crop_labels: np.ndarray
    crop: LocalPromptCrop
    instance_id: int
    source_model_id: str | None
    length_bounds: CiliumLengthBoundsReport | None = None
    """What the cilium length bounds did to the crop's prediction, if they ran."""


class SmartAddInferenceWorker(QObject):
    succeeded = Signal(object)  # SmartAddInferenceResult
    failed = Signal(object, str)
    finished = Signal()

    def __init__(
        self,
        *,
        target: str,
        crop: LocalPromptCrop,
        runner_id: str,
        pixel_size_um: float,
        instance_id: int,
        spec: InferenceRunnerSpec | None = None,
        extra_env: Mapping[str, str] | None = None,
        runner_kwargs: Mapping[str, object] | None = None,
        log_root: str | Path | None = None,
        cilium_length_bounds: CiliumLengthBounds,
    ) -> None:
        super().__init__()
        # The span a cilium found on the crop is held to; the harness applies
        # it only when the runner segments cilia.
        self._cilium_length_bounds = cilium_length_bounds
        self._target = target
        self._crop = crop
        self._runner_id = runner_id
        self._pixel_size_um = float(pixel_size_um)
        self._instance_id = int(instance_id)
        self._spec = spec
        self._extra_env = dict(extra_env or {})
        self._runner_kwargs = None if runner_kwargs is None else dict(runner_kwargs)
        self._log_root = log_root
        self._cancel_event = threading.Event()
        self._handle = None

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._handle is not None:
            self._handle.cancel()

    @Slot()
    def run(self) -> None:
        try:
            images = tuple(
                np.ascontiguousarray(np.asarray(image).copy())
                for image in self._crop.images
            )
            self._handle = run_supervised_inference_async(
                runner_id=self._runner_id,
                images=images,
                pixel_size_um=self._pixel_size_um,
                spec=self._spec,
                extra_env=self._extra_env,
                runner_kwargs=self._runner_kwargs,
                log_root=self._log_root,
                cilium_length_bounds=self._cilium_length_bounds,
            )
            result = self._handle.wait()
            if self._cancel_event.is_set():
                return
            if result.failure_report is not None:
                self.failed.emit(
                    result.failure_report,
                    "" if result.run_dir is None else str(result.run_dir),
                )
                return
            if result.prediction is None:
                self.failed.emit("Click-add failed: the model returned no prediction.", "")
                return
            self.succeeded.emit(
                SmartAddInferenceResult(
                    target=self._target,
                    crop_labels=np.asarray(result.prediction),
                    crop=self._crop,
                    instance_id=self._instance_id,
                    source_model_id=result.source_model_id,
                    length_bounds=result.cilium_length_bounds,
                )
            )
        except Exception as exc:
            if self._cancel_event.is_set():
                return
            self.failed.emit(user_facing_failure("Click-add", exc), "")
        finally:
            self.finished.emit()


class SmartAddSection(QWidget):
    """Status and reject controls for cheap-path prediction import."""

    run_tab_requested = Signal()
    overlap_existing_requested = Signal()
    overlap_prediction_requested = Signal()
    import_filtered_requested = Signal()

    def __init__(self, *, parent=None) -> None:
        super().__init__(parent)
        self._has_rejectable_add = False
        self._mode = "click_add"
        self._show_run_tab_button = False
        self._show_overlap_buttons = False
        self._show_import_filtered_button = False
        self._build_ui()
        self.refresh_controls()

    def _build_ui(self) -> None:
        # No titled frame: the armed Click tile above already names the tool.
        self.group = QWidget(self)
        layout = QVBoxLayout(self.group)
        layout.setContentsMargins(0, 0, 0, 0)

        # Reports what the last click did, or why it could not add an
        # object; empty, and so hidden, until a click has been made. What
        # to click is read on the Click tile's tooltip.
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setVisible(False)

        self.reject_last_add_button = set_button_role(
            QPushButton("Undo last click", self), "destructive"
        )
        self.run_tab_button = set_button_role(QPushButton("Open Find objects", self), "primary")
        self.overlap_existing_button = set_button_role(
            QPushButton("Existing", self), "secondary"
        )
        self.overlap_prediction_button = set_button_role(
            QPushButton("Predicted", self), "secondary"
        )
        self.import_filtered_button = set_button_role(
            QPushButton("Import anyway", self), "primary"
        )
        self.run_tab_button.clicked.connect(self.run_tab_requested.emit)
        self.overlap_existing_button.clicked.connect(
            self.overlap_existing_requested.emit
        )
        self.overlap_prediction_button.clicked.connect(
            self.overlap_prediction_requested.emit
        )
        self.import_filtered_button.clicked.connect(
            self.import_filtered_requested.emit
        )

        layout.addWidget(self.status_label)
        layout.addWidget(self.reject_last_add_button)
        layout.addWidget(self.run_tab_button)
        layout.addWidget(self.import_filtered_button)
        layout.addWidget(self.overlap_existing_button)
        layout.addWidget(self.overlap_prediction_button)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.group)

    def _apply_click_add_state(
        self,
        status: str,
        *,
        show_run_tab: bool = False,
        show_overlap: bool = False,
    ) -> None:
        """Set click-add mode, the run-tab / overlap flags, status, and render.

        The shared body of the click-add status setters. Callers that need
        an extra flag (the filtered-nucleus or rejectable flags) set it
        before calling so ``refresh_controls`` reads the live value.
        """
        self._set_click_add_mode()
        self._show_run_tab_button = show_run_tab
        self._show_overlap_buttons = show_overlap
        self._set_status(status)
        self.refresh_controls()

    def set_ready(self, target: str) -> None:
        del target  # what to click is on the Click tile's tooltip
        self._apply_click_add_state("")

    def set_no_prediction(self, target: str) -> None:
        self._apply_click_add_state(
            f"Click a {self._target_name(target)}; the model will look for one there.",
            show_run_tab=True,
        )

    def set_no_prediction_prompt_disabled(self, target: str) -> None:
        self._apply_click_add_state(
            f"Click a {self._target_name(target)}; the model will look for one there.",
            show_run_tab=True,
        )

    def set_prompt_fallback_disabled(
        self, target: str, *, show_run_tab: bool
    ) -> None:
        self._apply_click_add_state(
            f"Nothing was found here; click again and the model will look for a "
            f"{self._target_name(target)} there.",
            show_run_tab=bool(show_run_tab),
        )

    def set_no_component(self, target: str) -> None:
        self._apply_click_add_state(
            f"No {self._target_name(target)} was predicted here. "
            "Paint one with the brush instead."
        )

    def set_prediction_outside_length_bounds(
        self, target: str, report: CiliumLengthBoundsReport
    ) -> None:
        # The model did predict something; the length bounds removed it. Saying
        # "nothing was predicted" would send the user looking for a model
        # problem that is not there.
        self._apply_click_add_state(
            f"The model predicted a {self._target_name(target)} here, but it was "
            f"outside the {report.minimum_length_um:g}–{report.maximum_length_um:g} µm "
            "length bounds and was not kept. Paint one with the brush if you mean "
            "to keep it."
        )

    def set_filtered_nucleus(self, min_diameter_um: float) -> None:
        # The import-filtered flag must be set after _set_click_add_mode
        # clears it and before refresh_controls reads it, so this setter
        # does not route through _apply_click_add_state.
        self._set_click_add_mode()
        self._show_run_tab_button = False
        self._show_overlap_buttons = False
        self._show_import_filtered_button = True
        self._set_status(
            f"Nucleus here was removed by the size filter "
            f"(min {min_diameter_um:.0f} µm)."
        )
        self.refresh_controls()

    def set_error(self, message: str) -> None:
        self._apply_click_add_state(message)

    def set_prompt_blocked(self, message: str, *, show_run_tab: bool) -> None:
        self._apply_click_add_state(message, show_run_tab=bool(show_run_tab))

    def set_overlap_choice(
        self, *, target: str, existing_id: int, prediction_id: int
    ) -> None:
        # The prediction's own label is not named: it numbers the model's
        # output layer, not an object the person can find on the canvas.
        del prediction_id
        name = self._target_name(target)
        self._apply_click_add_state(
            f"The click falls on {name} {int(existing_id)} and on a predicted {name}.",
            show_overlap=True,
        )

    def record_existing_choice(self, *, target: str, existing_id: int) -> None:
        self._apply_click_add_state(
            f"Selected {self._target_name(target)} {int(existing_id)}, already in the mask."
        )

    def clear_overlap_choice(self) -> None:
        self._show_overlap_buttons = False
        self.refresh_controls()

    def record_success(
        self,
        *,
        target: str,
        instance_id: int,
        pixel_count: int,
    ) -> None:
        self._has_rejectable_add = True
        del pixel_count
        self._apply_click_add_state(f"Added {self._target_name(target)} {instance_id}.")

    def record_candidate(
        self,
        *,
        target: str,
        instance_id: int,
        pixel_count: int,
    ) -> None:
        # The edit panel's header names the new object and says it is not
        # saved, with Save and Discard beside it; the pane says nothing more.
        del target, instance_id, pixel_count
        self._has_rejectable_add = False
        self._apply_click_add_state("")

    def clear_last_add(self) -> None:
        self._set_click_add_mode()
        self._show_run_tab_button = False
        self._show_overlap_buttons = False
        self._has_rejectable_add = False
        self.refresh_controls()

    def set_rejectable(self, enabled: bool) -> None:
        self._set_click_add_mode()
        self._has_rejectable_add = bool(enabled)
        self.refresh_controls()

    def refresh_controls(self) -> None:
        # Shown only while there is a click-add to undo.
        self.reject_last_add_button.setVisible(self._has_rejectable_add)
        self.run_tab_button.setVisible(self._show_run_tab_button)
        self.import_filtered_button.setVisible(
            self._show_import_filtered_button
        )
        self.overlap_existing_button.setVisible(
            self._show_overlap_buttons
        )
        self.overlap_prediction_button.setVisible(
            self._show_overlap_buttons
        )
        self.reject_last_add_button.setEnabled(self._has_rejectable_add)
        self.reject_last_add_button.setToolTip("Remove the object the last click added.")
        self.run_tab_button.setToolTip("Open Find objects to find every object in this image.")
        self.import_filtered_button.setToolTip(
            "Import this nucleus despite the size filter."
        )
        self.overlap_existing_button.setToolTip("Select the object already in the mask.")
        self.overlap_prediction_button.setToolTip(
            "Add the model's object here as a new one."
        )

    def prompt_fallback_enabled(self) -> bool:
        return True

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def _target_name(self, target: str) -> str:
        return "nucleus" if target == "nucleus" else "cilium"

    def _set_click_add_mode(self) -> None:
        self._mode = "click_add"
        self._show_import_filtered_button = False
