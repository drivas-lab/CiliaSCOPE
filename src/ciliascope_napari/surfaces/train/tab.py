"""The Train tab: train or fine-tune a cilium or nucleus model on the Corpus filter's packages.

The tab opens on whether this computer can train (GPU and disk) and the
Start button, because the choices below them start from defaults that
already make a run. It asks a few things (what to train, what to start from,
which stain each channel carries, whether to keep images out for testing, how
long, the model's name) and shows what the core works out from them: each
package's readiness, the counts of ready images, objects and slides, the
held-out split (called test images on screen), and the training time at this
computer's pace. Start runs the job the plan built, exactly as shown. While
it runs the tab shows the stage, the epoch and the overlap with the
annotation on training patches (nnU-Net's pseudo-Dice), with the training
loss on hover, and, once scored, the starting model's result on the held-out
images. When it ends the tab states the held-out comparison and opens it in
its own window; the new model is selected in Find objects only when it is
better than the model it started from.

Every number on the tab comes from ``ciliascope.training`` through
:class:`TrainingCore`; the tab computes nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from qtpy.QtCore import QRegularExpression, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QRegularExpressionValidator
from qtpy.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ciliascope.name_lists import NAMES_SHOWN, TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.state.session import CiliaSCOPESession
from ciliascope_napari.shared.chrome.disclosure_group import DisclosureGroup
from ciliascope_napari.shared.chrome.dock_input_widgets import DockComboBox, DockDoubleSpinBox, DockSpinBox
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role, set_status_tier
from ciliascope_napari.shared.chrome.section_group import SectionGroup
from ciliascope_napari.shared.copy.failure_text import worker_failure_text
from ciliascope_napari.shared.status.inline_banner import InlineBanner
from ciliascope_napari.surfaces.train.core import TrainingCore
from ciliascope_napari.shared.workers import run_in_background
from ciliascope_napari.surfaces.train.worker import TrainingWorker

CILIUM = "cilium-nnunet"
NUCLEUS = "nucleus-cpsam"
KINDS = (("Cilia", CILIUM), ("Nuclei", NUCLEUS))
ROLE_OF_KIND = {CILIUM: "cilium", NUCLEUS: "nucleus"}
NEW_MODEL = "New model"
LENGTHS = ("Quick", "Standard", "Long")
DEFAULT_HELD_OUT_FRACTION = 0.2
PHASES = {
    "export": "Exporting the training images",
    "plan": "Planning the network",
    "preprocess": "Preprocessing the images",
    "baseline": "Scoring the starting model on the test images",
    "train": "Training",
    "pack": "Packing the model",
    "register": "Installing the model",
    "compare": "Scoring the new model on the test images",
}
_PLAN_DELAY_MS = 250
_NO_SAMPLES = "Register at least one sample package to train a model."
# Rows of the not-ready list shown before it scrolls.
_NOT_READY_ROWS_SHOWN = 8
# What each held-out grouping holds out, in the words the split line uses.
_GROUP_WORDS = {"slide_id": "slides", "acquisition_prefix": "acquisitions", "image_key": "images"}
_OBJECT_WORDS = {"cilium": "cilia", "nucleus": "nuclei"}


def _label(text: str, parent: QWidget, *, tier: str | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(True)
    allow_narrow_width(label)
    if tier is not None:
        set_status_tier(label, tier)
    return label


def _minutes(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes < 90:
        return f"about {minutes} min"
    return f"about {minutes / 60:.1f} h"


def _sentence(text: str) -> str:
    """A core message, which reads as a clause, as a sentence."""

    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "?", "!")) else text + "."


# The verdict in words, and the status tier it is shown in. The held-out
# images are called test images on screen.
VERDICT_HEADLINES = {
    "better": ("Better than the starting model on the test images.", "success"),
    "worse": ("Worse than the starting model on the test images.", "warning"),
    "no clear difference": ("No clear difference from the starting model on the test images.", "neutral"),
    "not enough held-out images to tell": ("Too few test images to tell whether it is better.", "neutral"),
    "no starting model": ("Scored on the test images; there was no starting model to compare with.",
                          "neutral"),
}


def _found_line(summary, role: str) -> str:
    """The comparison's counts in one line: found of annotated on the test images, and the starting model's count."""

    objects = _OBJECT_WORDS.get(role, "objects")
    if summary.new_matched is None or summary.annotated is None or summary.images_scored is None:
        return ""
    images = "image" if summary.images_scored == 1 else "images"
    line = (f"Finds {summary.new_matched} of {summary.annotated} {objects} on {summary.images_scored} "
            f"test {images}")
    if summary.base_matched is not None:
        line += f" (was {summary.base_matched})"
    return line + "."


def _first_line(text: str) -> str:
    """The first line of a message that may run to several, as a sentence."""

    return _sentence(text.strip().splitlines()[0]) if text.strip() else ""


def _stain_names() -> dict[str, str]:
    """Each marker ID's display name ("arl13b" is shown as "ARL13B"), the person's own markers included."""

    from ciliascope.knowledge.markers import bundled_marker_library, load_marker_library

    try:
        library = load_marker_library()
    except (OSError, ValueError, RuntimeError):
        # The person's own marker file could not be read; the built-in names still apply.
        library = bundled_marker_library()
    return {entry.marker_id: entry.display_name for entry in library}


def _gb(value: int) -> str:
    if value < 10**9:
        return f"{max(value, 10**6) / 10**6:.0f} MB"
    return f"{value / 10**9:.1f} GB"


class TrainTab(QWidget):
    """Train or fine-tune a model from the Corpus filter's packages; see the module docstring."""

    status_event = Signal(str, str)
    # role, profile id, and whether to select the model in Find objects.
    model_installed = Signal(str, str, bool)
    # A not-ready package to open in Masks › Save for training.
    open_package_requested = Signal(object)

    def __init__(
        self,
        *,
        session: CiliaSCOPESession,
        sample_dirs_provider: Callable[[], Sequence[Path]],
        core: TrainingCore | None = None,
        today: Callable[[], date] = date.today,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.core = core or TrainingCore()
        self._sample_dirs_provider = sample_dirs_provider
        self._today = today
        self.unavailable_reason = self.core.unavailable_reason()
        self.plan = None
        self._channel_choices: tuple = ()
        self._readiness_cache: dict[tuple, tuple] = {}
        self._generation = 0
        self._plans_in_flight = 0
        self._training_thread: QThread | None = None
        self._training_worker: TrainingWorker | None = None
        self._active_job = None
        self._active_sample_ids: tuple[str, ...] = ()
        self._active_run_dir: Path | None = None
        self._result = None
        self._comparison_window = None
        self._name_edited = False
        self._seed = None
        self._build_ui()
        self._plan_timer = QTimer(self)
        self._plan_timer.setSingleShot(True)
        self._plan_timer.timeout.connect(self._start_plan)
        # The plan reads every package, so it is worked out when the tab is
        # shown and again when the packages change while it is on screen.
        self._stale = True
        if self.unavailable_reason is None:
            self._seed = int(self.core.draw_seed())
            self.seed_edit.setText(str(self._seed))

    # ----------------------------------------------------------------- public

    @property
    def runs_root(self) -> Path:
        return Path(self.session.workspace_root) / "training-runs"

    def activation_state(self) -> tuple[bool, str]:
        """Whether the tab can be used, and why not."""

        if self.unavailable_reason is not None:
            return False, self.unavailable_reason
        if not tuple(self._sample_dirs_provider()):
            return False, _NO_SAMPLES
        return True, ""

    def is_running(self) -> bool:
        return self._training_thread is not None

    def active_job_id(self) -> str | None:
        return None if self._active_job is None else self._active_job.model_name

    def active_sample_ids(self) -> tuple[str, ...]:
        return self._active_sample_ids

    def refresh(self) -> None:
        """Re-read the Corpus filter's packages and the unfinished runs, and work out the plan again."""

        if self.unavailable_reason is not None:
            return
        self._stale = False
        self._readiness_cache.clear()
        self._refresh_unfinished_runs()
        self._show_start_role()
        self._schedule_plan()

    def mark_packages_changed(self) -> None:
        """The Corpus filter or a package changed: work the plan out again now if shown, else when next shown."""

        self._stale = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._stale and not self.is_running():
            self.refresh()

    # --------------------------------------------------------------- building

    def _build_ui(self) -> None:
        # When training cannot run here, the dock's locked landing in front of
        # this tab states why (``activation_state``), so the tab repeats nothing.
        layout = QVBoxLayout(self)

        self.resume_banner = InlineBanner("", parent=self, tier="neutral")
        buttons = QHBoxLayout()
        self.resume_button = set_button_role(QPushButton("Resume", self.resume_banner), "primary")
        self.set_aside_button = set_button_role(QPushButton("Dismiss", self.resume_banner), "secondary")
        self.set_aside_button.setToolTip("Stop offering this run; its folder and checkpoints are kept.")
        buttons.addWidget(self.resume_button)
        buttons.addWidget(self.set_aside_button)
        self.resume_banner.add_layout(buttons)
        self.resume_banner.hide()
        self.resume_button.clicked.connect(self._resume)
        self.set_aside_button.clicked.connect(self._set_aside)
        layout.addWidget(self.resume_banner)

        self.setup_panel = QWidget(self)
        setup = QVBoxLayout(self.setup_panel)
        setup.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.setup_panel)

        # Whether this computer can train, and Start, come first: the choices
        # below start from defaults that already make a run, and a computer
        # that cannot train is said before anything is filled in.
        self.checks_group = SectionGroup("This computer", "", self.setup_panel)
        self.gpu_label = _label("", self.checks_group)
        self.disk_label = _label("", self.checks_group)
        for widget in (self.gpu_label, self.disk_label):
            self.checks_group.layout().addWidget(widget)
        self.checks_group.hide()
        setup.addWidget(self.checks_group)

        # A plan that could not be worked out at all; why a worked-out plan
        # cannot start is the Start button's tooltip.
        self.refusal_label = _label("", self.setup_panel, tier="warning")
        self.refusal_label.hide()
        setup.addWidget(self.refusal_label)
        # How the last run ended, when it ended without a model; kept until the next run starts.
        self.outcome_label = _label("", self.setup_panel, tier="warning")
        self.outcome_label.hide()
        setup.addWidget(self.outcome_label)
        self.start_button = set_button_role(QPushButton("Start training", self.setup_panel), "primary")
        self.start_button.setEnabled(False)
        setup.addWidget(self.start_button)

        model = SectionGroup("Model", "", self.setup_panel)
        model.layout().addWidget(_label("What to train", model))
        self.kind_combo = DockComboBox(model)
        for text, kind in KINDS:
            self.kind_combo.addItem(text, kind)
        model.layout().addWidget(self.kind_combo)
        model.layout().addWidget(_label("Start from", model))
        self.base_combo = DockComboBox(model)
        model.layout().addWidget(self.base_combo)
        self.channels_widget = QWidget(model)
        self.channels_layout = QVBoxLayout(self.channels_widget)
        self.channels_layout.setContentsMargins(0, 0, 0, 0)
        self.channel_combos: dict[str, DockComboBox] = {}
        model.layout().addWidget(self.channels_widget)
        model.layout().addWidget(_label("Model name", model))
        self.name_edit = QLineEdit(model)
        allow_narrow_width(self.name_edit)
        model.layout().addWidget(self.name_edit)
        setup.addWidget(model)

        images = SectionGroup("Training images", "The images the Corpus tab's filter shows.", self.setup_panel)
        self.images_label = _label("Checking the images…", images)
        images.layout().addWidget(self.images_label)
        # Reading every image can take minutes on a large folder.
        self.checking_bar = QProgressBar(images)
        self.checking_bar.setRange(0, 0)
        self.checking_bar.setTextVisible(False)
        allow_narrow_width(self.checking_bar)
        images.layout().addWidget(self.checking_bar)
        self.not_ready_reasons_label = _label("", images, tier="warning")
        images.layout().addWidget(self.not_ready_reasons_label)
        self.not_ready_list = QListWidget(images)
        self.not_ready_list.setWordWrap(True)
        allow_narrow_width(self.not_ready_list)
        images.layout().addWidget(self.not_ready_list)
        self.open_package_button = set_button_role(QPushButton("Open image", images), "secondary")
        self.open_package_button.setEnabled(False)
        self.open_package_button.setToolTip("Select an image in the list to open it in Masks › Save for training.")
        images.layout().addWidget(self.open_package_button)
        self.held_out_check = QCheckBox("Test on unseen images", images)
        self.held_out_check.setToolTip(
            "Keep whole slides out of training and score the model on them after training.")
        self.held_out_check.setChecked(True)
        images.layout().addWidget(self.held_out_check)
        self.split_label = _label("", images)
        images.layout().addWidget(self.split_label)
        setup.addWidget(images)

        length = SectionGroup("Length", "", self.setup_panel)
        self.length_combo = DockComboBox(length)
        self.length_combo.addItems(LENGTHS)
        length.layout().addWidget(self.length_combo)
        self.length_label = _label("", length)
        length.layout().addWidget(self.length_label)
        setup.addWidget(length)

        self.advanced_group = DisclosureGroup("Advanced", "", checked=False, parent=self.setup_panel)
        advanced = self.advanced_group.content_layout
        advanced.addWidget(_label("Seed", self.advanced_group))
        self.seed_edit = QLineEdit(self.advanced_group)
        self.seed_edit.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{1,10}"), self.seed_edit))
        advanced.addWidget(self.seed_edit)
        advanced.addWidget(_label("Share of slides kept for testing", self.advanced_group))
        self.fraction_spin = DockDoubleSpinBox(self.advanced_group)
        self.fraction_spin.setRange(0.05, 0.95)
        self.fraction_spin.setSingleStep(0.05)
        self.fraction_spin.setValue(DEFAULT_HELD_OUT_FRACTION)
        advanced.addWidget(self.fraction_spin)
        self.raw_epochs_check = QCheckBox("Set the number of epochs", self.advanced_group)
        advanced.addWidget(self.raw_epochs_check)
        self.epochs_spin = DockSpinBox(self.advanced_group)
        self.epochs_spin.setRange(1, 5000)
        self.epochs_spin.setValue(25)
        self.epochs_spin.setEnabled(False)
        advanced.addWidget(self.epochs_spin)
        self.reinitialize_check = QCheckBox("Start the output layer afresh", self.advanced_group)
        self.reinitialize_check.setToolTip(
            "By default a cilium fine-tune keeps the starting model's output layer, which predicts the same "
            "background and cilium labels.")
        advanced.addWidget(self.reinitialize_check)
        setup.addWidget(self.advanced_group)

        self.running_panel = SectionGroup("Training", "", self)
        self.running_name_label = _label("", self.running_panel)
        self.running_panel.layout().addWidget(self.running_name_label)
        self.phase_label = _label("", self.running_panel)
        self.progress_bar = QProgressBar(self.running_panel)
        self.numbers_label = _label("", self.running_panel)
        self.remaining_label = _label("", self.running_panel)
        self.baseline_label = _label("", self.running_panel)
        self.stop_button = set_button_role(QPushButton("Stop", self.running_panel), "destructive")
        for widget in (self.phase_label, self.progress_bar, self.numbers_label, self.remaining_label,
                       self.baseline_label, self.stop_button):
            self.running_panel.layout().addWidget(widget)
        self.running_panel.hide()
        layout.addWidget(self.running_panel)

        self.done_panel = SectionGroup("Finished", "", self)
        self.done_name_label = _label("", self.done_panel)
        self.done_panel.layout().addWidget(self.done_name_label)
        self.verdict_label = _label("", self.done_panel)
        self.done_panel.layout().addWidget(self.verdict_label)
        self.done_label = _label("", self.done_panel)
        self.show_comparison_button = set_button_role(QPushButton("Show the comparison", self.done_panel),
                                                      "secondary")
        self.use_model_button = set_button_role(QPushButton("Use in Find objects", self.done_panel),
                                                "primary")
        self.train_another_button = set_button_role(QPushButton("Train another model", self.done_panel),
                                                    "secondary")
        for widget in (self.done_label, self.show_comparison_button, self.use_model_button,
                       self.train_another_button):
            self.done_panel.layout().addWidget(widget)
        self.done_panel.hide()
        layout.addWidget(self.done_panel)
        layout.addStretch(1)

        self.setup_panel.setVisible(self.unavailable_reason is None)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.base_combo.currentIndexChanged.connect(self._on_base_changed)
        self.name_edit.textEdited.connect(self._on_name_edited)
        self.held_out_check.toggled.connect(self._schedule_plan)
        self.length_combo.currentIndexChanged.connect(self._schedule_plan)
        self.seed_edit.editingFinished.connect(self._on_seed_edited)
        self.fraction_spin.valueChanged.connect(self._schedule_plan)
        self.raw_epochs_check.toggled.connect(self._on_raw_epochs_toggled)
        self.epochs_spin.valueChanged.connect(self._schedule_plan)
        self.reinitialize_check.toggled.connect(self._schedule_plan)
        self.not_ready_list.currentItemChanged.connect(
            lambda item, _old: self.open_package_button.setEnabled(item is not None))
        self.open_package_button.clicked.connect(self._open_selected_package)
        self.not_ready_list.itemDoubleClicked.connect(self._open_package)
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        self.show_comparison_button.clicked.connect(self._show_comparison)
        self.use_model_button.clicked.connect(self._use_model)
        self.train_another_button.clicked.connect(self._train_another)

    # ------------------------------------------------------------- the choices

    def _kind(self) -> str:
        return self.kind_combo.currentData()

    def _base_id(self) -> str | None:
        data = self.base_combo.currentData()
        return None if data in (None, NEW_MODEL) else str(data)

    def _length(self):
        return self.epochs_spin.value() if self.raw_epochs_check.isChecked() else self.length_combo.currentText()

    def _markers(self) -> dict[str, str]:
        markers = {}
        for choice in self._channel_choices:
            combo = self.channel_combos.get(choice.role)
            marker = combo.currentData() if combo is not None else None
            markers[choice.role] = marker or choice.default
        return markers

    def _on_kind_changed(self) -> None:
        self.base_combo.blockSignals(True)
        self.base_combo.clear()
        self.base_combo.blockSignals(False)
        self._channel_choices = ()
        self._name_edited = False
        self.raw_epochs_check.setVisible(True)
        self.reinitialize_check.setVisible(self._kind() == CILIUM)
        self._schedule_plan()

    def _on_base_changed(self) -> None:
        self._channel_choices = ()
        self._schedule_plan()

    def _on_name_edited(self) -> None:
        self._name_edited = True
        self._schedule_plan()

    def _on_seed_edited(self) -> None:
        text = self.seed_edit.text().strip()
        if text:
            self._seed = int(text)
        self._schedule_plan()

    def _on_raw_epochs_toggled(self, checked: bool) -> None:
        self.epochs_spin.setEnabled(checked)
        self.length_combo.setEnabled(not checked)
        self._schedule_plan()

    # ------------------------------------------------------------ the planning

    def _schedule_plan(self, *_args) -> None:
        if self.unavailable_reason is None and not self.is_running():
            self._plan_timer.start(_PLAN_DELAY_MS)

    def _start_plan(self) -> None:
        self._generation += 1
        generation = self._generation
        kind = self._kind()
        base_id = self._base_id() if self.base_combo.count() else _FIRST_ELIGIBLE
        markers = self._markers() if self._channel_choices else None
        dirs = tuple(Path(d) for d in self._sample_dirs_provider())
        held_out = self.held_out_check.isChecked()
        fraction = self.fraction_spin.value()
        length = self._length()
        seed = self._seed
        heads = "reinitialize" if self.reinitialize_check.isChecked() and kind == CILIUM else "transfer"
        name = self.name_edit.text().strip() if self._name_edited else None
        core = self.core
        cache = self._readiness_cache
        runs_root = self.runs_root
        today = self._today()
        # Reading every image is the slow part, and it is done again only
        # when the images or their stains change; say so while it runs.
        if not cache:
            self.images_label.setText(f"Checking {len(dirs)} {'image' if len(dirs) == 1 else 'images'}…")
            set_status_tier(self.images_label, "neutral")
            self.checking_bar.show()

        def compute():
            from ciliascope.training.jobs.job_builder import default_model_name
            from ciliascope.training.jobs.plan import TrainingChoices

            bases = tuple(core.installed_bases(kind))
            chosen = base_id
            if chosen is _FIRST_ELIGIBLE:
                eligible = [b for b in bases if b.eligible]
                chosen = eligible[0].profile_id if eligible else None
            base = next((b for b in bases if b.profile_id == chosen), None)
            channels = tuple(core.channel_choices(kind, dirs, base))
            used = {c.role: (markers or {}).get(c.role) or c.default for c in channels}
            model_name = name or default_model_name(kind, None if base is None else base.display_name, today)
            key = (kind, tuple(sorted(used.items())), dirs)
            choices = TrainingChoices(kind=kind, base_profile_id=chosen, channel_markers=used, held_out=held_out,
                                      held_out_fraction=fraction, seed=seed, length=length,
                                      model_name=model_name, heads=heads)
            plan = core.plan_training(choices, dirs, runs_root=runs_root, bases=bases,
                                         readiness=cache.get(key))
            return key, channels, plan, _stain_names()

        def tagged():
            try:
                return generation, True, compute()
            except Exception as error:  # shown in the tab; a plan that cannot be computed must not crash napari
                return generation, False, worker_failure_text(error)

        # Working out a plan reads every package and can take minutes. The shared
        # runner keeps its thread alive past the dock and registers it, so closing
        # napari mid-plan waits for it instead of destroying a running thread.
        self._plans_in_flight += 1
        run_in_background(tagged, self._on_plan_result, self._on_plan_runner_failed)

    def _on_plan_result(self, result) -> None:
        self._plans_in_flight -= 1
        generation, succeeded, value = result
        if succeeded:
            self._on_plan(generation, value)
        else:
            self._on_plan_failed(generation, value)

    def _on_plan_runner_failed(self, message: str) -> None:
        self._plans_in_flight -= 1
        self._on_plan_failed(self._generation, message)

    def _on_plan_failed(self, generation: int, message: str) -> None:
        if generation != self._generation:
            return
        self.plan = None
        self.checking_bar.hide()
        self.refusal_label.setText(f"Couldn't check the images for training: {message}")
        self.refusal_label.show()
        self.start_button.setEnabled(False)
        self.start_button.setToolTip(self.refusal_label.text())

    def _on_plan(self, generation: int, outcome) -> None:
        if generation != self._generation:
            return
        key, channels, plan, stain_names = outcome
        self._readiness_cache[key] = plan.training_set.readiness
        self.plan = plan
        self.checking_bar.hide()
        self._show_bases(plan)
        self._show_channels(channels, plan, stain_names)
        if not self._name_edited:
            self.name_edit.setText(plan.choices.model_name)
            self.name_edit.setCursorPosition(0)
        self._show_training_set(plan)
        self._show_length(plan)
        self._show_checks(plan)
        self.refusal_label.setText("")
        self.refusal_label.hide()
        self.start_button.setEnabled(plan.can_start)
        self.start_button.setToolTip(self._start_tooltip(plan))
        self._show_start_role()

    def _start_tooltip(self, plan) -> str:
        """Why Start cannot run this plan; when it can, what the GPU and Stop mean for the run."""

        checked = plan.preflight
        if not plan.can_start:
            refusal = _sentence(plan.refusal or "")
            if refusal:
                return refusal
            return "\n".join(_sentence(b) for b in (checked.blockers if checked is not None else ()))
        lines = [_sentence(note) for note in (checked.gpu_notes if checked is not None else ())]
        # A cilium run checkpoints every epoch and can be resumed; Cellpose
        # keeps no resumable state, so a stopped nucleus run starts over.
        lines.append("A stopped run can be resumed from its last epoch." if plan.choices.kind == CILIUM else
                     "A stopped nucleus run cannot be resumed; it is started again.")
        return "\n".join(lines)

    def _show_bases(self, plan) -> None:
        combo = self.base_combo
        combo.blockSignals(True)
        combo.clear()
        if plan.choices.kind == CILIUM:
            combo.addItem(NEW_MODEL, NEW_MODEL)
        for base in plan.bases:
            combo.addItem(base.display_name, base.profile_id)
            if not base.eligible:
                # A model that cannot be fine-tuned is listed greyed out, with why in its tooltip.
                index = combo.count() - 1
                combo.model().item(index).setEnabled(False)
                combo.setItemData(index, base.reason_ineligible, Qt.ToolTipRole)
        current = plan.choices.base_profile_id or NEW_MODEL
        combo.setCurrentIndex(max(0, combo.findData(current)))
        combo.blockSignals(False)

    def _show_channels(self, channels, plan, stain_names: dict[str, str]) -> None:
        self._channel_choices = channels
        used = dict(plan.choices.channel_markers)
        roles = [c.role for c in channels]
        if roles != list(self.channel_combos):
            while self.channels_layout.count():
                item = self.channels_layout.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
            self.channel_combos.clear()
            for role in roles:
                words = role.replace("_", " ").replace("-", " ").capitalize()
                self.channels_layout.addWidget(_label(f"{words} stain", self.channels_widget))
                combo = DockComboBox(self.channels_widget)
                combo.currentIndexChanged.connect(self._schedule_plan)
                self.channels_layout.addWidget(combo)
                self.channel_combos[role] = combo
        for choice in channels:
            combo = self.channel_combos[choice.role]
            combo.blockSignals(True)
            combo.clear()
            markers = list(choice.available)
            if choice.default and choice.default not in markers:
                markers.insert(0, choice.default)
            # The stain's name as the marker library gives it; the item's data is its ID.
            for marker in markers:
                combo.addItem(stain_names.get(marker, marker), marker)
            combo.setCurrentIndex(max(0, combo.findData(used.get(choice.role))))
            combo.blockSignals(False)
            default = stain_names.get(choice.default, choice.default)
            combo.setToolTip(f"Default: {default}, {choice.source}." if choice.default else
                             "None of the images has a stain for this channel.")

    def _show_training_set(self, plan) -> None:
        training = plan.training_set
        total = len(training.readiness)
        ready = len(training.ready)
        noun = "cilia" if plan.choices.kind == CILIUM else "nuclei"
        if training.slides == 0:
            slides = "no slides recorded"
        else:
            slides = f"{training.slides} slides"
            if training.images_without_slide:
                slides += f" ({training.images_without_slide} images record no slide)"
        self.images_label.setText(
            f"{ready} of {total} images ready: {training.objects} annotated {noun}, {slides}." if ready else
            f"None of the {total} images is ready to train a {noun} model.")
        set_status_tier(self.images_label, "success" if ready else "warning")
        self.not_ready_list.clear()
        lines = []
        for reason, names in training.not_ready_by_reason():
            one = len(names) == 1
            images = f"{len(names)} {'image' if one else 'images'}"
            if reason.startswith("has no "):
                lines.append(_sentence(f"{images} {'has' if one else 'have'}{reason[3:]}"))
            else:
                lines.append(f"{images}: {_sentence(reason)}")
        # Reasons that name an image differ for every image, so a large folder
        # can give a reason per image: three are shown, the rest on hover.
        self.not_ready_reasons_label.setText(some_names(lines, separator="\n", rest="reasons"))
        self.not_ready_reasons_label.setToolTip(
            some_names(lines, separator="\n", rest="reasons", shown=TOOLTIP_NAMES_SHOWN)
            if len(lines) > NAMES_SHOWN else "")
        self.not_ready_reasons_label.setVisible(bool(training.not_ready))
        for readiness in training.not_ready:
            name = readiness.sample_id or readiness.package_dir.name
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, str(readiness.package_dir))
            item.setToolTip("\n".join(_sentence(reason) for reason in readiness.refusals))
            self.not_ready_list.addItem(item)
        self.not_ready_list.setVisible(bool(training.not_ready))
        self.open_package_button.setVisible(bool(training.not_ready))
        self.open_package_button.setEnabled(False)
        self._fit_not_ready_list()
        # The held-out split as counts. With the check off there is nothing to
        # show; a split that cannot be made fairly disables Start, whose
        # tooltip carries the reason.
        split = plan.split
        self.split_label.setText("")
        self.split_label.setToolTip("")
        if plan.choices.held_out and split is not None and split.usable:
            by = _GROUP_WORDS[split.grouping_key]
            self.split_label.setText(f"Tests on {len(split.held_out_groups)} of {split.group_count} {by} "
                                     f"({len(split.held_out_image_keys)} images) left out of training.")
            if split.seen_by_base:
                self.split_label.setToolTip(
                    f"{len(split.seen_by_base)} of them are not scored: the starting model trained on them.")
            set_status_tier(self.split_label, "neutral")
        self.split_label.setVisible(bool(self.split_label.text()))

    def _show_length(self, plan) -> None:
        text = f"{plan.epochs} epochs"
        if plan.estimated_training_seconds is not None:
            text += f", {_minutes(plan.estimated_training_seconds)}."
            self.length_label.setToolTip("At the pace of this computer's last training run.")
        else:
            text += "."
            self.length_label.setToolTip("")
        self.length_label.setText(text)
        # nnU-Net counts a fixed 250 steps per epoch, each on a batch of crops
        # cut from the training images; Cellpose's epoch passes over every
        # training image once.
        self.length_combo.setToolTip(
            "An epoch is 250 training steps; in each step the model looks at a few crops cut from the training "
            "images and adjusts itself." if plan.choices.kind == CILIUM else
            "An epoch is one pass over every training image.")

    def _show_checks(self, plan) -> None:
        # The computer is checked once a job can be built; until then there is
        # nothing to say about it, and the group is not shown empty.
        checked = plan.preflight
        self.checks_group.setVisible(checked is not None)
        self.gpu_label.setToolTip("")
        if checked is None:
            self.disk_label.setText("")
            self.gpu_label.setText("")
        else:
            # Free space that could not be read is left unsaid.
            free = (
                ""
                if checked.disk_free_bytes is None
                else f"; {_gb(checked.disk_free_bytes)} free"
            )
            self.disk_label.setText(
                f"Disk: up to {_gb(checked.disk_needed_bytes)} for the run and "
                f"{_gb(checked.model_root_needed_bytes)} for the model{free}.")
            if checked.gpu_name is None:
                # No GPU training can use: the line says so above the greyed
                # Start, and why (no GPU, or PyTorch built without GPU
                # support) is its tooltip and Start's.
                self.gpu_label.setText("GPU: none usable, so this computer can't train.")
                set_status_tier(self.gpu_label, "warning")
                self.gpu_label.setToolTip("\n".join(_sentence(blocker) for blocker in checked.blockers))
                return
            set_status_tier(self.gpu_label, "neutral")
            gpu = checked.gpu_name
            if checked.gpu_memory_bytes is not None:
                gpu += f", {_gb(checked.gpu_memory_bytes)}"
            # A device no run has been proven on (an Apple GPU) carries a note:
            # the GPU line says "untested" before Start is pressed, and the
            # note in full is its tooltip and Start's.
            if checked.gpu_notes:
                gpu += ", untested"
                self.gpu_label.setToolTip("\n".join(_sentence(note) for note in checked.gpu_notes))
            self.gpu_label.setText(f"GPU: {gpu}")

    def _fit_not_ready_list(self) -> None:
        """Size the not-ready list to its rows, up to the number shown before it scrolls."""

        rows = min(self.not_ready_list.count(), _NOT_READY_ROWS_SHOWN)
        height = sum(self.not_ready_list.sizeHintForRow(row) for row in range(rows))
        self.not_ready_list.setFixedHeight(height + 2 * self.not_ready_list.frameWidth() + 2)

    def _show_start_role(self) -> None:
        """Start is the accent action unless a stopped run is offered for resume, whose Resume is."""

        offered = not self.resume_banner.isHidden() and not self.resume_button.isHidden()
        set_button_role(self.start_button, "secondary" if offered else "primary")

    # -------------------------------------------------------------- the runs

    def _refresh_unfinished_runs(self) -> None:
        if self.is_running():
            return
        runs = self.core.unfinished_runs(self.runs_root)
        self._unfinished = runs[0] if runs else None
        if self._unfinished is None:
            self.resume_banner.hide()
            return
        run = self._unfinished
        # A run whose job cannot be read can only be dismissed. The banner
        # names the run in one line; why it stopped, or why it cannot be
        # resumed, is on hover.
        self.resume_button.setVisible(run.unreadable is None)
        if run.unreadable is not None:
            self.resume_banner.setText(f"The {run.status} run in {run.run_dir.name} can't be resumed.")
            cause = _first_line(str(run.unreadable))
        else:
            self.resume_banner.setText(
                f"{run.model_name} {run.status} at epoch {run.resumable_from_epoch} of {run.epochs}.")
            cause = _first_line(run.detail or "")
        self.resume_banner.message_label.setToolTip(cause)
        self.resume_banner.show()

    def _resume(self) -> None:
        run = getattr(self, "_unfinished", None)
        if run is None or run.unreadable is not None:
            return
        core = self.core
        self._begin(lambda progress, cancel: core.resume_training_job(run.run_dir, progress=progress,
                                                                          cancel=cancel),
                    job=None, run_dir=run.run_dir, model_name=run.model_name, sample_ids=())

    def _set_aside(self) -> None:
        run = getattr(self, "_unfinished", None)
        if run is None:
            return
        self.core.set_aside(run.run_dir)
        named = f"of {run.model_name}" if run.model_name is not None else f"in {run.run_dir.name}"
        self.status_event.emit("training_event", f"Dismissed the unfinished run {named}; its folder is kept.")
        self._refresh_unfinished_runs()
        self._show_start_role()

    def _start(self) -> None:
        plan = self.plan
        if plan is None or not plan.can_start:
            return
        job = plan.job
        core = self.core
        self._begin(lambda progress, cancel: core.run_training_job(job, progress=progress, cancel=cancel),
                    job=job, run_dir=job.output_dir, model_name=job.model_name,
                    sample_ids=tuple(r.sample_id for r in plan.training_set.ready))

    def _begin(self, call, *, job, run_dir: Path, model_name: str, sample_ids: tuple[str, ...]) -> None:
        self._active_job = job if job is not None else _NamedRun(model_name)
        self._active_run_dir = Path(run_dir)
        self._active_sample_ids = sample_ids
        self._result = None
        self.outcome_label.hide()
        worker = TrainingWorker(call)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_succeeded)
        worker.ended.connect(self._on_ended)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._training_thread = thread
        self._training_worker = worker
        self.resume_banner.hide()
        self.setup_panel.hide()
        self.done_panel.hide()
        self.running_panel.show()
        self.stop_button.setEnabled(True)
        self.running_name_label.setText(model_name)
        self.phase_label.setText("Starting…")
        self.progress_bar.setRange(0, 0)
        self.numbers_label.setText("")
        self.remaining_label.setText("")
        self.baseline_label.setText("")
        self.status_event.emit("inference_progress", f"Training {model_name} started.")
        thread.start()

    def _stop(self) -> None:
        if self._training_worker is not None:
            self._training_worker.stop()
            self.stop_button.setEnabled(False)
            self.phase_label.setText("Stopping…")

    def _on_progress(self, progress) -> None:
        phase = PHASES.get(progress.phase, progress.phase)
        if progress.epoch is not None:
            # The panel is titled Training, so the training phase reads as its epoch alone.
            epoch = f"epoch {progress.epoch + 1} of {progress.total_epochs}"
            self.phase_label.setText(epoch.capitalize() if progress.phase == "train" else f"{phase}: {epoch}")
            self.progress_bar.setRange(0, progress.total_epochs)
            self.progress_bar.setValue(progress.epoch + 1)
        else:
            self.phase_label.setText(phase)
            self.progress_bar.setRange(0, 0)
        # nnU-Net scores crops of the images it trains on; the test images are
        # scored only once training ends. Its loss adds a negative Dice term,
        # so its value falls below zero as the model learns and only its fall
        # from epoch to epoch says anything: it is on hover, not on the panel.
        overlap = ""
        if progress.pseudo_dice_on_training_patches:
            dice = ", ".join(f"{value:.3f}" for value in progress.pseudo_dice_on_training_patches)
            overlap = f"Overlap with your masks: {dice} (1 is perfect)"
        error = ("" if progress.train_loss is None else
                 f"Error on the training images: {progress.train_loss:.3f}; it falls as the model learns.")
        self.numbers_label.setText(overlap or error)
        self.numbers_label.setToolTip(error if overlap else "")
        self.remaining_label.setText(
            "" if progress.seconds_remaining is None else f"{_minutes(progress.seconds_remaining)} left")
        if progress.phase not in ("export", "plan", "preprocess", "baseline") and not self.baseline_label.text():
            line = self.core.baseline_line(self._active_run_dir)
            self.baseline_label.setText(_sentence(line or ""))
        # The footer names the model once: "Training <model>: epoch 3 of 25", not "...: Training: epoch...".
        step = (f"epoch {progress.epoch + 1} of {progress.total_epochs}"
                if progress.epoch is not None and progress.phase == "train" else self.phase_label.text())
        self.status_event.emit("inference_progress", f"Training {self.active_job_id()}: {step}")

    def _on_succeeded(self, result) -> None:
        self._result = result
        summary = result.held_out_comparison
        name = self.active_job_id() or result.profile_id
        # Training on every image is the person's choice, not a failure.
        full = ""
        if summary is None:
            headline, tier = "Not tested: it trained on every image.", "neutral"
            detail = ""
        elif summary.status == "incomplete":
            headline, tier = "The comparison on the test images is incomplete.", "warning"
            detail = _sentence(summary.detail or "")
        else:
            headline, tier = VERDICT_HEADLINES[summary.verdict]
            # The counts in one line; the core's sentence, with the per-image
            # F1 change and its interval, on hover and in the comparison window.
            full = _sentence(result.comparison_line() or "")
            detail = _found_line(summary, result.target_role) or full
        select = summary is not None and summary.status == "compared" and summary.verdict == "better"
        self.done_name_label.setText(f"{name} is installed.")
        self.verdict_label.setText(headline)
        set_status_tier(self.verdict_label, tier)
        self.done_label.setText(detail)
        self.done_label.setToolTip(full if full != detail else "")
        self.done_label.setVisible(bool(detail))
        self.show_comparison_button.setVisible(summary is not None and summary.status == "compared")
        # Adopting the new model is the accent action only when it cannot give
        # up a better one: it scored better than its starting model, or it had
        # none. Otherwise the button stays usable but carries no emphasis.
        verdict = summary.verdict if summary is not None and summary.status == "compared" else None
        set_button_role(self.use_model_button,
                        "primary" if verdict in ("better", "no starting model") else "secondary")
        self.use_model_button.setToolTip(
            "On the test images it scored below the model it started from." if verdict == "worse" else "")
        self.use_model_button.setText("Use in Find objects")
        self.use_model_button.setEnabled(True)
        self.model_installed.emit(result.target_role, result.profile_id, select)
        self.status_event.emit("training_event", f"Trained model {name} is installed.")

    def _on_ended(self, outcome: str, message: str) -> None:
        tier = {"refused": "precondition_blocker", "stopped": "training_event"}.get(outcome, "runtime_error")
        text = {"refused": "Training was refused: ", "stopped": "Training stopped: ",
                "failed": "Training failed: "}[outcome] + message
        self.outcome_label.setText(text)
        self.outcome_label.setVisible(True)
        self.status_event.emit(tier, text)

    def _on_thread_finished(self) -> None:
        thread = self._training_thread
        self._training_thread = None
        self._training_worker = None
        if thread is not None:
            thread.deleteLater()
        self.running_panel.hide()
        self.status_event.emit("inference_progress", "")
        if self._result is not None:
            self.done_panel.show()
        else:
            self._active_job = None
            self._active_sample_ids = ()
            self.setup_panel.show()
            self.refresh()

    # -------------------------------------------------------------- finished

    def _show_comparison(self) -> None:
        from ciliascope_napari.surfaces.train.comparison_window import ComparisonWindow

        record = self.core.read_comparison(self._result.run_dir)
        if record is None or record.get("status") != "compared":
            return
        self._comparison_window = ComparisonWindow(self.active_job_id() or self._result.profile_id, record,
                                                   VERDICT_HEADLINES[record["verdict"]][0], parent=self)
        self._comparison_window.show()

    def _use_model(self) -> None:
        if self._result is not None:
            self.model_installed.emit(self._result.target_role, self._result.profile_id, True)

    def show_selected_in_find_objects(self) -> None:
        """Find objects has selected the new model; say so where the button to select it was."""

        self.use_model_button.setText("Selected in Find objects")
        self.use_model_button.setEnabled(False)

    def _train_another(self) -> None:
        self._result = None
        self._active_job = None
        self._active_sample_ids = ()
        self._name_edited = False
        self.done_panel.hide()
        self.setup_panel.show()
        self.refresh()

    def _open_selected_package(self) -> None:
        self._open_package(self.not_ready_list.currentItem())

    def _open_package(self, item: QListWidgetItem | None) -> None:
        if item is not None:
            self.open_package_requested.emit(Path(item.data(Qt.UserRole)))


class _FirstEligible:
    """Stands for "the first model that can be fine-tuned" before the picker is filled."""


_FIRST_ELIGIBLE = _FirstEligible()


class _NamedRun:
    """The name of a resumed run, whose job the tab did not build."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


__all__ = ["TrainTab"]
