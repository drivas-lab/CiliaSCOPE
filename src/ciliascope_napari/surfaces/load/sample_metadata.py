"""Sample metadata subsection: YAML picker and coverage.

The ``SAMPLE METADATA YAML`` section carries its own actions and editable
path field. The path field validates on focus-out: a valid path saves
silently with a ``(saved)`` provenance suffix; an invalid path renders
an inline error and a red-orange border without saving.

The subsection wires directly into CiliaSCOPESession so the Train section
picks up the metadata path when it assembles a dataset.
"""

from __future__ import annotations

from dataclasses import replace as dataclass_replace
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.sample_catalog import DatasetManifest
from ciliascope.contracts.training_datasets import SampleMetadataCatalog
from ciliascope.datasets.batch_metadata import coverage_report, generate_metadata_template
from ciliascope.io.package.reader import load_sample_package
from ciliascope.name_lists import some_names
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
    set_input_invalid,
    style_section_group,
)
from ciliascope.state.session import CiliaSCOPESession
from ciliascope_napari.shared.status.empty_state_banner import EmptyStateBanner


class BatchMetadataSection(QWidget):
    """Point at sample metadata YAML, see coverage, and write a template."""

    def __init__(
        self,
        *,
        session: CiliaSCOPESession,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self._build_ui()
        self._sync_path_edit_from_session()
        self.refresh_generate_button_state()
        self.refresh()

    # --- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(14)

        outer.addWidget(self._build_yaml_group())

    def _build_yaml_group(self) -> QGroupBox:
        group = style_section_group(QGroupBox("Sample metadata YAML", self))
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        # Why Generate template is disabled, while it is, is its tooltip.
        self._generate_button = set_button_role(
            QPushButton("Generate template", group), "primary"
        )
        self._generate_button.clicked.connect(self._on_generate_template)
        allow_narrow_width(self._generate_button)
        layout.addWidget(self._generate_button)

        self._browse_button = set_button_role(
            QPushButton("Browse…", group), "secondary"
        )
        self._browse_button.clicked.connect(self._on_browse)
        allow_narrow_width(self._browse_button)
        layout.addWidget(self._browse_button)

        self._path_row_label = QLabel("Path", group)
        allow_narrow_width(self._path_row_label)
        layout.addWidget(self._path_row_label)

        self._path_edit = QLineEdit(group)
        self._path_edit.setPlaceholderText("Path to sample metadata YAML…")
        self._path_edit.editingFinished.connect(self._on_path_edit_finished)
        allow_narrow_width(self._path_edit)
        layout.addWidget(self._path_edit)

        self._path_error_label = QLabel("", group)
        self._path_error_label.setWordWrap(True)
        self._path_error_label.setProperty("ciliascope_status_tier", "warning")
        self._path_error_label.setVisible(False)
        allow_narrow_width(self._path_error_label)
        layout.addWidget(self._path_error_label)

        self._refresh_button = set_button_role(
            QPushButton("Refresh", group), "secondary"
        )
        self._refresh_button.clicked.connect(self.refresh)
        allow_narrow_width(self._refresh_button)
        layout.addWidget(self._refresh_button)

        # The title alone says there is no coverage to show; what fills it
        # is the tooltip of the disabled Generate template.
        self._coverage_empty_state = EmptyStateBanner(
            "No packages registered yet",
            "",
            bordered=False,
            parent=group,
        )
        self._coverage_empty_state.reason_label.setVisible(False)
        layout.addWidget(self._coverage_empty_state)

        self._coverage_view = QTextEdit(group)
        self._coverage_view.setReadOnly(True)
        self._coverage_view.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._coverage_view.setVisible(False)
        allow_narrow_width(self._coverage_view)
        layout.addWidget(self._coverage_view)

        return group

    # --- public API -------------------------------------------------------

    def set_sample_metadata_path(self, path: Path | None) -> None:
        self.session.sample_metadata_path = None if path is None else Path(path)
        self._sync_path_edit_from_session()
        self.refresh()

    def set_sidecar_path(self, path: Path | None) -> None:
        self.set_sample_metadata_path(path)

    def generate_template_to(self, path: Path) -> None:
        sample_ids = [
            self._read_sample_id(directory) for directory in self.session.sample_package_dirs
        ]
        catalog = generate_metadata_template(sample_ids)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(destination, catalog.to_dict())
        self.set_sample_metadata_path(destination)

    def refresh(self) -> None:
        manifest_path = self.session.dataset_manifest_path
        has_manifest = (
            manifest_path is not None and Path(manifest_path).exists()
        )
        if has_manifest:
            self._coverage_view.setPlainText(self._compute_coverage_text())
            self._coverage_view.setVisible(True)
            self._coverage_empty_state.setVisible(False)
        else:
            self._coverage_view.clear()
            self._coverage_view.setVisible(False)
            self._coverage_empty_state.setVisible(True)
        self.refresh_generate_button_state()

    def refresh_generate_button_state(self) -> None:
        has_packages = bool(self.session.sample_package_dirs)
        self._generate_button.setEnabled(has_packages)
        if has_packages:
            self._generate_button.setToolTip(
                "Write a sample metadata YAML template with one entry per "
                "registered finalized package."
            )
        else:
            self._generate_button.setToolTip(
                "Register finalized packages in the Corpus tab to enable Generate template."
            )

    def coverage_text(self) -> str:
        return self._coverage_view.toPlainText()

    # --- slots ------------------------------------------------------------

    def _on_path_edit_finished(self) -> None:
        text = self._path_edit.text().strip()
        if not text:
            self._path_error_label.setVisible(False)
            set_input_invalid(self._path_edit, False)
            self.set_sample_metadata_path(None)
            return
        candidate = Path(text)
        if not candidate.exists():
            self._show_path_error(f"File does not exist: {candidate}")
            return
        if not candidate.is_file():
            self._show_path_error(f"Not a file: {candidate}")
            return
        self._path_error_label.setVisible(False)
        set_input_invalid(self._path_edit, False)
        self.set_sample_metadata_path(candidate)
        self._set_path_row_label(saved=True)

    def _on_browse(self) -> None:
        default_dir = str(self.session.workspace_root)
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Choose sample metadata YAML", default_dir, "YAML (*.yaml *.yml)"
        )
        if chosen:
            self.set_sample_metadata_path(Path(chosen))
            self._set_path_row_label(saved=True)

    def _on_generate_template(self) -> None:
        # The generate button is only enabled when at least one sample package
        # is registered. This guard is a belt for the suspenders in case the
        # button is invoked programmatically despite being disabled.
        if not self.session.sample_package_dirs:
            return
        default_out = str(self.session.workspace_root / "metadata.yaml")
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Save metadata template", default_out, "YAML (*.yaml *.yml)"
        )
        if chosen:
            self.generate_template_to(Path(chosen))
            self._set_path_row_label(saved=True)

    # --- helpers ----------------------------------------------------------

    def _sync_path_edit_from_session(self) -> None:
        current = self.session.sample_metadata_path
        self._path_edit.setText("" if current is None else str(current))
        self._path_error_label.setVisible(False)
        set_input_invalid(self._path_edit, False)
        self._set_path_row_label(saved=current is not None)

    def _set_path_row_label(self, *, saved: bool) -> None:
        self._path_row_label.setText("Path (saved)" if saved else "Path")

    def _show_path_error(self, message: str) -> None:
        self._path_error_label.setText(message)
        self._path_error_label.setVisible(True)
        set_input_invalid(self._path_edit, True)
        self._set_path_row_label(saved=False)

    def _compute_coverage_text(self) -> str:
        manifest_path = self.session.dataset_manifest_path
        manifest = DatasetManifest.read_yaml(manifest_path)
        catalog = None
        metadata_path = self.session.sample_metadata_path
        if metadata_path is not None and Path(metadata_path).exists():
            try:
                catalog = SampleMetadataCatalog.read_yaml(metadata_path)
            except Exception as err:  # widget must not crash on malformed YAML
                return user_facing_failure("Reading the metadata file", err)
            # Merge catalog into manifest entries so coverage reflects the
            # metadata YAML the user is currently editing rather than the stale
            # values baked into the manifest on last assembly.
            manifest = _manifest_with_catalog_overlay(manifest, catalog)
        return coverage_report(catalog=catalog, manifest=manifest).format_text()

    @staticmethod
    def _read_sample_id(package_dir: Path) -> str:
        package = load_sample_package(Path(package_dir) / "sample.yaml")
        return package.sample_id


def _manifest_with_catalog_overlay(
    manifest: DatasetManifest, catalog: SampleMetadataCatalog
) -> DatasetManifest:
    overlay = {entry.sample_id: entry for entry in catalog.entries}
    counts: dict[str, int] = {}
    for entry in manifest.entries:
        counts[entry.sample_id] = counts.get(entry.sample_id, 0) + 1
    shared = sorted(sample_id for sample_id in overlay if counts.get(sample_id, 0) > 1)
    if shared:
        # A catalog row is matched by sample id, and these name more than one image.
        raise ValueError(
            f"the sample metadata catalog names sample id(s) {some_names(shared)}, which "
            "several images in the dataset share; a row cannot say which image it describes"
        )
    updated_entries = []
    for entry in manifest.entries:
        incoming = overlay.get(entry.sample_id)
        if incoming is None:
            updated_entries.append(entry)
            continue
        updated_entries.append(
            _entry_with_metadata(entry, incoming)
        )
    return DatasetManifest(
        dataset_id=manifest.dataset_id,
        entries=updated_entries,
        named_by=manifest.named_by,
        root_dir=manifest.root_dir,
    )


def _entry_with_metadata(entry, incoming):
    # Every other field, the image key and the pixel-size cross-check among
    # them, is the entry's own.
    return dataclass_replace(
        entry,
        microscope=incoming.microscope,
        protocol=incoming.protocol,
        cell_line=incoming.cell_line,
        extra=dict(incoming.extra),
    )
