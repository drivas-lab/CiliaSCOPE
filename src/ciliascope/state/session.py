"""Package registration, dataset manifests and training paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ciliascope.contracts.sample_catalog import DatasetManifest
from ciliascope.contracts.training_datasets import SplitManifest
from ciliascope.datasets.dataset_manifest import assemble_dataset_manifest
from ciliascope.finalization.annotator_export_intake import (
    AnnotatorExportIntakeResult,
    archives_needing_a_lab_named,
    intake_annotator_export_zips,
)
from ciliascope.finalization.package_folder_registration import (
    DatasetManifestAssemblyError,
    PackageFolderRegistration,
    register_package_folder,
)
from ciliascope.errors import InputRefusal, os_error_in_words
from ciliascope.io.package.image_key import package_image_key
from ciliascope.state.session_signals import SessionSignals

# The dataset each kind of folder registration writes its manifest under,
# in ``<workspace>/datasets/<id>``.
SAMPLE_PACKAGE_DATASET_ID = "annotator-dataset"
ANNOTATED_DATA_DATASET_ID = "annotated-data"


@dataclass
class CiliaSCOPESession:
    """Workspace state holding ``workspace_root``, registered ``sample_package_dirs``,
    optional metadata/dataset/split/annotated-data paths, optional
    ``package_export_root_override``, and ``SessionSignals``.
    """

    workspace_root: Path
    sample_package_dirs: list[Path] = field(default_factory=list)
    sample_metadata_path: Path | None = None
    dataset_manifest_path: Path | None = None
    split_manifest_path: Path | None = None
    annotated_data_root: Path | None = None
    package_export_root_override: Path | None = None
    signals: SessionSignals = field(default_factory=SessionSignals)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root)
        if self.sample_metadata_path is not None:
            self.sample_metadata_path = Path(self.sample_metadata_path)
        if self.package_export_root_override is not None:
            self.package_export_root_override = Path(self.package_export_root_override)

    @property
    def package_export_root(self) -> Path:
        """Explicit export directory or ``packages/`` under the workspace."""
        if self.package_export_root_override is not None:
            return self.package_export_root_override
        return self.workspace_root / "packages"

    def run_output_dir(self, job_id: str) -> Path:
        """Return ``<workspace_root>/runs/<job_id>``."""
        return self.workspace_root / "runs" / job_id

    def bundle_output_dir(self, job_id: str) -> Path:
        """Return ``<workspace_root>/bundles/<job_id>``."""
        return self.workspace_root / "bundles" / job_id

    def register_sample_package(self, package_dir: str | Path) -> None:
        """Register ``package_dir`` once per unique source image key
        (:func:`~ciliascope.io.package.image_key.package_image_key`), skipping
        already-registered resolved paths without reading them.

        Raises ``InputRefusal`` without changing registration if a different package
        holds the same image or any required package cannot be read.
        """

        path = Path(package_dir).expanduser().resolve()
        registered_paths = [Path(value).expanduser().resolve() for value in self.sample_package_dirs]
        if path in registered_paths:
            return
        image_key = _image_key_for_registration(
            path, unreadable=f"the sample package {path} could not be read"
        )
        for existing in registered_paths:
            existing_key = _image_key_for_registration(
                existing,
                unreadable=f"the sample package {existing}, registered earlier, could not be read",
                then=(
                    f", so whether {path} holds the same image cannot be told; register the "
                    "corpus folder again"
                ),
            )
            if existing_key == image_key:
                raise InputRefusal(
                    f"sample packages {existing} and {path} hold the same image; "
                    "the corpus holds each image once"
                )
        self.sample_package_dirs.append(path)
        self.signals.sample_package_dirs_changed.emit()

    def register_sample_package_folder(
        self,
        folder: str | Path,
        *,
        dataset_id: str = SAMPLE_PACKAGE_DATASET_ID,
    ) -> PackageFolderRegistration:
        """Scan ``folder``, write its manifest under
        ``<workspace_root>/datasets/<dataset_id>`` without requiring finalization,
        and replace the registered corpus. Clears registration if
        ``DatasetManifestAssemblyError`` is raised.
        """
        return self._register_folder(
            folder,
            dataset_id=dataset_id,
            require_finalized=False,
        )

    def register_annotated_data_folder(
        self,
        folder: str | Path,
        *,
        dataset_id: str = ANNOTATED_DATA_DATASET_ID,
    ) -> PackageFolderRegistration:
        """Scan ``folder`` requiring finalized packages, write its manifest under
        ``<workspace_root>/datasets/<dataset_id>``, and replace the registered
        corpus. Clears registration if ``DatasetManifestAssemblyError`` is raised.
        """
        return self._register_folder(
            folder,
            dataset_id=dataset_id,
            require_finalized=True,
        )

    def scan_package_folder(
        self,
        folder: str | Path,
        *,
        dataset_id: str,
        require_finalized: bool,
    ) -> PackageFolderRegistration:
        """Scan ``folder`` and write ``<workspace_root>/datasets/<dataset_id>`` without
        mutating in-memory session state, so it can run on a worker thread.

        Apply the result via :meth:`adopt_registration`, or clear registration via
        :meth:`adopt_failed_manifest` on ``DatasetManifestAssemblyError``.
        """

        return register_package_folder(
            folder,
            dataset_root=self.workspace_root / "datasets" / dataset_id,
            dataset_id=dataset_id,
            sample_metadata_path=self.sample_metadata_path,
            require_finalized=require_finalized,
        )

    def adopt_registration(self, registration: PackageFolderRegistration) -> PackageFolderRegistration:
        """Replace the registered corpus from a scan result, clearing
        ``split_manifest_path`` and emitting ``sample_package_dirs_changed``. A
        refused registration clears corpus and manifest paths.
        """

        if not registration.registered:
            self._clear_registered_corpus()
            return registration
        self.sample_package_dirs = list(registration.registered_package_dirs)
        self.dataset_manifest_path = registration.dataset_manifest_path
        self.split_manifest_path = None
        self.annotated_data_root = registration.annotated_data_root
        self.signals.sample_package_dirs_changed.emit()
        return registration

    def adopt_failed_manifest(self) -> None:
        """Clear the registered corpus after its dataset manifest could not be assembled."""

        self._clear_registered_corpus()

    def _register_folder(
        self,
        folder: str | Path,
        *,
        dataset_id: str,
        require_finalized: bool,
    ) -> PackageFolderRegistration:
        """Scan and adopt a package folder, clearing the prior corpus only on
        ``DatasetManifestAssemblyError`` so non-manifest scan errors leave an
        existing valid corpus intact.
        """

        try:
            registration = self.scan_package_folder(
                folder, dataset_id=dataset_id, require_finalized=require_finalized
            )
        except DatasetManifestAssemblyError:
            self.adopt_failed_manifest()
            raise
        return self.adopt_registration(registration)

    def _clear_registered_corpus(self) -> None:
        self.sample_package_dirs = []
        self.dataset_manifest_path = None
        self.split_manifest_path = None
        self.annotated_data_root = None
        self.signals.sample_package_dirs_changed.emit()

    def register_annotator_export_zip_folder(
        self,
        folder: str | Path,
        *,
        source_lab: str | None = None,
    ) -> AnnotatorExportIntakeResult:
        """Unpack export ZIPs from ``folder`` into ``<workspace_root>/training-intake/``
        (applying ``source_lab`` to packages naming no lab) and adopt the resulting
        corpus and manifest.
        """
        return self.adopt_annotator_export_intake(
            self.intake_annotator_export_zip_folder(folder, source_lab=source_lab)
        )

    def annotator_export_zips_needing_a_lab(self, folder: str | Path) -> tuple[Path, ...]:
        """Return sorted unreceived ``*.zip`` archives in ``folder`` whose packages name
        no sending laboratory.
        """

        return archives_needing_a_lab_named(
            tuple(sorted(Path(folder).glob("*.zip"))),
            output_root=self.workspace_root / "training-intake",
        )

    def intake_annotator_export_zip_folder(
        self, folder: str | Path, *, source_lab: str | None = None
    ) -> AnnotatorExportIntakeResult:
        """Unpack sorted ``*.zip`` archives from ``folder`` into
        ``<workspace_root>/training-intake/`` without mutating session state (safe on
        a worker thread). Apply via :meth:`adopt_annotator_export_intake`.
        """

        zip_paths = tuple(sorted(Path(folder).glob("*.zip")))
        return intake_annotator_export_zips(
            zip_paths=zip_paths,
            output_root=self.workspace_root / "training-intake",
            created_by=None,
            source_lab=source_lab,
        )

    def adopt_annotator_export_intake(self, result: AnnotatorExportIntakeResult) -> AnnotatorExportIntakeResult:
        """Replace the registered corpus and manifest paths from
        ``result.dataset_manifest_path``, clearing ``split_manifest_path`` and
        emitting ``sample_package_dirs_changed``.
        """

        manifest = DatasetManifest.read_yaml(result.dataset_manifest_path)
        self.sample_package_dirs = [
            entry.package_dir for entry in manifest.entries
        ]
        self.dataset_manifest_path = result.dataset_manifest_path
        self.split_manifest_path = None
        self.annotated_data_root = result.annotated_data_root
        self.signals.sample_package_dirs_changed.emit()
        return result

    def prepare_dataset(
        self,
        *,
        dataset_id: str,
        validation_count: int = 1,
        sample_metadata_path: str | Path | None = None,
        sample_dirs: Sequence[Path] | None = None,
    ) -> tuple[DatasetManifest, SplitManifest]:
        """Write ``dataset.yaml`` and default ``splits.yaml`` under
        ``<workspace_root>/datasets/<dataset_id>`` from ``sample_dirs`` (or all
        registered packages) and record both paths. Raises ``ValueError`` if no
        packages are selected.
        """
        assembly_dirs = (
            list(sample_dirs)
            if sample_dirs is not None
            else self.sample_package_dirs
        )
        if not assembly_dirs:
            raise ValueError("no exported sample packages are registered in the session")

        dataset_root = self.workspace_root / "datasets" / dataset_id
        dataset_manifest = assemble_dataset_manifest(
            dataset_root=dataset_root,
            dataset_id=dataset_id,
            sample_dirs=assembly_dirs,
            sample_metadata_path=sample_metadata_path,
        )
        from ciliascope.datasets.splits import write_default_split_manifest

        split_manifest = write_default_split_manifest(
            dataset_manifest,
            dataset_root / "splits.yaml",
            validation_count=validation_count,
        )
        self.dataset_manifest_path = dataset_root / "dataset.yaml"
        self.split_manifest_path = dataset_root / "splits.yaml"
        return dataset_manifest, split_manifest


def _image_key_for_registration(package_dir: Path, *, unreadable: str, then: str = "") -> str:
    """The key of the package's image, or a refusal: ``unreadable``, why, then ``then``."""

    try:
        return package_image_key(package_dir)
    except OSError as error:
        why = os_error_in_words(error)
    except (ValueError, KeyError) as error:
        why = str(error)
    raise InputRefusal(f"{unreadable} ({why}){then}")
