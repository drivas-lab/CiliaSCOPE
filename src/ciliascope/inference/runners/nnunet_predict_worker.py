"""Subprocess worker for calibrated nnU-Net v2 semantic inference.

The worker stages one image (or a manifest of images) as the NIfTI layout
``nnUNetv2_predict`` reads, checks that the upstream reader recovers the staged
pixel spacing and extent, runs the pinned nnU-Net executable against a trained
fold, and writes int32 OME-TIFF labels plus a runtime-identity record. It runs
only as a supervised child. The in-process predictor in
:mod:`ciliascope.inference.runners.nnunet_cilium_runner` reuses the input
preparation and reader checks defined here.

Run as ``python -m``, :func:`main` exits with ``EXIT_OK`` (0),
``EXIT_MISSING_NNUNET`` (31) on a ``ModuleNotFoundError`` (nnU-Net, a
dependency or the executable missing), ``EXIT_INVALID_OUTPUT`` (32) on a
``ValueError`` (a refused argument, digest, checkpoint, staged input or
output), and ``EXIT_RUNTIME_FAILURE`` (33) on a containment refusal or any
other exception.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import yaml

from ciliascope.code_identity import compute_source_tree_sha256
from ciliascope.hashing import sha256_of_text_file
from ciliascope.io.atomic import atomic_write_text
from ciliascope.contracts.validators import require_positive_float
from ciliascope.io.formats.nnunet_nifti import (
    read_singleton_z_nifti_labels,
    require_nibabel_available,
    write_singleton_z_nifti,
)
from ciliascope.io.formats.ome_tiff import write_ome_tiff
from ciliascope.runtime.nnunet_subprocess import (
    compose_nnunet_environment,
    resolve_executable_metadata,
    validate_worker_count,
)
from ciliascope.runtime.nnunet_subprocess import (
    validate_device as _validate_device,
)
from ciliascope.runtime.nnunet_subprocess import (
    validate_required_text as _validate_required_text,
)
from ciliascope.runtime.nnunet_subprocess import (
    validate_sha256 as _validate_sha256,
)
from ciliascope.io.yaml_files import read_yaml_document

EXIT_OK = 0
EXIT_MISSING_NNUNET = 31
EXIT_INVALID_OUTPUT = 32
EXIT_RUNTIME_FAILURE = 33

SUPPORTED_INPUT_FILE_ENDINGS = {".nii.gz"}


@dataclass(frozen=True)
class NnUnetReaderObservation:
    """Observed behavior of the upstream reader selected for a staged file.

    Attributes
    ----------
    file_ending : str
        File ending the reader was selected for.
    selected_reader_class, selected_reader_module : str
        Name and module of the reader class nnU-Net selected.
    selected_reader_source_path : Path
        Source file of that module.
    selected_reader_source_sha256 : str
        Text digest of the reader's source module, with CRLF and lone CR
        read as LF, so the same upstream release gives the same digest on
        every platform.
    spacing : tuple[float, ...]
        Spacing the reader reports, ``(z, y, x)``.
    array_shape : tuple[int, ...]
        Shape of the array the reader returns.
    """

    file_ending: str
    selected_reader_class: str
    selected_reader_module: str
    selected_reader_source_path: Path
    selected_reader_source_sha256: str
    spacing: tuple[float, ...]
    array_shape: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        """The observation as record fields; spacing and shape as ``reader_*`` lists."""
        return {
            "file_ending": self.file_ending,
            "selected_reader_class": self.selected_reader_class,
            "selected_reader_module": self.selected_reader_module,
            "selected_reader_source_path": str(self.selected_reader_source_path),
            "selected_reader_source_sha256": self.selected_reader_source_sha256,
            "reader_spacing": list(self.spacing),
            "reader_array_shape": list(self.array_shape),
        }


def run_nnunet_worker(
    *,
    input_image_path: str | Path,
    output_labels_path: str | Path,
    runtime_metadata_path: str | Path,
    nnunet_results_dir: str | Path,
    dataset_id: str,
    nnunet_configuration: str,
    fold: str,
    trainer_name: str,
    plans_identifier: str,
    checkpoint_name: str,
    input_file_ending: str,
    pixel_size_um: float,
    nnunet_executable: str,
    nnunet_executable_sha256: str,
    nnunet_package_version: str,
    nnunet_source_root: str | Path,
    nnunet_source_tree_sha256: str,
    device: str,
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
    disable_tta: bool,
    disable_progress_bar: bool,
    cuda_visible_devices: str | None = None,
    extra_pythonpath: tuple[str | Path, ...] = (),
) -> None:
    """Stage one 2D image, invoke nnU-Net v2, and write int32 OME-TIFF labels.

    Before predicting, the worker checks every argument, that it runs as a
    supervised child, that the executable, package version and source tree
    match their recorded digests, that the fold checkpoint reads
    weights-only, and that the upstream reader recovers each staged channel
    file's spacing and extent. The runtime-identity record is written to
    ``runtime_metadata_path`` after the labels.

    Parameters
    ----------
    input_image_path : str | Path
        TIFF image, ``(H, W)`` or channel-stacked ``(C, H, W)``.
    output_labels_path : str | Path
        OME-TIFF label image to write, calibrated at ``pixel_size_um``.
    runtime_metadata_path : str | Path
        YAML runtime-identity record to write.
    nnunet_results_dir : str | Path
        nnU-Net results folder holding the trained model.
    dataset_id, nnunet_configuration, fold, trainer_name, plans_identifier, checkpoint_name : str
        The trained fold, as ``nnUNetv2_predict`` names it (``-d``, ``-c``,
        ``-f``, ``-tr``, ``-p``, ``-chk``).
    input_file_ending : str
        Staged file ending; only ``.nii.gz`` is supported.
    pixel_size_um : float
        Pixel size, in micrometres per pixel; positive.
    nnunet_executable, nnunet_executable_sha256 : str
        ``nnUNetv2_predict`` executable and its SHA-256.
    nnunet_package_version : str
        Recorded nnU-Net version; the public release must match.
    nnunet_source_root : str | Path
        Directory holding the ``nnunetv2`` package.
    nnunet_source_tree_sha256 : str
        Expected digest of the ``nnunetv2`` source tree.
    device : str
        ``cpu``, ``cuda`` or ``mps``.
    num_processes_preprocessing, num_processes_segmentation_export : int
        nnU-Net worker counts (``-npp``, ``-nps``); zero or more.
    disable_tta, disable_progress_bar : bool
        Passed as nnU-Net's ``--disable_tta`` and ``--disable_progress_bar``.
    cuda_visible_devices : str | None
        ``CUDA_VISIBLE_DEVICES`` for the nnU-Net process.
    extra_pythonpath : tuple[str | Path, ...]
        Directories added to the nnU-Net process's ``PYTHONPATH``.

    Raises
    ------
    ValueError
        If an argument, digest, version, checkpoint, staged-reader
        observation or output label image is refused.
    TypeError
        If a flag is not a ``bool`` or ``pixel_size_um`` is not a real
        number.
    ModuleNotFoundError
        If nnU-Net or its executable is not installed.
    RuntimeError
        If not running inside a supervised worker context.
    subprocess.CalledProcessError
        If ``nnUNetv2_predict`` exits with an error.
    """

    _require_supervised_worker_context(device=device)
    _validate_worker_arguments(
        dataset_id=dataset_id,
        nnunet_configuration=nnunet_configuration,
        fold=fold,
        trainer_name=trainer_name,
        plans_identifier=plans_identifier,
        checkpoint_name=checkpoint_name,
        input_file_ending=input_file_ending,
        nnunet_executable=nnunet_executable,
        nnunet_executable_sha256=nnunet_executable_sha256,
        nnunet_package_version=nnunet_package_version,
        nnunet_source_tree_sha256=nnunet_source_tree_sha256,
        device=device,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
        disable_tta=disable_tta,
        disable_progress_bar=disable_progress_bar,
    )
    require_positive_float(pixel_size_um, "pixel_size_um")

    nnunet_source_root = Path(nnunet_source_root)
    dataset_json, executable_metadata, source_identity = _preflight_nnunet_runtime(
        nnunet_executable=nnunet_executable,
        nnunet_executable_sha256=nnunet_executable_sha256,
        nnunet_package_version=nnunet_package_version,
        nnunet_source_root=nnunet_source_root,
        nnunet_source_tree_sha256=nnunet_source_tree_sha256,
        input_file_ending=input_file_ending,
        device=device,
    )
    _check_fold_checkpoint(
        nnunet_results_dir=Path(nnunet_results_dir),
        dataset_id=dataset_id,
        trainer_name=trainer_name,
        plans_identifier=plans_identifier,
        nnunet_configuration=nnunet_configuration,
        fold=fold,
        checkpoint_name=checkpoint_name,
    )

    input_image = np.asarray(tifffile.imread(input_image_path), dtype=np.float32)
    channel_images, spatial_shape = channel_images_to_stage(input_image)

    with tempfile.TemporaryDirectory(prefix="ciliascope-nnunet-") as scratch_dir:
        scratch = Path(scratch_dir)
        staged_input = scratch / "input"
        staged_input.mkdir()
        output_dir = scratch / "output"
        output_dir.mkdir()

        staged_paths = _stage_channel_niftis(
            channel_images, staged_input, float(pixel_size_um)
        )

        with TemporarySysPath(nnunet_source_root):
            for staged_path in staged_paths:
                observation = inspect_upstream_reader(dataset_json, staged_path)
                require_reader_observation_matches_staged_image(
                    observation=observation,
                    image_shape=spatial_shape,
                    pixel_size_um=float(pixel_size_um),
                )
        env, environment_record = build_nnunet_environment(
            base_env=os.environ,
            scratch=scratch,
            nnunet_results_dir=Path(nnunet_results_dir),
            nnunet_source_root=nnunet_source_root,
            cuda_visible_devices=cuda_visible_devices,
            extra_pythonpath=tuple(Path(path) for path in extra_pythonpath),
            num_processes_preprocessing=num_processes_preprocessing,
            num_processes_segmentation_export=num_processes_segmentation_export,
        )

        argv = _predict_argv(
            resolved_executable=executable_metadata["resolved_executable"],
            staged_input=staged_input,
            output_dir=output_dir,
            dataset_id=dataset_id,
            nnunet_configuration=nnunet_configuration,
            fold=fold,
            trainer_name=trainer_name,
            plans_identifier=plans_identifier,
            checkpoint_name=checkpoint_name,
            device=device,
            num_processes_preprocessing=num_processes_preprocessing,
            num_processes_segmentation_export=num_processes_segmentation_export,
            disable_tta=disable_tta,
            disable_progress_bar=disable_progress_bar,
        )
        _run_predict(argv, env=env, nnunet_executable=nnunet_executable)

        labels = _read_single_output(output_dir)
        if labels.ndim != 2 or labels.shape != spatial_shape:
            raise ValueError(
                "nnU-Net worker expects a 2D label image matching the input, "
                f"got shape {labels.shape}"
            )

        output_labels_path = Path(output_labels_path)
        output_labels_path.parent.mkdir(parents=True, exist_ok=True)
        write_ome_tiff(
            output_labels_path,
            labels.astype(np.int32, copy=False),
            pixel_size_um=pixel_size_um,
        )

        _write_runtime_metadata(
            runtime_metadata_path,
            executable_metadata=executable_metadata,
            source_identity=source_identity,
            environment_record=environment_record,
            argv=argv,
            dataset_id=dataset_id,
            nnunet_configuration=nnunet_configuration,
            fold=fold,
            trainer_name=trainer_name,
            plans_identifier=plans_identifier,
            checkpoint_name=checkpoint_name,
            input_file_ending=input_file_ending,
            nnunet_results_dir=nnunet_results_dir,
            device=device,
            disable_tta=disable_tta,
            disable_progress_bar=disable_progress_bar,
            extra={
                "selected_reader_class": observation.selected_reader_class,
                "selected_reader_module": observation.selected_reader_module,
                "selected_reader_source_path": str(
                    observation.selected_reader_source_path
                ),
                "selected_reader_source_sha256": (
                    observation.selected_reader_source_sha256
                ),
                "reader_spacing": list(observation.spacing),
                "reader_array_shape": list(observation.array_shape),
                "pixel_size_um": float(pixel_size_um),
            },
        )


def run_nnunet_worker_batch(
    *,
    batch_manifest_path: str | Path,
    input_images_dir: str | Path,
    output_labels_dir: str | Path,
    runtime_metadata_path: str | Path,
    nnunet_results_dir: str | Path,
    dataset_id: str,
    nnunet_configuration: str,
    fold: str,
    trainer_name: str,
    plans_identifier: str,
    checkpoint_name: str,
    input_file_ending: str,
    nnunet_executable: str,
    nnunet_executable_sha256: str,
    nnunet_package_version: str,
    nnunet_source_root: str | Path,
    nnunet_source_tree_sha256: str,
    device: str,
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
    disable_tta: bool,
    disable_progress_bar: bool,
    cuda_visible_devices: str | None = None,
    extra_pythonpath: tuple[str | Path, ...] = (),
) -> None:
    """Stage many 2D images, invoke nnU-Net v2 once, and write per-case labels.

    This is the batched twin of :func:`run_nnunet_worker`. nnU-Net loads the
    trained weights when its predict process starts, so predicting each image in
    its own subprocess reloads the model every time; over a held-out fold that
    reload dominates the wall time. Writing every case into one input folder and
    invoking ``nnUNetv2_predict`` a single time loads the model once for the
    whole fold.

    Each case is staged as ``{case_id}_{channel:04d}.nii.gz`` (nnU-Net's
    per-case, per-channel layout), its first channel file is validated
    against the upstream reader (the single-image path checks every channel
    file), and its output label image is checked against its own input
    extent. Both paths run the same ``nnUNetv2_predict`` command, so the
    batched label for any case is identical to the label the single-image
    path would produce for that case; only the number of model loads
    differs.

    The parameters not listed below, and the exceptions not listed below,
    are those of :func:`run_nnunet_worker`.

    Parameters
    ----------
    batch_manifest_path : str | Path
        YAML manifest with a ``cases`` list; each case maps ``case_id``
        (letters, digits and hyphens, starting with a letter or digit),
        ``input_filename`` (a bare file name) and a positive
        ``pixel_size_um``.
    input_images_dir : str | Path
        Folder holding the cases' input TIFFs.
    output_labels_dir : str | Path
        Folder the ``{case_id}.ome.tif`` int32 label images are written to.
    runtime_metadata_path : str | Path
        YAML runtime-identity record to write, with one entry per case.

    Raises
    ------
    ValueError
        As :func:`run_nnunet_worker`, and for a manifest with no cases, a
        malformed or duplicate case, or a case id or file name outside the
        rules above.
    """

    _require_supervised_worker_context(device=device)
    _validate_worker_arguments(
        dataset_id=dataset_id,
        nnunet_configuration=nnunet_configuration,
        fold=fold,
        trainer_name=trainer_name,
        plans_identifier=plans_identifier,
        checkpoint_name=checkpoint_name,
        input_file_ending=input_file_ending,
        nnunet_executable=nnunet_executable,
        nnunet_executable_sha256=nnunet_executable_sha256,
        nnunet_package_version=nnunet_package_version,
        nnunet_source_tree_sha256=nnunet_source_tree_sha256,
        device=device,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
        disable_tta=disable_tta,
        disable_progress_bar=disable_progress_bar,
    )

    cases = _read_batch_manifest(batch_manifest_path)

    nnunet_source_root = Path(nnunet_source_root)
    dataset_json, executable_metadata, source_identity = _preflight_nnunet_runtime(
        nnunet_executable=nnunet_executable,
        nnunet_executable_sha256=nnunet_executable_sha256,
        nnunet_package_version=nnunet_package_version,
        nnunet_source_root=nnunet_source_root,
        nnunet_source_tree_sha256=nnunet_source_tree_sha256,
        input_file_ending=input_file_ending,
        device=device,
    )
    _check_fold_checkpoint(
        nnunet_results_dir=Path(nnunet_results_dir),
        dataset_id=dataset_id,
        trainer_name=trainer_name,
        plans_identifier=plans_identifier,
        nnunet_configuration=nnunet_configuration,
        fold=fold,
        checkpoint_name=checkpoint_name,
    )

    input_images_dir = Path(input_images_dir)
    output_labels_dir = Path(output_labels_dir)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ciliascope-nnunet-batch-") as scratch_dir:
        scratch = Path(scratch_dir)
        staged_input = scratch / "input"
        staged_input.mkdir()
        output_dir = scratch / "output"
        output_dir.mkdir()

        staged_cases: list[dict[str, object]] = []
        for case in cases:
            case_input_path = input_images_dir / case["input_filename"]
            image = np.asarray(tifffile.imread(case_input_path), dtype=np.float32)
            channel_images, spatial_shape = channel_images_to_stage(image)
            staged_paths = stage_case_channel_niftis(
                case["case_id"],
                channel_images,
                staged_input,
                case["pixel_size_um"],
            )
            staged_cases.append(
                {
                    "case_id": case["case_id"],
                    "pixel_size_um": case["pixel_size_um"],
                    "spatial_shape": spatial_shape,
                    "staged_paths": staged_paths,
                }
            )

        with TemporarySysPath(nnunet_source_root):
            case_observations: dict[str, NnUnetReaderObservation] = {}
            for staged in staged_cases:
                observation = inspect_upstream_reader(
                    dataset_json, staged["staged_paths"][0]
                )
                require_reader_observation_matches_staged_image(
                    observation=observation,
                    image_shape=staged["spatial_shape"],
                    pixel_size_um=staged["pixel_size_um"],
                )
                case_observations[staged["case_id"]] = observation

        env, environment_record = build_nnunet_environment(
            base_env=os.environ,
            scratch=scratch,
            nnunet_results_dir=Path(nnunet_results_dir),
            nnunet_source_root=nnunet_source_root,
            cuda_visible_devices=cuda_visible_devices,
            extra_pythonpath=tuple(Path(path) for path in extra_pythonpath),
            num_processes_preprocessing=num_processes_preprocessing,
            num_processes_segmentation_export=num_processes_segmentation_export,
        )

        argv = _predict_argv(
            resolved_executable=executable_metadata["resolved_executable"],
            staged_input=staged_input,
            output_dir=output_dir,
            dataset_id=dataset_id,
            nnunet_configuration=nnunet_configuration,
            fold=fold,
            trainer_name=trainer_name,
            plans_identifier=plans_identifier,
            checkpoint_name=checkpoint_name,
            device=device,
            num_processes_preprocessing=num_processes_preprocessing,
            num_processes_segmentation_export=num_processes_segmentation_export,
            disable_tta=disable_tta,
            disable_progress_bar=disable_progress_bar,
        )
        _run_predict(argv, env=env, nnunet_executable=nnunet_executable)

        case_records: list[dict[str, object]] = []
        for staged in staged_cases:
            case_id = staged["case_id"]
            labels = read_case_output(output_dir, case_id)
            if labels.ndim != 2 or labels.shape != staged["spatial_shape"]:
                raise ValueError(
                    "nnU-Net worker expects a 2D label image matching case "
                    f"{case_id!r} input, got shape {labels.shape}"
                )
            output_path = output_labels_dir / f"{case_id}.ome.tif"
            write_ome_tiff(
                output_path,
                labels.astype(np.int32, copy=False),
                pixel_size_um=staged["pixel_size_um"],
            )
            observation = case_observations[case_id]
            case_records.append(
                {
                    "case_id": case_id,
                    "output_filename": output_path.name,
                    "pixel_size_um": staged["pixel_size_um"],
                    "reader_spacing": list(observation.spacing),
                    "reader_array_shape": list(observation.array_shape),
                    "output_shape": [int(value) for value in labels.shape],
                }
            )

        _write_runtime_metadata(
            runtime_metadata_path,
            executable_metadata=executable_metadata,
            source_identity=source_identity,
            environment_record=environment_record,
            argv=argv,
            dataset_id=dataset_id,
            nnunet_configuration=nnunet_configuration,
            fold=fold,
            trainer_name=trainer_name,
            plans_identifier=plans_identifier,
            checkpoint_name=checkpoint_name,
            input_file_ending=input_file_ending,
            nnunet_results_dir=nnunet_results_dir,
            device=device,
            disable_tta=disable_tta,
            disable_progress_bar=disable_progress_bar,
            extra={
                "batch_case_count": len(case_records),
                "cases": case_records,
            },
        )


def _validate_worker_arguments(
    *,
    dataset_id: str,
    nnunet_configuration: str,
    fold: str,
    trainer_name: str,
    plans_identifier: str,
    checkpoint_name: str,
    input_file_ending: str,
    nnunet_executable: str,
    nnunet_executable_sha256: str,
    nnunet_package_version: str,
    nnunet_source_tree_sha256: str,
    device: str,
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
    disable_tta: bool,
    disable_progress_bar: bool,
) -> None:
    """Validate the arguments the single-image and batch workers share."""

    _validate_required_text(dataset_id, "dataset_id")
    _validate_required_text(nnunet_configuration, "nnunet_configuration")
    _validate_required_text(fold, "fold")
    _validate_required_text(trainer_name, "trainer_name")
    _validate_required_text(plans_identifier, "plans_identifier")
    _validate_required_text(checkpoint_name, "checkpoint_name")
    _validate_required_text(nnunet_executable, "nnunet_executable")
    _validate_required_text(nnunet_package_version, "nnunet_package_version")
    _validate_sha256(nnunet_executable_sha256, "nnunet_executable_sha256")
    _validate_sha256(nnunet_source_tree_sha256, "nnunet_source_tree_sha256")
    _validate_device(device)
    validate_worker_count(num_processes_preprocessing, "num_processes_preprocessing")
    validate_worker_count(
        num_processes_segmentation_export,
        "num_processes_segmentation_export",
    )
    _validate_bool(disable_tta, "disable_tta")
    _validate_bool(disable_progress_bar, "disable_progress_bar")
    _validate_input_file_ending(input_file_ending)


def _check_fold_checkpoint(
    *,
    nnunet_results_dir: Path,
    dataset_id: str,
    trainer_name: str,
    plans_identifier: str,
    nnunet_configuration: str,
    fold: str,
    checkpoint_name: str,
) -> None:
    """Refuse the fold checkpoint ``nnUNetv2_predict`` will unpickle unless it reads weights-only.

    The file is found as nnU-Net finds it. A trained model lies at
    ``<results>/<dataset>/<trainer>__<plans>__<configuration>/`` and each fold
    at ``fold_<n>``, or ``fold_all`` for the fold trained on every case. A
    dataset named by number is the one folder whose name starts with
    ``Dataset`` and the number in three digits; of the folders nnU-Net
    searches, only the results folder holds datasets in the worker's
    environment, whose raw and preprocessed folders are scratch.
    """

    from ciliascope.training.nnunet.checkpoint_reading import check_checkpoint_weights_only

    if dataset_id.startswith("Dataset"):
        dataset = dataset_id
    else:
        prefix = "Dataset%03d" % int(dataset_id)
        found = (
            sorted(
                path.name
                for path in nnunet_results_dir.iterdir()
                if path.is_dir() and path.name.startswith(prefix)
            )
            if nnunet_results_dir.is_dir()
            else []
        )
        if len(found) != 1:
            raise ValueError(
                f"nnU-Net needs exactly one results folder for dataset {dataset_id} "
                f"under {nnunet_results_dir}; found {found}"
            )
        dataset = found[0]
    fold_dir = "fold_all" if fold == "all" else f"fold_{int(fold)}"
    check_checkpoint_weights_only(
        nnunet_results_dir
        / dataset
        / f"{trainer_name}__{plans_identifier}__{nnunet_configuration}"
        / fold_dir
        / checkpoint_name
    )


def _predict_argv(
    *,
    resolved_executable: str,
    staged_input: Path,
    output_dir: Path,
    dataset_id: str,
    nnunet_configuration: str,
    fold: str,
    trainer_name: str,
    plans_identifier: str,
    checkpoint_name: str,
    device: str,
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
    disable_tta: bool,
    disable_progress_bar: bool,
) -> list[str]:
    """The ``nnUNetv2_predict`` command line for a staged input folder.

    Both workers build it here, so a batch prediction runs exactly the command
    a single-image prediction runs and differs only in how many cases the
    staged folder holds.
    """

    argv = [
        resolved_executable,
        "-i",
        str(staged_input),
        "-o",
        str(output_dir),
        "-d",
        dataset_id,
        "-c",
        nnunet_configuration,
        "-f",
        fold,
        "-tr",
        trainer_name,
        "-p",
        plans_identifier,
        "-chk",
        checkpoint_name,
        "-device",
        device,
        "-npp",
        str(num_processes_preprocessing),
        "-nps",
        str(num_processes_segmentation_export),
    ]
    if disable_tta:
        argv.append("--disable_tta")
    if disable_progress_bar:
        argv.append("--disable_progress_bar")
    return argv


def _run_predict(argv: list[str], *, env: dict[str, str], nnunet_executable: str) -> None:
    try:
        subprocess.run(argv, check=True, env=env)
    except FileNotFoundError as exc:
        raise ModuleNotFoundError(
            f"nnU-Net executable {nnunet_executable!r} not found on PATH"
        ) from exc


def _write_runtime_metadata(
    runtime_metadata_path: str | Path,
    *,
    executable_metadata: Mapping[str, object],
    source_identity: Mapping[str, object],
    environment_record: Mapping[str, object],
    argv: Sequence[str],
    dataset_id: str,
    nnunet_configuration: str,
    fold: str,
    trainer_name: str,
    plans_identifier: str,
    checkpoint_name: str,
    input_file_ending: str,
    nnunet_results_dir: str | Path,
    device: str,
    disable_tta: bool,
    disable_progress_bar: bool,
    extra: Mapping[str, object],
) -> None:
    """Write the runtime-identity record both workers emit, plus mode-specific fields."""

    runtime_metadata = {
        **executable_metadata,
        **source_identity,
        "file_ending": input_file_ending,
        "environment": environment_record,
        "argv": [str(item) for item in argv],
        "dataset_id": dataset_id,
        "nnunet_configuration": nnunet_configuration,
        "fold": fold,
        "trainer_name": trainer_name,
        "plans_identifier": plans_identifier,
        "checkpoint_name": checkpoint_name,
        "input_file_ending": input_file_ending,
        "nnunet_results_dir": str(Path(nnunet_results_dir)),
        "device": device,
        "disable_tta": bool(disable_tta),
        "disable_progress_bar": bool(disable_progress_bar),
        **extra,
    }
    runtime_metadata_path = Path(runtime_metadata_path)
    runtime_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        runtime_metadata_path,
        yaml.safe_dump(runtime_metadata, sort_keys=True),
        encoding="utf-8",
    )


def preflight_nnunet_worker_package_prerequisites(
    *,
    nnunet_package_version: str,
) -> None:
    """Validate installed nnU-Net package metadata before source hashing.

    The installed and the recorded version must name the same nnU-Net release.
    A model recorded against a CiliaSCOPE build of 2.8.0
    (``2.8.0+ciliascope.<tree>``) is accepted under the public 2.8.0 release,
    which predicts it identically; the source-tree digest checked next pins the
    exact code either way.

    Parameters
    ----------
    nnunet_package_version : str
        The recorded nnU-Net version.

    Raises
    ------
    ValueError
        If the version is empty or names another public release than the
        installed one.
    ModuleNotFoundError
        If ``nnunetv2`` is not installed.
    """

    from ciliascope.inference.runners.nnunet_cilium_runner import nnunet_versions_match

    _validate_required_text(nnunet_package_version, "nnunet_package_version")
    try:
        actual_version = importlib.metadata.version("nnunetv2")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ModuleNotFoundError("nnunetv2 package is not installed") from exc
    if not nnunet_versions_match(actual_version, nnunet_package_version):
        raise ValueError(
            "nnunetv2 package version mismatch: expected "
            f"{nnunet_package_version}, got {actual_version}"
        )


def _preflight_nnunet_runtime(
    *,
    nnunet_executable: str,
    nnunet_executable_sha256: str,
    nnunet_package_version: str,
    nnunet_source_root: Path,
    nnunet_source_tree_sha256: str,
    input_file_ending: str,
    device: str,
) -> tuple[dict[str, object], dict[str, str], dict[str, object]]:
    dataset_json = {
        "file_ending": input_file_ending,
        "overwrite_image_reader_writer": "NibabelIO",
    }
    executable_metadata = _resolve_executable_metadata(
        nnunet_executable,
        expected_sha256=nnunet_executable_sha256,
    )
    from ciliascope.runtime.runtime_safety import (
        require_requested_accelerator_runtime,
    )

    require_requested_accelerator_runtime(
        device,
        surface="nnU-Net",
        abort_reason="aborting before uncapped worker execution.",
    )
    with TemporarySysPath(nnunet_source_root):
        selected_reader_class = _selected_reader_class(
            dataset_json,
            Path(f"case_0000{input_file_ending}"),
        )
        source_identity = resolve_nnunet_source_identity(
            expected_tree_sha256=nnunet_source_tree_sha256,
            expected_package_version=nnunet_package_version,
            selected_reader_class=selected_reader_class,
        )
    require_nibabel_available()
    return dataset_json, executable_metadata, source_identity


def resolve_nnunet_source_identity(
    *,
    expected_tree_sha256: str,
    expected_package_version: str,
    selected_reader_class: type,
) -> dict[str, object]:
    """Return package, source-tree, and selected-reader identity.

    The version must name the expected nnU-Net release
    (:func:`~ciliascope.inference.runners.nnunet_cilium_runner.nnunet_versions_match`);
    the source-tree digest must equal the expected one exactly.

    Parameters
    ----------
    expected_tree_sha256 : str
        Expected digest of the ``nnunetv2`` source tree.
    expected_package_version : str
        Recorded nnU-Net version.
    selected_reader_class : type
        The image reader class nnU-Net selected; its module locates the
        package.

    Returns
    -------
    dict[str, object]
        ``nnunet_package``, ``nnunet_package_version``,
        ``nnunet_source_root``, ``nnunet_source_tree_path``,
        ``nnunet_source_tree_sha256`` and the ``selected_reader_*`` class,
        module, source path and source digest.

    Raises
    ------
    ValueError
        If a digest is malformed or does not match, the version is empty or
        does not match, or the package source path is unexpected.
    ModuleNotFoundError
        If ``nnunetv2`` or the reader's source cannot be found.
    """

    from ciliascope.inference.runners.nnunet_cilium_runner import nnunet_versions_match

    _validate_sha256(expected_tree_sha256, "expected_tree_sha256")
    _validate_required_text(expected_package_version, "expected_package_version")
    try:
        actual_version = importlib.metadata.version("nnunetv2")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ModuleNotFoundError("nnunetv2 package is not installed") from exc
    if not nnunet_versions_match(actual_version, expected_package_version):
        raise ValueError(
            "nnU-Net package version mismatch: expected "
            f"{expected_package_version}, got {actual_version}"
        )

    reader_source_path = _class_source_path(selected_reader_class)
    package_dir = _find_nnunet_package_dir(reader_source_path)
    source_root = package_dir.parent
    actual_tree_sha256 = compute_source_tree_sha256(package_dir)
    if actual_tree_sha256 != expected_tree_sha256:
        raise ValueError(
            "nnU-Net source-tree SHA-256 mismatch for "
            f"{package_dir}: expected {expected_tree_sha256}, "
            f"got {actual_tree_sha256}"
        )
    return {
        "nnunet_package": "nnunetv2",
        "nnunet_package_version": actual_version,
        "nnunet_source_root": str(source_root),
        "nnunet_source_tree_path": str(package_dir),
        "nnunet_source_tree_sha256": actual_tree_sha256,
        "selected_reader_class": selected_reader_class.__name__,
        "selected_reader_module": selected_reader_class.__module__,
        "selected_reader_source_path": str(reader_source_path),
        "selected_reader_source_sha256": sha256_of_text_file(reader_source_path),
    }


def build_nnunet_environment(
    *,
    base_env: Mapping[str, str],
    scratch: Path,
    nnunet_results_dir: Path,
    nnunet_source_root: Path,
    cuda_visible_devices: str | None,
    extra_pythonpath: tuple[Path, ...] = (),
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
) -> tuple[dict[str, str], dict[str, object]]:
    """Build the explicit subprocess environment and its provenance record.

    The inference path derives the ``raw`` and ``preprocessed`` mounts under
    ``scratch`` and delegates to the shared composer
    (:func:`~ciliascope.runtime.nnunet_subprocess.compose_nnunet_environment`)
    so the inference and training environments cannot drift.

    Returns
    -------
    env : dict[str, str]
        The environment for the nnU-Net process.
    record : dict[str, object]
        Its provenance record.
    """

    return compose_nnunet_environment(
        base_env=base_env,
        nnunet_raw=Path(scratch) / "raw",
        nnunet_preprocessed=Path(scratch) / "preprocessed",
        nnunet_results=Path(nnunet_results_dir),
        nnunet_source_root=nnunet_source_root,
        cuda_visible_devices=cuda_visible_devices,
        extra_pythonpath=extra_pythonpath,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
    )


def _validate_input_file_ending(input_file_ending: str) -> None:
    if input_file_ending not in SUPPORTED_INPUT_FILE_ENDINGS:
        raise ValueError(
            "calibrated nnU-Net runtime currently supports only verified "
            f"{sorted(SUPPORTED_INPUT_FILE_ENDINGS)} input files, got "
            f"{input_file_ending!r}"
        )


def _validate_bool(value: object, label: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool, got {type(value).__name__}")


def _resolve_executable_metadata(
    nnunet_executable: str,
    *,
    expected_sha256: str,
) -> dict[str, str]:
    return resolve_executable_metadata(
        nnunet_executable,
        expected_sha256=expected_sha256,
        name_key="nnunet_executable",
    )


def _write_staged_nifti(
    input_image: np.ndarray,
    path: str | Path,
    pixel_size_um: float,
) -> None:
    require_positive_float(pixel_size_um, "pixel_size_um")
    write_singleton_z_nifti(
        input_image,
        path,
        pixel_size_um=pixel_size_um,
        dtype=np.float32,
    )


def channel_images_to_stage(
    input_image: np.ndarray,
) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Split a worker input array into per-channel planes and its (H, W) extent.

    A plain ``(H, W)`` array is a single-channel case; a channel-stacked
    ``(C, H, W)`` array is ``C`` channels sharing one spatial extent, which is
    how nnU-Net groups the per-channel ``_{index:04d}`` files of one case. Any
    other rank is refused rather than guessed at.

    Parameters
    ----------
    input_image : np.ndarray
        ``(H, W)`` or ``(C, H, W)`` array.

    Returns
    -------
    channel_images : list[np.ndarray]
        One ``(H, W)`` plane per channel.
    spatial_shape : tuple[int, int]
        ``(H, W)``.

    Raises
    ------
    ValueError
        If the array is neither 2-D nor 3-D, or has zero channels.
    """

    if input_image.ndim == 2:
        return [input_image], (int(input_image.shape[0]), int(input_image.shape[1]))
    if input_image.ndim == 3:
        channel_count = int(input_image.shape[0])
        if channel_count < 1:
            raise ValueError(
                "nnU-Net worker expects at least one channel, got shape "
                f"{input_image.shape}"
            )
        spatial_shape = (int(input_image.shape[1]), int(input_image.shape[2]))
        return [input_image[index] for index in range(channel_count)], spatial_shape
    raise ValueError(
        "nnU-Net worker expects a 2D (H, W) or channel-stacked (C, H, W) input "
        f"image, got shape {input_image.shape}"
    )


def _stage_channel_niftis(
    channel_images: Sequence[np.ndarray],
    staged_input: Path,
    pixel_size_um: float,
) -> list[Path]:
    """Write each channel plane as ``case_<index>.nii.gz`` and return the paths.

    The per-channel ``_{index:04d}`` suffix is the layout nnU-Net groups into a
    single multi-channel case, the same suffix
    :mod:`ciliascope.training.nnunet.dataset_export` writes at training time.
    """

    staged_paths: list[Path] = []
    for channel_index, channel_image in enumerate(channel_images):
        staged_image = Path(staged_input) / f"case_{channel_index:04d}.nii.gz"
        _write_staged_nifti(channel_image, staged_image, float(pixel_size_um))
        staged_paths.append(staged_image)
    return staged_paths


def _read_single_output(output_dir: Path) -> np.ndarray:
    candidates = sorted(output_dir.glob("*.nii.gz"))
    if not candidates:
        contents = sorted(path.name for path in output_dir.iterdir())
        raise ValueError(
            "nnU-Net predict did not write a NIfTI label image in "
            f"{output_dir}; contents: {contents}"
        )
    if len(candidates) > 1:
        raise ValueError(
            "nnU-Net predict wrote multiple label images; expected one, got "
            f"{[path.name for path in candidates]}"
        )
    return read_singleton_z_nifti_labels(candidates[0])


_BATCH_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")


def _read_batch_manifest(path: str | Path) -> list[dict[str, object]]:
    """Read the adapter-written batch manifest of ``(case_id, file, spacing)``.

    Case ids are constrained to letters, digits, and hyphens with no underscore,
    so nnU-Net's ``_{channel:04d}`` suffix is the only underscore in a staged
    filename and its per-case grouping is never ambiguous.
    """

    path = Path(path)
    payload = read_yaml_document(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError(f"nnU-Net batch manifest must contain a 'cases' list: {path}")
    raw_cases = payload["cases"]
    if not raw_cases:
        raise ValueError(f"nnU-Net batch manifest declares no cases: {path}")
    cases: list[dict[str, object]] = []
    seen: set[str] = set()
    for entry in raw_cases:
        if not isinstance(entry, dict):
            raise ValueError("each nnU-Net batch case must be a mapping")
        case_id = entry.get("case_id")
        input_filename = entry.get("input_filename")
        _validate_required_text(case_id, "case_id")
        _validate_required_text(input_filename, "input_filename")
        if _BATCH_CASE_ID_RE.fullmatch(case_id) is None:
            raise ValueError(
                "nnU-Net batch case_id must match [A-Za-z0-9][A-Za-z0-9-]* "
                f"(no underscore or separators), got {case_id!r}"
            )
        if "/" in input_filename or "\\" in input_filename:
            raise ValueError(
                f"nnU-Net batch input_filename must be a bare name, got {input_filename!r}"
            )
        pixel_size_um = entry.get("pixel_size_um")
        require_positive_float(pixel_size_um, "pixel_size_um")
        if case_id in seen:
            raise ValueError(f"duplicate nnU-Net batch case_id {case_id!r}")
        seen.add(case_id)
        cases.append(
            {
                "case_id": case_id,
                "input_filename": input_filename,
                "pixel_size_um": float(pixel_size_um),
            }
        )
    return cases


def stage_case_channel_niftis(
    case_id: str,
    channel_images: Sequence[np.ndarray],
    staged_input: Path,
    pixel_size_um: float,
) -> list[Path]:
    """Write one case's channel planes as ``{case_id}_{channel:04d}.nii.gz``.

    Each plane is a float32 singleton-Z NIfTI calibrated at
    ``pixel_size_um`` (see
    :func:`~ciliascope.io.formats.nnunet_nifti.write_singleton_z_nifti`).

    Parameters
    ----------
    case_id : str
        Case id, the file-name prefix.
    channel_images : Sequence[np.ndarray]
        ``(H, W)`` planes in channel order.
    staged_input : Path
        Folder to write into.
    pixel_size_um : float
        Pixel size, in micrometres per pixel; positive.

    Returns
    -------
    list[Path]
        The written files, in channel order.
    """

    staged_paths: list[Path] = []
    for channel_index, channel_image in enumerate(channel_images):
        staged_image = Path(staged_input) / f"{case_id}_{channel_index:04d}.nii.gz"
        _write_staged_nifti(channel_image, staged_image, float(pixel_size_um))
        staged_paths.append(staged_image)
    return staged_paths


def read_case_output(output_dir: Path, case_id: str) -> np.ndarray:
    """Read the label image nnU-Net wrote for one case as a ``(Y, X)`` array.

    Raises
    ------
    ValueError
        If ``{case_id}.nii.gz`` is not in ``output_dir``; the message lists
        what is.
    """
    output_path = Path(output_dir) / f"{case_id}.nii.gz"
    if not output_path.is_file():
        contents = sorted(path.name for path in Path(output_dir).iterdir())
        raise ValueError(
            "nnU-Net predict did not write a NIfTI label image for case "
            f"{case_id!r} in {output_dir}; contents: {contents}"
        )
    return read_singleton_z_nifti_labels(output_path)


def _selected_reader_class(dataset_json: dict[str, object], example_file: Path) -> type:
    from nnunetv2.imageio.reader_writer_registry import (
        determine_reader_writer_from_dataset_json,
    )

    return determine_reader_writer_from_dataset_json(
        dataset_json,
        str(example_file),
        verbose=False,
    )


def inspect_upstream_reader(
    dataset_json: dict[str, object],
    example_file: Path,
) -> NnUnetReaderObservation:
    """Read a staged file with the reader nnU-Net selects for it and record what it saw.

    Parameters
    ----------
    dataset_json : dict[str, object]
        ``dataset.json`` content that selects the reader (its
        ``file_ending`` and any reader override).
    example_file : Path
        A staged channel file.

    Returns
    -------
    NnUnetReaderObservation
    """
    reader_cls = _selected_reader_class(dataset_json, example_file)
    array, properties = reader_cls().read_images((str(example_file),))
    source_path = _class_source_path(reader_cls)
    spacing = tuple(float(value) for value in properties["spacing"])
    return NnUnetReaderObservation(
        file_ending=str(dataset_json["file_ending"]),
        selected_reader_class=reader_cls.__name__,
        selected_reader_module=reader_cls.__module__,
        selected_reader_source_path=source_path,
        selected_reader_source_sha256=sha256_of_text_file(source_path),
        spacing=spacing,
        array_shape=tuple(int(value) for value in array.shape),
    )


def require_reader_observation_matches_staged_image(
    *,
    observation: NnUnetReaderObservation,
    image_shape: tuple[int, int],
    pixel_size_um: float,
) -> None:
    """Refuse a staged case the upstream reader does not see as staged.

    The reader must be ``NibabelIO``, report spacing
    ``(999 * pixel_size_um, pixel_size_um, pixel_size_um)`` (the z factor is
    the singleton-Z spacing ratio, ``Z_SPACING_RATIO`` of
    :mod:`ciliascope.io.formats.nnunet_nifti`) within a relative tolerance
    of 1e-6 (absolute 1e-9), and return an array of shape
    ``(1, 1, H, W)``.

    Parameters
    ----------
    observation : NnUnetReaderObservation
        What the reader returned.
    image_shape : tuple[int, int]
        ``(H, W)`` of the staged image.
    pixel_size_um : float
        Pixel size the case was staged at, in micrometres per pixel.

    Raises
    ------
    ValueError
        If the reader, spacing or shape differs.
    """
    expected_spacing = (
        float(pixel_size_um) * 999.0,
        float(pixel_size_um),
        float(pixel_size_um),
    )
    if observation.selected_reader_class != "NibabelIO":
        raise ValueError(
            "calibrated nnU-Net runtime requires NibabelIO for staged NIfTI, "
            f"got {observation.selected_reader_class!r}"
        )
    if len(observation.spacing) != 3 or any(
        not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)
        for actual, expected in zip(observation.spacing, expected_spacing, strict=True)
    ):
        raise ValueError(
            "upstream nnU-Net reader spacing does not match the staged "
            f"calibration: expected {expected_spacing}, got {observation.spacing}"
        )
    expected_shape = (1, 1, int(image_shape[0]), int(image_shape[1]))
    if observation.array_shape != expected_shape:
        raise ValueError(
            "upstream nnU-Net reader array shape does not match the staged "
            f"2D singleton-Z input: expected {expected_shape}, "
            f"got {observation.array_shape}"
        )


def _class_source_path(cls: type) -> Path:
    module = sys.modules.get(cls.__module__)
    module_file = None if module is None else getattr(module, "__file__", None)
    if module_file is None:
        spec = importlib.util.find_spec(cls.__module__)
        module_file = None if spec is None else spec.origin
    if module_file is None:
        raise ModuleNotFoundError(f"could not resolve source for {cls.__module__}")
    path = Path(module_file)
    if not path.is_file():
        raise ValueError(f"reader source path is not a file: {path}")
    return path


def _find_nnunet_package_dir(path: Path) -> Path:
    for parent in (path.parent, *path.parents):
        if parent.name == "nnunetv2":
            return parent
    spec = importlib.util.find_spec("nnunetv2")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("nnunetv2 package source could not be resolved")
    package_dir = Path(spec.origin).parent
    if package_dir.name != "nnunetv2":
        raise ValueError(f"unexpected nnunetv2 package source path: {package_dir}")
    return package_dir


class TemporarySysPath:
    """Context manager that puts ``path`` first on ``sys.path`` while it is open.

    The path is removed on exit only if it was not already on ``sys.path``.
    """

    def __init__(self, path: Path) -> None:
        self.path = str(Path(path))
        self.added = False

    def __enter__(self):
        if self.path not in sys.path:
            sys.path.insert(0, self.path)
            self.added = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.added:
            try:
                sys.path.remove(self.path)
            except ValueError:
                pass


def _validate_worker_mode_arguments(args: argparse.Namespace, *, batch_mode: bool) -> None:
    """Refuse a mix of single-case and batch arguments before any heavy work."""

    single_args = {
        "--input-image": args.input_image,
        "--output-labels": args.output_labels,
        "--pixel-size-um": args.pixel_size_um,
    }
    batch_args = {
        "--input-dir": args.input_dir,
        "--output-dir": args.output_dir,
    }
    if batch_mode:
        present_single = [name for name, value in single_args.items() if value is not None]
        if present_single:
            raise ValueError(
                "nnU-Net batch mode (--batch-manifest) does not accept "
                f"single-case arguments {sorted(present_single)}"
            )
        missing_batch = [name for name, value in batch_args.items() if value is None]
        if missing_batch:
            raise ValueError(
                f"nnU-Net batch mode requires {sorted(missing_batch)}"
            )
        return
    missing_single = [name for name, value in single_args.items() if value is None]
    if missing_single:
        raise ValueError(
            f"nnU-Net single-case mode requires {sorted(missing_single)}"
        )
    present_batch = [name for name, value in batch_args.items() if value is not None]
    if present_batch:
        raise ValueError(
            "nnU-Net single-case mode does not accept batch arguments "
            f"{sorted(present_batch)}; pass --batch-manifest to use batch mode"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the worker from its command line and return its exit code.

    ``--batch-manifest`` selects batch mode, which needs ``--input-dir`` and
    ``--output-dir``; otherwise single-case mode needs ``--input-image``,
    ``--output-labels`` and ``--pixel-size-um``. Mixing the two is refused.
    The exit codes are listed in the module docstring.
    """
    parser = argparse.ArgumentParser()
    # Single-case mode: one input image to one output label image.
    parser.add_argument("--input-image")
    parser.add_argument("--output-labels")
    parser.add_argument("--pixel-size-um", type=float)
    # Batch mode: a folder of inputs described by a manifest, predicted with one
    # model load; per-case pixel sizes come from the manifest.
    parser.add_argument("--batch-manifest")
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    # Shared arguments.
    parser.add_argument("--runtime-metadata", required=True)
    parser.add_argument("--nnunet-results-dir", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--nnunet-configuration", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--trainer-name", required=True)
    parser.add_argument("--plans-identifier", required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--input-file-ending", required=True)
    parser.add_argument("--nnunet-executable", default="nnUNetv2_predict")
    parser.add_argument("--nnunet-executable-sha256", required=True)
    parser.add_argument("--nnunet-package-version", required=True)
    parser.add_argument("--nnunet-source-root", required=True)
    parser.add_argument("--nnunet-source-tree-sha256", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-processes-preprocessing", required=True, type=int)
    parser.add_argument(
        "--num-processes-segmentation-export",
        required=True,
        type=int,
    )
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--disable-progress-bar", action="store_true")
    parser.add_argument("--cuda-visible-devices")
    parser.add_argument("--extra-pythonpath", action="append", default=[])
    args = parser.parse_args(argv)
    batch_mode = args.batch_manifest is not None
    try:
        _validate_worker_mode_arguments(args, batch_mode=batch_mode)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INVALID_OUTPUT
    if (exit_code := _apply_worker_containment_or_exit(device=args.device)) is not None:
        return exit_code

    try:
        if batch_mode:
            run_nnunet_worker_batch(
                batch_manifest_path=args.batch_manifest,
                input_images_dir=args.input_dir,
                output_labels_dir=args.output_dir,
                runtime_metadata_path=args.runtime_metadata,
                nnunet_results_dir=args.nnunet_results_dir,
                dataset_id=args.dataset_id,
                nnunet_configuration=args.nnunet_configuration,
                fold=args.fold,
                trainer_name=args.trainer_name,
                plans_identifier=args.plans_identifier,
                checkpoint_name=args.checkpoint_name,
                input_file_ending=args.input_file_ending,
                nnunet_executable=args.nnunet_executable,
                nnunet_executable_sha256=args.nnunet_executable_sha256,
                nnunet_package_version=args.nnunet_package_version,
                nnunet_source_root=args.nnunet_source_root,
                nnunet_source_tree_sha256=args.nnunet_source_tree_sha256,
                device=args.device,
                num_processes_preprocessing=args.num_processes_preprocessing,
                num_processes_segmentation_export=(
                    args.num_processes_segmentation_export
                ),
                disable_tta=args.disable_tta,
                disable_progress_bar=args.disable_progress_bar,
                cuda_visible_devices=args.cuda_visible_devices,
                extra_pythonpath=tuple(args.extra_pythonpath),
            )
        else:
            run_nnunet_worker(
                input_image_path=args.input_image,
                output_labels_path=args.output_labels,
                runtime_metadata_path=args.runtime_metadata,
                nnunet_results_dir=args.nnunet_results_dir,
                dataset_id=args.dataset_id,
                nnunet_configuration=args.nnunet_configuration,
                fold=args.fold,
                trainer_name=args.trainer_name,
                plans_identifier=args.plans_identifier,
                checkpoint_name=args.checkpoint_name,
                input_file_ending=args.input_file_ending,
                pixel_size_um=args.pixel_size_um,
                nnunet_executable=args.nnunet_executable,
                nnunet_executable_sha256=args.nnunet_executable_sha256,
                nnunet_package_version=args.nnunet_package_version,
                nnunet_source_root=args.nnunet_source_root,
                nnunet_source_tree_sha256=args.nnunet_source_tree_sha256,
                device=args.device,
                num_processes_preprocessing=args.num_processes_preprocessing,
                num_processes_segmentation_export=(
                    args.num_processes_segmentation_export
                ),
                disable_tta=args.disable_tta,
                disable_progress_bar=args.disable_progress_bar,
                cuda_visible_devices=args.cuda_visible_devices,
                extra_pythonpath=tuple(args.extra_pythonpath),
            )
    except ModuleNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MISSING_NNUNET
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INVALID_OUTPUT
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return EXIT_OK


def _apply_worker_containment_or_exit(*, device: str) -> int | None:
    from ciliascope.runtime.runtime_safety import admit_supervised_worker

    refusal = admit_supervised_worker(surface="nnU-Net worker", device_label=device)
    if refusal is None:
        return None
    print(refusal, file=sys.stderr)
    return EXIT_RUNTIME_FAILURE


def _require_supervised_worker_context(*, device: str) -> None:
    from ciliascope.runtime.runtime_safety import (
        require_supervised_worker_context,
    )

    require_supervised_worker_context(surface="nnU-Net worker", device_label=device)


if __name__ == "__main__":
    raise SystemExit(main())
