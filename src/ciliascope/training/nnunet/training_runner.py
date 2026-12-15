"""Train an nnU-Net v2 model from CiliaSCOPE sample packages, end to end.

:func:`run_nnunet_training_worker` exports the packages a ``SplitManifest``
names as an nnU-Net raw dataset, plans and preprocesses it (or reuses a
trained model's plans), writes the split as nnU-Net's ``splits_final.json``,
runs ``nnUNetv2_train`` in supervised child processes, and records every
executable, digest, argument and path in a YAML runtime-metadata file.
:func:`main` is its command-line wrapper, for a Python parent that starts the
runner as a child process. It is the training-side counterpart of
:mod:`ciliascope.inference.runners.nnunet_predict_worker`, which drives
``nnUNetv2_predict``.

Notes
-----
The stages, in order:

1. :mod:`ciliascope.training.nnunet.dataset_export` writes the trained folds'
   cases into ``$nnUNet_raw/<DatasetID>/``.
2. ``nnUNetv2_plan_and_preprocess`` derives the architecture (encoder stages,
   per-axis kernels, per-axis strides, patch size, batch size) from the
   dataset fingerprint and writes per-case arrays into
   ``$nnUNet_preprocessed/<DatasetID>/``. A fine-tune on transferred plans
   instead extracts the fingerprint, registers the base model's plans with
   nnU-Net's plans transfer, and runs ``nnUNetv2_preprocess``.
3. The split is written to
   ``$nnUNet_preprocessed/<DatasetID>/splits_final.json`` so nnU-Net's
   trainer reads CiliaSCOPE's batch-aware splits instead of its own seeded
   5-fold default (not for fold ``all``, which reads no split).
4. ``nnUNetv2_train`` trains the requested fold, writing checkpoints under
   ``$nnUNet_results/<DatasetID>/<trainer>__<plans>__<configuration>/fold_<fold>/``.

nnU-Net copies only its own ``dataset.json`` into the trained model folder;
the runner copies the raw dataset's ``derived_channels.yaml`` (which derived
plane each ``noNorm`` channel is) in beside it, so a trained model folder
carries its own channel identity.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ciliascope.hashing import sha256_of_file, sha256_of_text_file
from ciliascope.io.atomic import atomic_write_bytes, atomic_write_text
from ciliascope.contracts.sample_catalog import DatasetManifest
from ciliascope.contracts.training_datasets import SplitManifest
from ciliascope.contracts.training_job import RECORDED_BEFORE_IMAGE_KEYS
from ciliascope.runtime.cpu_containment import CPU_CONTAINMENT_ENV_VAR
from ciliascope.code_identity import compute_source_tree_sha256
from ciliascope.io.formats.nnunet_derived_channels import (
    DERIVED_CHANNELS_RECORD_NAME,
    dataset_json_channel_names,
    derived_channels_beside,
)
from ciliascope.io.formats.nnunet_json import dump_nnunet_splits_final_json
from ciliascope.runtime.runtime_safety import device_requires_cpu_containment
from ciliascope.runtime.process import run_supervised_process
from ciliascope.runtime.results import SupervisedInferenceError
from ciliascope.runtime.nnunet_subprocess import (
    compose_nnunet_environment,
    resolve_executable_metadata,
    validate_device,
    validate_positive_int,
    validate_required_text,
    validate_sha256,
)
from ciliascope.io.formats.prior_planes import DerivedInputPlane
from ciliascope.training.nnunet.dataset_export import (
    NnUnetCaseExport,
    NnUnetDatasetExport,
    export_split_to_nnunet_dataset,
    held_out_case_ids,
    read_markers_by_case,
    training_universe_sample_ids,
    write_markers_by_case,
)
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.training.nnunet.aux_source_store import AUX_SOURCE_STORE_DIRNAME
from ciliascope.training.nnunet.trainers.settings_record import (
    SOURCE_ENVIRONMENT,
    TRAINER_SETTINGS_RECORD_NAME,
    read_trainer_settings_record,
)
from ciliascope.training.nnunet.trainer_discovery import (
    SEEDED_BASE_TRAINER,
    require_seeded_training_trainer,
)

EXIT_OK = 0
EXIT_MISSING_NNUNET = 41
EXIT_INVALID_OUTPUT = 42
EXIT_RUNTIME_FAILURE = 43
# A stopped run whose export or preprocessed data no longer match the request
# (ContinuationExportChanged); the run is left as it stopped.
EXIT_CONTINUATION_REFUSED = 44

DEFAULT_TRAINER_NAME = SEEDED_BASE_TRAINER
DEFAULT_PLANS_IDENTIFIER = "nnUNetPlans"
DEFAULT_CONFIGURATION = "2d"
DEFAULT_PLAN_AND_PREPROCESS_EXECUTABLE = "nnUNetv2_plan_and_preprocess"
DEFAULT_TRAIN_EXECUTABLE = "nnUNetv2_train"
DEFAULT_EXTRACT_FINGERPRINT_EXECUTABLE = "nnUNetv2_extract_fingerprint"
DEFAULT_PREPROCESS_EXECUTABLE = "nnUNetv2_preprocess"
# nnU-Net's fold name for training a fixed schedule on every case, with no
# validation fold and so no checkpoint selection.
ALL_FOLDS = "all"
DATASET_EXPORT_RECORD_NAME = "dataset_export.yaml"
# The SHA-256 of every preprocessed file a run trains from, written beside the
# export record once planning and preprocessing are done and before the first
# epoch; a continued run is checked against it.
PREPROCESSED_RECORD_NAME = "preprocessed_dataset.yaml"
# Where a continuing run exports its request to compare with the stopped
# run's export, beside the run's runtime metadata.
CONTINUATION_SCRATCH_PREFIX = ".continuation-export-"
# glibc serves an allocation above its mmap threshold from a fresh mapping it
# returns to the system on free, and anything smaller from the heap. The
# threshold starts at 128 KiB and, by default, rises to the size of any mapped
# block that is freed, so after a few batches the multi-head loader's
# whole-case arrays (about 20 MB each) come from the heap, and, freed in a
# different order than allocated, leave holes the heap keeps. Measured with the
# default: twelve loader workers on an RTX 2080 Ti grew from 12 to 22 GiB over
# 40 epochs while their in-use heap stayed flat, and 500-epoch trainings hit a
# 32 GB memory limit after 174 to 361 epochs. A fixed threshold turns off the
# dynamic rise; measured at 1 MiB, eight training workers grew 0.35 GiB over 40
# epochs against 4.6 GiB over 20 with the default, for loader batches about
# 10 % slower. glibc reads the variable when the child starts, and the loader
# workers forked from it inherit the setting. It changes where memory comes
# from, never what is computed.
GLIBC_MMAP_THRESHOLD_ENV = "MALLOC_MMAP_THRESHOLD_"
GLIBC_MMAP_THRESHOLD_BYTES = 1024 * 1024
# The child that applies nnU-Net's own plans transfer. It runs in the training
# environment, whose nnUNet_preprocessed names the run's private root.
_MOVE_PLANS_PROGRAM = (
    "import sys\n"
    "from nnunetv2.experiment_planning.plans_for_pretraining.move_plans_between_datasets "
    "import move_plans_between_datasets\n"
    "move_plans_between_datasets(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])\n"
)
DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS = 7200.0
# The largest value the interpreter accepts for PYTHONHASHSEED, and the
# largest the trainer accepts as its training seed.
MAX_HASH_SEED = 4_294_967_295
# The variable the CiliaSCOPE nnU-Net trainers read their training seed from.
TRAINING_SEED_ENV = "CILIASCOPE_TRAINING_SEED"
# Runtime metadata of this version records the run seed and the environment
# values the nnU-Net subprocesses received it through; a record without a
# schema_version carries neither.
RUNTIME_METADATA_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class TransferredPlans:
    """A trained model's plans, reused so a fine-tune keeps its network layout and spacing.

    Attributes
    ----------
    base_model_folder : Path
        The trained ``<dataset>/<trainer>__<plans>__<config>`` folder (a model
        pack carries one); its ``plans.json`` and ``dataset.json`` are the
        plans and the input contract the run inherits.
    target_plans_identifier : str
        The plans identifier under which the plans are registered for the
        run's dataset; the run's ``plans_identifier`` must equal it.
    """

    base_model_folder: Path
    target_plans_identifier: str

    @property
    def base_dataset_name(self) -> str:
        """The base model's dataset name: the name of the model folder's parent."""
        return self.base_model_folder.parent.name

    @property
    def base_plans_identifier(self) -> str:
        """The ``<plans>`` part of the model folder's name.

        Raises
        ------
        ValueError
            When the folder name is not three non-empty parts joined by
            ``__``.
        """
        parts = self.base_model_folder.name.split("__")
        if len(parts) != 3 or not all(parts):
            raise ValueError(
                "base model folder must be named '<trainer>__<plans>__<config>', "
                f"got {self.base_model_folder.name!r}"
            )
        return parts[1]


@dataclass(frozen=True)
class NnUnetTrainingResult:
    """Provenance for one end-to-end nnU-Net training run.

    Attributes
    ----------
    dataset_export : NnUnetDatasetExport
        The raw dataset the run trained from.
    splits_final_path : Path | None
        The ``splits_final.json`` nnU-Net read; ``None`` for fold ``all``,
        which trains every case and reads no split.
    splits_final_sha256 : str | None
        Text digest of ``splits_final.json`` (CRLF and lone CR read as LF);
        ``None`` for fold ``all``.
    plans_path : Path
        ``plans.json`` in the model folder.
    plans_sha256 : str
        sha256 of its bytes as nnU-Net wrote them.
    final_dataset_json_path : Path
        ``dataset.json`` in the model folder.
    final_dataset_json_sha256 : str
        sha256 of its bytes as nnU-Net wrote them.
    checkpoint_path : Path
        The checkpoint named by ``checkpoint_filename`` in the fold folder.
    checkpoint_sha256 : str
        sha256 of the checkpoint's bytes.
    runtime_metadata_path : Path
        The YAML runtime-metadata file written for the run.
    final_derived_channels_path : Path | None
        The record of the derived ``noNorm`` channels copied into the model
        folder; ``None`` for a model with no derived input plane.
    final_derived_channels_sha256 : str | None
        sha256 of that record's bytes there; ``None`` likewise.
    """

    dataset_export: NnUnetDatasetExport
    splits_final_path: Path | None
    splits_final_sha256: str | None
    plans_path: Path
    plans_sha256: str
    final_dataset_json_path: Path
    final_dataset_json_sha256: str
    checkpoint_path: Path
    checkpoint_sha256: str
    runtime_metadata_path: Path
    final_derived_channels_path: Path | None = None
    final_derived_channels_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_export": self.dataset_export.to_dict(),
            "splits_final_path": (
                None if self.splits_final_path is None else str(self.splits_final_path)
            ),
            "splits_final_sha256": self.splits_final_sha256,
            "plans_path": str(self.plans_path),
            "plans_sha256": self.plans_sha256,
            "final_dataset_json_path": str(self.final_dataset_json_path),
            "final_dataset_json_sha256": self.final_dataset_json_sha256,
            "final_derived_channels_path": (
                None
                if self.final_derived_channels_path is None
                else str(self.final_derived_channels_path)
            ),
            "final_derived_channels_sha256": self.final_derived_channels_sha256,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "runtime_metadata_path": str(self.runtime_metadata_path),
        }


def build_plan_argv(
    *,
    executable: str,
    dataset_id_numeric: str,
    configuration: str,
    num_processes_preprocessing: int,
    planner: str | None,
) -> list[str]:
    """Assemble the ``nnUNetv2_plan_and_preprocess`` argv.

    Parameters
    ----------
    executable : str
        The resolved executable, placed first.
    dataset_id_numeric : str
        The dataset's three-digit number (``-d``).
    configuration : str
        The nnU-Net configuration to plan and preprocess (``-c``).
    num_processes_preprocessing : int
        Preprocessing processes (``-np``).
    planner : str | None
        The experiment planner. ``None`` leaves nnU-Net's default planner
        (which produces ``nnUNetPlans``); a name such as
        ``nnUNetPlannerResEncM`` is passed via ``-pl`` so the ResEnc plans
        are produced during preprocessing.

    Returns
    -------
    list[str]
        The argv, always ending in ``--verify_dataset_integrity``.
    """
    argv = [
        executable,
        "-d",
        dataset_id_numeric,
        "-c",
        configuration,
        "-np",
        str(num_processes_preprocessing),
    ]
    if planner is not None:
        argv += ["-pl", planner]
    argv.append("--verify_dataset_integrity")
    return argv


def build_extract_fingerprint_argv(
    *, executable: str, dataset_id_numeric: str, num_processes: int
) -> list[str]:
    """Build the nnU-Net fingerprint command with dataset integrity checks enabled.

    Parameters
    ----------
    executable : str
        Path to ``nnUNetv2_extract_fingerprint``.
    dataset_id_numeric : str
        Three-digit dataset number.
    num_processes : int
        Number of fingerprint extraction workers.

    Returns
    -------
    list[str]
        Command arguments including ``--verify_dataset_integrity``.
    """

    return [executable, "-d", dataset_id_numeric, "-np", str(num_processes), "--verify_dataset_integrity"]


def build_preprocess_argv(
    *,
    executable: str,
    dataset_id_numeric: str,
    plans_identifier: str,
    configuration: str,
    num_processes: int,
) -> list[str]:
    """Build the nnU-Net preprocessing command for one configuration.

    Parameters
    ----------
    executable : str
        Path to ``nnUNetv2_preprocess``.
    dataset_id_numeric : str
        Three-digit dataset number.
    plans_identifier : str
        Name of the plans file to read.
    configuration : str
        Configuration to preprocess from those plans.
    num_processes : int
        Number of preprocessing workers.

    Returns
    -------
    list[str]
        Command arguments with the plans name and configuration specified.
    """

    return [
        executable,
        "-d",
        dataset_id_numeric,
        "-plans_name",
        plans_identifier,
        "-c",
        configuration,
        "-np",
        str(num_processes),
    ]


def build_train_argv(
    *,
    executable: str,
    dataset_id_numeric: str,
    configuration: str,
    train_fold_index: int | str,
    trainer_name: str,
    plans_identifier: str,
    device: str,
    train_extra_argv: tuple[str, ...],
) -> list[str]:
    """Assemble the ``nnUNetv2_train`` argv.

    Parameters
    ----------
    executable : str
        The resolved executable, placed first.
    dataset_id_numeric : str
        The dataset's three-digit number.
    configuration : str
        The nnU-Net configuration.
    train_fold_index : int | str
        The fold number, or ``"all"``.
    trainer_name : str
        The trainer class (``-tr``).
    plans_identifier : str
        The plans file the trainer reads (``-p``); it must match the planner
        used in preprocessing, e.g. ``nnUNetResEncUNetMPlans`` after
        ``nnUNetPlannerResEncM``.
    device : str
        ``-device`` value.
    train_extra_argv : tuple[str, ...]
        Appended unchanged at the end (the runner adds ``--c`` here to
        continue a stopped run).

    Returns
    -------
    list[str]
        The argv.
    """
    return [
        executable,
        dataset_id_numeric,
        configuration,
        str(train_fold_index),
        "-tr",
        trainer_name,
        "-p",
        plans_identifier,
        "-device",
        device,
        *train_extra_argv,
    ]


def nnunet_preprocessed_root(
    nnunet_results_dir: str | Path,
    nnunet_preprocessed_dir: str | Path | None = None,
) -> Path:
    """The ``nnUNet_preprocessed`` root a training run preprocesses into.

    Anything that later reads a run's preprocessed dataset resolves it through
    this function, so it finds the directory the run actually wrote.

    Parameters
    ----------
    nnunet_results_dir : str | Path
        The run's ``nnUNet_results`` directory.
    nnunet_preprocessed_dir : str | Path | None
        A preprocessed root the caller names, for instance one shared by
        several runs on the same dataset; ``None`` places the root beside the
        results.

    Returns
    -------
    Path
        ``nnunet_preprocessed_dir`` when given, otherwise
        ``<results parent>/nnUNet_preprocessed``. The dataset itself sits
        under it as ``<root>/<DatasetID>``.
    """
    if nnunet_preprocessed_dir is not None:
        return Path(nnunet_preprocessed_dir)
    return Path(nnunet_results_dir).parent / "nnUNet_preprocessed"


def run_nnunet_training_worker(
    *,
    dataset_manifest: DatasetManifest,
    split_manifest: SplitManifest,
    fold_assignment_order: Sequence[str],
    train_fold_index: int | str,
    nnunet_dataset_id: str,
    nnunet_results_dir: str | Path,
    runtime_metadata_path: str | Path,
    nnunet_preprocessed_dir: str | Path | None = None,
    nnunet_source_root: str | Path | None = None,
    nnunet_source_tree_sha256: str,
    nnunet_package_version: str,
    seed: int,
    plan_and_preprocess_executable: str = DEFAULT_PLAN_AND_PREPROCESS_EXECUTABLE,
    plan_and_preprocess_executable_sha256: str,
    train_executable: str = DEFAULT_TRAIN_EXECUTABLE,
    train_executable_sha256: str,
    nnunet_configuration: str = DEFAULT_CONFIGURATION,
    trainer_name: str = DEFAULT_TRAINER_NAME,
    plans_identifier: str = DEFAULT_PLANS_IDENTIFIER,
    planner: str | None = None,
    require_uniform_spacing: bool = True,
    export_auxiliary_targets: bool = False,
    channel_marker_ids: tuple[str, ...] | None = None,
    checkpoint_filename: str = "checkpoint_final.pth",
    device: str = "cuda",
    num_processes_preprocessing: int = 1,
    num_processes_segmentation_export: int = 1,
    train_extra_argv: tuple[str, ...] = (),
    cuda_visible_devices: str | None = None,
    extra_pythonpath: tuple[str | Path, ...] = (),
    skip_plan_if_preprocessed: bool = False,
    subprocess_timeout_seconds: float = DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS,
    derived_input_planes: Sequence[DerivedInputPlane] = (),
    channel_marker_ids_by_case: Mapping[str, tuple[str, ...]] | None = None,
    transferred_plans: TransferredPlans | None = None,
    extract_fingerprint_executable: str = DEFAULT_EXTRACT_FINGERPRINT_EXECUTABLE,
    extract_fingerprint_executable_sha256: str | None = None,
    preprocess_executable: str = DEFAULT_PREPROCESS_EXECUTABLE,
    preprocess_executable_sha256: str | None = None,
    phase_path: str | Path | None = None,
    continue_training: bool = False,
    prepare_only: bool = False,
    activity_probe: Callable[[], float | None] | None = None,
    cancel_event: threading.Event | None = None,
    max_total_seconds: float | None = None,
) -> NnUnetTrainingResult | None:
    """Export, plan, preprocess and train one nnU-Net fold, recording every artifact.

    Must run inside a supervised training child (see :func:`main`). The
    nnU-Net commands run as supervised children with parent-owned timeout and
    process-tree cleanup; planning and preprocessing always run CPU-contained,
    training CPU-contained when ``device`` is a CPU device. The dataset export
    runs in this process for a CPU device and in a supervised, CPU-contained
    child otherwise.

    Writes, under ``nnunet_results_dir.parent``: ``nnUNet_raw/<dataset>``
    (refused if it already has content, deleted if a case is refused),
    the preprocessed root (see :func:`nnunet_preprocessed_root`), and the
    model folder under ``nnunet_results_dir``. Beside ``runtime_metadata_path``
    it writes :data:`DATASET_EXPORT_RECORD_NAME`,
    :data:`PREPROCESSED_RECORD_NAME`, the supervision logs under
    ``.ciliascope-nnunet-supervision/`` and finally the runtime metadata
    itself. A continuation deletes any ``.continuation-export-*`` scratch
    folder left beside the runtime metadata by an earlier interrupted
    comparison.

    Parameters
    ----------
    dataset_manifest : DatasetManifest
        The packages to export.
    split_manifest : SplitManifest
        The split whose assignments define the folds.
    fold_assignment_order : Sequence[str]
        Split-assignment names in the order they appear in nnU-Net's
        ``splits_final.json``; the list index of each name is its nnU-Net
        fold id. Must not repeat a name; every name must exist in the split
        (``KeyError`` otherwise). Only these folds' ``train_ids`` and
        ``selection_ids`` are exported as training cases, and only the
        trained fold's ``val_ids`` as held-out cases. Every assignment must
        have ``selection_ids``, which become nnU-Net's validation fold,
        unless the fold is ``"all"``.
    train_fold_index : int | str
        Which of those folds to train: an integer from 0 to
        ``len(fold_assignment_order) - 1``, or ``"all"``. ``"all"`` trains a
        fixed schedule on every training case of the single assignment
        ``fold_assignment_order`` must then name, with no validation fold: the
        assignment's ``train_ids`` are the cases, its ``val_ids`` are held-out
        images exported only to the test-set folders, and it must name no
        ``selection_ids``. No ``splits_final.json`` is written for it.
    nnunet_dataset_id : str
        nnU-Net dataset name, ``DatasetNNN_<name>`` with exactly three digits.
    nnunet_results_dir : str | Path
        The ``nnUNet_results`` directory; created if absent. Its parent holds
        ``nnUNet_raw``.
    runtime_metadata_path : str | Path
        Where the YAML runtime metadata is written; its directory also holds
        the export and preprocessed records and the supervision logs.
    nnunet_preprocessed_dir : str | Path | None
        The ``nnUNet_preprocessed`` root; ``None`` uses
        ``<results parent>/nnUNet_preprocessed``.
    nnunet_source_root : str | Path | None
        The folder holding the ``nnunetv2`` package the nnU-Net children
        import; ``None`` takes the folder this interpreter imports
        ``nnunetv2`` from (:func:`installed_nnunet_source_root`). Either way
        its ``nnunetv2/`` tree must hash to ``nnunet_source_tree_sha256``, and
        the runtime metadata records the folder used.
    nnunet_source_tree_sha256 : str
        Expected source-tree digest of ``nnunetv2/`` (lowercase hex).
    nnunet_package_version : str
        Expected installed ``nnunetv2`` version.
    seed : int
        Run seed, from 0 to 4294967295 (:data:`MAX_HASH_SEED`). Recorded in
        the runtime metadata and passed to every nnU-Net child as
        ``PYTHONHASHSEED`` and ``CILIASCOPE_TRAINING_SEED``; see Notes.
    plan_and_preprocess_executable : str
        ``nnUNetv2_plan_and_preprocess`` command, resolved on ``PATH``.
    plan_and_preprocess_executable_sha256 : str
        Expected sha256 of the resolved executable; resolved and checked
        even when planning is skipped.
    train_executable : str
        ``nnUNetv2_train`` command, resolved on ``PATH``.
    train_executable_sha256 : str
        Expected sha256 of the resolved executable.
    nnunet_configuration : str
        nnU-Net configuration, ``"2d"`` by default.
    trainer_name : str
        Trainer class; must be one of CiliaSCOPE's seeded trainers
        (:func:`~ciliascope.training.nnunet.trainer_discovery.require_seeded_training_trainer`).
    plans_identifier : str
        Plans the trainer reads (``-p``); names the model folder
        ``<trainer>__<plans>__<configuration>``.
    planner : str | None
        Experiment planner passed to planning (``-pl``); ``None`` uses
        nnU-Net's default. Must be ``None`` with ``transferred_plans``.
    require_uniform_spacing : bool
        Passed to the export: ``True`` requires one pixel size across cases,
        ``False`` writes each case at its own pixel size.
    export_auxiliary_targets : bool
        Passed to the export: write the per-case auxiliary-target sidecars
        the multi-head trainer reads.
    channel_marker_ids : tuple[str, ...] | None
        Passed to the export: the markers to export, in channel order;
        ``None`` exports every package channel in package order.
    checkpoint_filename : str
        The checkpoint in the fold folder whose path and digest are recorded;
        it must exist after training.
    device : str
        ``"cpu"``, ``"cuda"`` or ``"mps"``; a requested accelerator must be
        usable or the run is refused before any work.
    num_processes_preprocessing : int
        At least 1. nnU-Net's preprocessing processes, the export's worker
        count when the export runs in a child, and the hashing threads for
        the preprocessed record.
    num_processes_segmentation_export : int
        At least 1. Validated and recorded in the runtime metadata's
        environment record; no command or environment variable of the
        training run carries it.
    train_extra_argv : tuple[str, ...]
        Extra arguments appended to ``nnUNetv2_train``.
    cuda_visible_devices : str | None
        ``CUDA_VISIBLE_DEVICES`` for the nnU-Net children; ``None`` leaves the
        variable unset in their environment.
    extra_pythonpath : tuple[str | Path, ...]
        Directories appended to the nnU-Net children's ``PYTHONPATH``, after
        CiliaSCOPE's import roots and ``nnunet_source_root``.
    skip_plan_if_preprocessed : bool
        Skip planning and preprocessing when the preprocessed root already
        holds this dataset's ``dataset.json`` and plans with this
        configuration. Has no effect with ``transferred_plans`` or
        ``continue_training``.
    subprocess_timeout_seconds : float
        Silence budget for each supervised child, in seconds (default
        7200): a child with no reported progress for this long is stopped.
    derived_input_planes : Sequence[DerivedInputPlane]
        Passed to the export: computed input planes appended after the
        package channels.
    channel_marker_ids_by_case : Mapping[str, tuple[str, ...]] | None
        Passed to the export: per-case markers for the dataset channels.
    transferred_plans : TransferredPlans | None
        Reuse a trained model's plans instead of planning; see Notes.
        ``plans_identifier`` must equal its ``target_plans_identifier`` and
        ``nnunet_dataset_id`` must differ from the base model's dataset.
    extract_fingerprint_executable : str
        ``nnUNetv2_extract_fingerprint`` command; used only with
        ``transferred_plans``.
    extract_fingerprint_executable_sha256 : str | None
        Its expected sha256; required with ``transferred_plans``.
    preprocess_executable : str
        ``nnUNetv2_preprocess`` command; used only with
        ``transferred_plans``.
    preprocess_executable_sha256 : str | None
        Its expected sha256; required with ``transferred_plans``.
    phase_path : str | Path | None
        A YAML file rewritten before each stage with ``phase`` (the stage
        about to run) and ``started`` (UTC time): ``export``, ``plan``
        (planning and preprocessing for a new model; fingerprint and plans
        transfer for a fine-tune), ``preprocess`` (a fine-tune only) and
        ``train``. ``None`` writes nothing.
    continue_training : bool
        Resume a stopped run; see Notes. Cannot be combined with
        ``prepare_only``.
    prepare_only : bool
        Stop after planning and preprocessing, once the export record, the
        split and the record of the preprocessed files are written, and
        return ``None``: nothing is trained. A later run names this run's
        preprocessed root with ``nnunet_preprocessed_dir`` and
        ``skip_plan_if_preprocessed`` and trains from exactly these arrays. A
        distillation student is prepared this way, so its teacher's logits
        can be paired with its preprocessed images before it trains.
    activity_probe : Callable[[], float | None] | None
        Passed to every supervised child: returns the time of the child's
        latest observed progress, and each new report extends the silence
        budget.
    cancel_event : threading.Event | None
        Passed to every supervised child; setting it stops the child.
    max_total_seconds : float | None
        Ceiling on each supervised child's wall time, in seconds; ``None``
        sets none.

    Returns
    -------
    NnUnetTrainingResult | None
        Paths and digests of the export, split, plans, final ``dataset.json``,
        checkpoint, derived-channel record and runtime metadata; ``None`` when
        ``prepare_only``.

    Raises
    ------
    ValueError
        For an invalid argument (empty text, a malformed sha256, an unknown
        device or trainer, a non-positive count, a fold index out of range,
        repeated fold names, ``selection_ids`` on fold ``"all"``, a malformed
        dataset id, an inconsistent ``transferred_plans``); for a source tree
        or ``nnunetv2`` version that does not match; for an executable whose
        digest does not match; for training outputs that already exist on a
        new run; for any refusal of the dataset export; for a raw dataset
        whose ``derived_channels.yaml`` is missing or not the one the export
        recorded; for a base model whose channels, derived channels or labels
        differ from the run's; and, on continuation, for a finished run, a
        missing ``checkpoint_latest.pth``, export record or preprocessed data,
        or a ``splits_final.json`` that differs from the request's folds.
    ContinuationExportChanged
        On continuation, when the preprocessed files no longer match their
        record, the record is missing or unreadable, or the request now
        exports something different (a subclass of ``ValueError``); as its
        subclass :class:`ContinuationSettingsChanged`, when the trainer refuses
        because its settings differ from the stopped run's record.
    KeyError
        When a fold name or a requested sample is not in the manifests.
    ModuleNotFoundError
        When ``nnunetv2`` or ``nibabel`` is not installed, or an nnU-Net
        executable is not on ``PATH``.
    RuntimeError
        When the call is not inside a supervised training context, the
        requested accelerator is unusable, a supervised child fails or times
        out, an expected output (plans, ``dataset.json``, checkpoint, export
        result, the trainer's settings record) is missing afterwards, or the
        derived-channel record in the model folder no longer matches the
        export's.

    Notes
    -----
    **Seed.** ``seed`` reaches the nnU-Net children twice. As
    ``PYTHONHASHSEED`` it fixes the interpreter's string hashing and with it
    the iteration order of any set of names the planner and trainer build. As
    ``CILIASCOPE_TRAINING_SEED`` it seeds the trainer's weight initialisation
    and each augmentation worker's patch sampling and augmentation draws. The
    workers hand batches to the trainer in whichever order they finish them,
    and cuDNN autotuning stays on, so two runs with one seed are not
    bit-identical.

    **Transferred plans.** The run's channel names, derived channels and
    label set must equal the base model's; the dataset fingerprint is
    extracted, the base plans are registered for this dataset with nnU-Net's
    own plans transfer, and the data are preprocessed under them, so every
    image is resampled to the base model's spacing.

    **Continuation.** The export, plans and preprocessed data must already
    exist for this exact request, the fold's ``checkpoint_latest.pth`` must
    exist and ``checkpoint_filename`` must not; only training runs, with
    nnU-Net's ``--c``. Every preprocessed file the run trains from (plans,
    ``dataset.json`` and fingerprint, the per-case arrays and ground truth)
    must still hash to what :data:`PREPROCESSED_RECORD_NAME` recorded before
    the first epoch, since nnU-Net continues from those arrays rather than
    from the raw export. The request is then exported again into a scratch
    folder beside the runtime metadata, compared with the stopped run's
    export (:func:`export_difference`), and the scratch folder is deleted.
    Either difference raises :class:`ContinuationExportChanged`, because the
    rest of the schedule would train on the stopped run's data while the
    record named this request. ``splits_final.json`` is rebuilt and must be
    byte-identical to the one on disk.

    **Trainer settings.** Every trainer the runner accepts writes the
    settings it resolved, and whether each came from its environment, its
    default or its class, to ``trainer_settings.yaml`` in the fold folder when
    training starts (a continued trainer checks them against that record
    instead). The runtime metadata carries the record under
    ``trainer_settings``, its path, and under ``trainer_variables_not_read``
    the forwarded trainer variables no recorded setting was read from.

    **Derived channels.** The raw dataset must carry ``derived_channels.yaml``
    naming every channel its ``dataset.json`` declares ``noNorm``, and it must
    be the record the export wrote, or the run is refused before planning.
    Before training, that record is copied into the model folder beside the
    ``dataset.json`` nnU-Net writes there, on every path that trains (a new
    model, a fine-tune on transferred plans, a continuation), and its path and
    digest are recorded with ``dataset.json``'s.
    """
    validate_required_text(nnunet_dataset_id, "nnunet_dataset_id")
    validate_sha256(nnunet_source_tree_sha256, "nnunet_source_tree_sha256")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_HASH_SEED:
        raise ValueError(
            f"seed must be an integer from 0 to {MAX_HASH_SEED}, the range "
            f"PYTHONHASHSEED accepts; got {seed!r}"
        )
    validate_required_text(nnunet_package_version, "nnunet_package_version")
    validate_required_text(plan_and_preprocess_executable, "plan_and_preprocess_executable")
    validate_required_text(train_executable, "train_executable")
    validate_sha256(plan_and_preprocess_executable_sha256, "plan_and_preprocess_executable_sha256")
    validate_sha256(train_executable_sha256, "train_executable_sha256")
    validate_device(device)
    validate_required_text(nnunet_configuration, "nnunet_configuration")
    validate_required_text(trainer_name, "trainer_name")
    require_seeded_training_trainer(trainer_name)
    validate_required_text(plans_identifier, "plans_identifier")
    if planner is not None:
        validate_required_text(planner, "planner")
    validate_required_text(checkpoint_filename, "checkpoint_filename")
    validate_positive_int(num_processes_preprocessing, "num_processes_preprocessing")
    if prepare_only and continue_training:
        raise ValueError("a run that only prepares its data has no training to continue")
    validate_positive_int(
        num_processes_segmentation_export,
        "num_processes_segmentation_export",
    )
    if isinstance(train_fold_index, str):
        if train_fold_index != ALL_FOLDS:
            raise ValueError(
                f"train_fold_index must be a fold number or {ALL_FOLDS!r}, got {train_fold_index!r}"
            )
        if len(fold_assignment_order) != 1:
            raise ValueError(
                "fold all trains one assignment's cases; fold_assignment_order must "
                f"name exactly one, got {list(fold_assignment_order)}"
            )
    else:
        if train_fold_index < 0:
            raise ValueError("train_fold_index must be a non-negative integer")
        if train_fold_index >= len(fold_assignment_order):
            raise ValueError(
                f"train_fold_index {train_fold_index} is out of range for "
                f"{len(fold_assignment_order)} fold assignments"
            )
    if len(set(fold_assignment_order)) != len(fold_assignment_order):
        raise ValueError("fold_assignment_order must not contain duplicates")
    for assignment_name in fold_assignment_order:
        split_manifest.get_assignment(assignment_name)  # raises KeyError if absent
    if train_fold_index == ALL_FOLDS:
        selection = split_manifest.get_assignment(fold_assignment_order[0]).selection_ids
        if selection:
            raise ValueError(
                "fold all trains a fixed schedule and selects no checkpoint; the "
                f"assignment names selection_ids {list(selection)}"
            )
    if transferred_plans is not None:
        if planner is not None:
            raise ValueError("a run on transferred plans does not plan; planner must be None")
        if plans_identifier != transferred_plans.target_plans_identifier:
            raise ValueError(
                f"plans_identifier {plans_identifier!r} must be the transferred plans' "
                f"identifier {transferred_plans.target_plans_identifier!r}"
            )
        if transferred_plans.base_dataset_name == nnunet_dataset_id:
            raise ValueError(
                f"the run's dataset {nnunet_dataset_id!r} must differ from the base "
                "model's dataset, whose plans it receives"
            )
        transferred_plans.base_plans_identifier  # raises on a malformed folder name
        validate_required_text(extract_fingerprint_executable, "extract_fingerprint_executable")
        validate_required_text(preprocess_executable, "preprocess_executable")
        validate_sha256(extract_fingerprint_executable_sha256, "extract_fingerprint_executable_sha256")
        validate_sha256(preprocess_executable_sha256, "preprocess_executable_sha256")
    dataset_id_numeric = _dataset_id_numeric(nnunet_dataset_id)

    _require_nnunet_training_runtime_context(device=device)
    from ciliascope.runtime.runtime_safety import (
        require_requested_accelerator_runtime,
    )

    require_requested_accelerator_runtime(
        device,
        surface="nnU-Net training worker",
        abort_reason="aborting before uncapped training work.",
    )

    nnunet_results_dir = Path(nnunet_results_dir)
    nnunet_results_dir.mkdir(parents=True, exist_ok=True)
    runtime_metadata_path = Path(runtime_metadata_path)
    raw_dir = nnunet_results_dir.parent / "nnUNet_raw"
    preprocessed_dir = nnunet_preprocessed_root(nnunet_results_dir, nnunet_preprocessed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    plan_executable_metadata = _resolve_executable_metadata(
        plan_and_preprocess_executable,
        expected_sha256=plan_and_preprocess_executable_sha256,
    )
    train_executable_metadata = _resolve_executable_metadata(
        train_executable,
        expected_sha256=train_executable_sha256,
    )
    if transferred_plans is not None:
        extract_executable_metadata = _resolve_executable_metadata(
            extract_fingerprint_executable,
            expected_sha256=extract_fingerprint_executable_sha256,
        )
        preprocess_executable_metadata = _resolve_executable_metadata(
            preprocess_executable,
            expected_sha256=preprocess_executable_sha256,
        )
    nnunet_source_root = (installed_nnunet_source_root() if nnunet_source_root is None
                          else Path(nnunet_source_root))
    source_identity = _resolve_source_identity(
        nnunet_source_root=nnunet_source_root,
        expected_tree_sha256=nnunet_source_tree_sha256,
        expected_package_version=nnunet_package_version,
    )

    env, environment_record = build_nnunet_training_environment(
        base_env=os.environ,
        nnunet_raw=raw_dir,
        nnunet_preprocessed=preprocessed_dir,
        nnunet_results=nnunet_results_dir,
        nnunet_source_root=Path(nnunet_source_root),
        cuda_visible_devices=cuda_visible_devices,
        extra_pythonpath=tuple(Path(path) for path in extra_pythonpath),
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
    )
    env["PYTHONHASHSEED"] = str(seed)
    env[TRAINING_SEED_ENV] = str(seed)
    environment_record["PYTHONHASHSEED"] = env["PYTHONHASHSEED"]
    environment_record[TRAINING_SEED_ENV] = env[TRAINING_SEED_ENV]

    model_folder = (
        nnunet_results_dir
        / nnunet_dataset_id
        / f"{trainer_name}__{plans_identifier}__{nnunet_configuration}"
    )
    plans_path = model_folder / "plans.json"
    final_dataset_json_path = model_folder / "dataset.json"
    checkpoint_path = model_folder / f"fold_{train_fold_index}" / checkpoint_filename
    dataset_export_record_path = runtime_metadata_path.with_name(DATASET_EXPORT_RECORD_NAME)
    preprocessed_record_path = runtime_metadata_path.with_name(PREPROCESSED_RECORD_NAME)
    supervision = _Supervision(
        activity_probe=activity_probe,
        cancel_event=cancel_event,
        max_total_seconds=max_total_seconds,
    )
    if continue_training:
        _require_continuable_run(
            checkpoint_path=checkpoint_path,
            dataset_export_record_path=dataset_export_record_path,
            preprocessed_dir=preprocessed_dir,
            preprocessed_record_path=preprocessed_record_path,
            nnunet_dataset_id=nnunet_dataset_id,
            plans_identifier=plans_identifier,
            nnunet_configuration=nnunet_configuration,
            hash_workers=num_processes_preprocessing,
        )
        dataset_export = _dataset_export_from_dict(read_yaml_document(dataset_export_record_path))
        _write_phase(phase_path, "export")
        # A runner stopped during an earlier comparison leaves its scratch
        # export behind; only this runner writes under that prefix.
        for stale in runtime_metadata_path.parent.glob(f"{CONTINUATION_SCRATCH_PREFIX}*"):
            shutil.rmtree(stale, ignore_errors=True)
        with tempfile.TemporaryDirectory(
            prefix=CONTINUATION_SCRATCH_PREFIX,
            dir=runtime_metadata_path.parent,
            ignore_cleanup_errors=True,
        ) as scratch:
            requested_export = _export_dataset_for_training(
                dataset_manifest=dataset_manifest,
                split_manifest=split_manifest,
                fold_assignment_order=tuple(fold_assignment_order),
                train_fold_index=train_fold_index,
                output_root=scratch,
                dataset_id=nnunet_dataset_id,
                device=device,
                runtime_metadata_path=runtime_metadata_path,
                subprocess_timeout_seconds=subprocess_timeout_seconds,
                require_uniform_spacing=require_uniform_spacing,
                derived_input_planes=tuple(derived_input_planes),
                export_auxiliary_targets=export_auxiliary_targets,
                channel_marker_ids=channel_marker_ids,
                channel_marker_ids_by_case=channel_marker_ids_by_case,
                export_workers=num_processes_preprocessing,
                supervision=supervision,
            )
            difference = export_difference(
                dataset_export, requested_export, stored_root=raw_dir / nnunet_dataset_id
            )
        if difference is not None:
            raise ContinuationExportChanged(
                f"cannot continue training: the stopped training's export "
                f"({dataset_export_record_path}) differs from what this request "
                f"exports: {difference}"
            )
    else:
        _refuse_preexisting_training_outputs(
            plans_path,
            final_dataset_json_path,
            checkpoint_path,
        )
        _write_phase(phase_path, "export")
        dataset_export = _export_dataset_for_training(
            dataset_manifest=dataset_manifest,
            split_manifest=split_manifest,
            fold_assignment_order=tuple(fold_assignment_order),
            train_fold_index=train_fold_index,
            output_root=raw_dir,
            dataset_id=nnunet_dataset_id,
            device=device,
            runtime_metadata_path=runtime_metadata_path,
            subprocess_timeout_seconds=subprocess_timeout_seconds,
            require_uniform_spacing=require_uniform_spacing,
            derived_input_planes=tuple(derived_input_planes),
            export_auxiliary_targets=export_auxiliary_targets,
            channel_marker_ids=channel_marker_ids,
            channel_marker_ids_by_case=channel_marker_ids_by_case,
            export_workers=num_processes_preprocessing,
            supervision=supervision,
        )
        runtime_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            dataset_export_record_path,
            yaml.safe_dump(dataset_export.to_dict(), sort_keys=True),
            encoding="utf-8",
        )
    exported_case_ids = set(dataset_export.case_ids())
    raw_derived_channels_path = _require_raw_derived_channels(
        raw_dir / nnunet_dataset_id, dataset_export
    )

    supervision_log_root = runtime_metadata_path.parent / ".ciliascope-nnunet-supervision"
    plan_runner = _supervised_subprocess_runner(
        device="cpu",
        log_root=supervision_log_root,
        timeout_seconds=subprocess_timeout_seconds,
        supervision=supervision,
    )
    train_runner = _supervised_subprocess_runner(
        device=device,
        log_root=supervision_log_root,
        timeout_seconds=subprocess_timeout_seconds,
        supervision=supervision,
    )

    plan_argv: list[str] | None = None
    transfer_record: dict[str, object] | None = None
    plan_and_preprocess_skipped = continue_training
    if transferred_plans is not None:
        transfer_record = {
            "base_model_folder": str(transferred_plans.base_model_folder),
            "base_dataset_name": transferred_plans.base_dataset_name,
            "base_plans_identifier": transferred_plans.base_plans_identifier,
            "base_plans_sha256": sha256_of_file(transferred_plans.base_model_folder / "plans.json"),
            "target_plans_identifier": transferred_plans.target_plans_identifier,
        }
        if not continue_training:
            transfer_record.update(
                _transfer_plans_and_preprocess(
                    transferred_plans=transferred_plans,
                    dataset_export=dataset_export,
                    preprocessed_dir=preprocessed_dir,
                    nnunet_dataset_id=nnunet_dataset_id,
                    dataset_id_numeric=dataset_id_numeric,
                    nnunet_configuration=nnunet_configuration,
                    num_processes=num_processes_preprocessing,
                    extract_executable=extract_executable_metadata["resolved_executable"],
                    preprocess_executable=preprocess_executable_metadata["resolved_executable"],
                    runner=plan_runner,
                    env=env,
                    phase_path=phase_path,
                )
            )
    elif not continue_training:
        plan_argv = build_plan_argv(
            executable=plan_executable_metadata["resolved_executable"],
            dataset_id_numeric=dataset_id_numeric,
            configuration=nnunet_configuration,
            num_processes_preprocessing=num_processes_preprocessing,
            planner=planner,
        )
        plan_and_preprocess_skipped = (
            skip_plan_if_preprocessed
            and _preprocessed_dataset_matches_request(
                preprocessed_dir=preprocessed_dir,
                nnunet_dataset_id=nnunet_dataset_id,
                plans_identifier=plans_identifier,
                nnunet_configuration=nnunet_configuration,
            )
        )
        if not plan_and_preprocess_skipped:
            _write_phase(phase_path, "plan")
            plan_runner(plan_argv, env)

    preprocessed_dataset_folder = preprocessed_dir / nnunet_dataset_id
    preprocessed_dataset_folder.mkdir(parents=True, exist_ok=True)
    splits_final_path: Path | None = None
    splits_final_sha256: str | None = None
    if train_fold_index != ALL_FOLDS:
        splits_final_path = preprocessed_dataset_folder / "splits_final.json"
        splits_final_payload = _build_splits_final_payload(
            split_manifest=split_manifest,
            fold_assignment_order=tuple(fold_assignment_order),
            exported_case_ids=exported_case_ids,
        )
        if not continue_training:
            dump_nnunet_splits_final_json(splits_final_payload, splits_final_path)
        else:
            # The rest of the schedule must train and select on the cases the
            # stopped training did; nnU-Net reads this file again when it
            # continues.
            rebuilt = splits_final_path.with_name(f".{splits_final_path.name}.rebuilt")
            try:
                dump_nnunet_splits_final_json(splits_final_payload, rebuilt)
                unchanged = (
                    splits_final_path.is_file()
                    and rebuilt.read_bytes() == splits_final_path.read_bytes()
                )
            finally:
                rebuilt.unlink(missing_ok=True)
            if not unchanged:
                raise ValueError(
                    f"cannot continue training: {splits_final_path} is missing or "
                    "differs from the folds this request's split manifest defines"
                )
        splits_final_sha256 = sha256_of_text_file(splits_final_path)

    if prepare_only:
        atomic_write_text(
            preprocessed_record_path,
            yaml.safe_dump(
                _preprocessed_record(
                    preprocessed_dir=preprocessed_dir,
                    nnunet_dataset_id=nnunet_dataset_id,
                    plans_identifier=plans_identifier,
                    nnunet_configuration=nnunet_configuration,
                    workers=num_processes_preprocessing,
                ),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return None

    train_argv = build_train_argv(
        executable=train_executable_metadata["resolved_executable"],
        dataset_id_numeric=dataset_id_numeric,
        configuration=nnunet_configuration,
        train_fold_index=train_fold_index,
        trainer_name=trainer_name,
        plans_identifier=plans_identifier,
        device=device,
        train_extra_argv=train_extra_argv + (("--c",) if continue_training else ()),
    )
    if not continue_training:
        # What nnU-Net is about to train from, so a later continuation of this
        # run can prove it trains the rest of the schedule on the same arrays.
        atomic_write_text(
            preprocessed_record_path,
            yaml.safe_dump(
                _preprocessed_record(
                    preprocessed_dir=preprocessed_dir,
                    nnunet_dataset_id=nnunet_dataset_id,
                    plans_identifier=plans_identifier,
                    nnunet_configuration=nnunet_configuration,
                    workers=num_processes_preprocessing,
                ),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    final_derived_channels_path: Path | None = None
    if raw_derived_channels_path is not None:
        final_derived_channels_path = model_folder / DERIVED_CHANNELS_RECORD_NAME
        model_folder.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(final_derived_channels_path, raw_derived_channels_path.read_bytes())
    _write_phase(phase_path, "train")
    try:
        train_runner(train_argv, env)
    except SupervisedInferenceError as error:
        # A continued trainer whose settings differ from the stopped run's record
        # trains nothing and exits with the refusal code, its reason last on
        # standard error.
        if continue_training and error.result.exit_code == EXIT_CONTINUATION_REFUSED:
            raise ContinuationSettingsChanged(
                _last_log_line(error.result.stderr_log_path)
            ) from error
        raise

    _require_file(plans_path, "plans.json")
    _require_file(final_dataset_json_path, "dataset.json")
    _require_file(checkpoint_path, "checkpoint")
    trainer_settings_path = checkpoint_path.parent / TRAINER_SETTINGS_RECORD_NAME
    trainer_settings, trainer_variables_not_read = _trainer_settings_for_record(
        trainer_settings_path,
        trainer_name=trainer_name,
        forwarded=environment_record.get("trainer_objective_env") or {},
    )

    plans_sha256 = sha256_of_file(plans_path)
    final_dataset_json_sha256 = sha256_of_file(final_dataset_json_path)
    checkpoint_sha256 = sha256_of_file(checkpoint_path)
    final_derived_channels_sha256: str | None = None
    if final_derived_channels_path is not None:
        _require_file(final_derived_channels_path, DERIVED_CHANNELS_RECORD_NAME)
        final_derived_channels_sha256 = sha256_of_file(final_derived_channels_path)
        if sha256_of_text_file(final_derived_channels_path) != dataset_export.derived_channels_sha256:
            raise RuntimeError(
                f"{final_derived_channels_path} no longer matches the derived-channel "
                "record the dataset export recorded"
            )

    runtime_metadata = {
        "schema_version": RUNTIME_METADATA_SCHEMA_VERSION,
        "plan_and_preprocess_executable": plan_and_preprocess_executable,
        "resolved_plan_and_preprocess_executable": plan_executable_metadata[
            "resolved_executable"
        ],
        "resolved_plan_and_preprocess_executable_sha256": plan_executable_metadata[
            "resolved_executable_sha256"
        ],
        "train_executable": train_executable,
        "resolved_train_executable": train_executable_metadata["resolved_executable"],
        "resolved_train_executable_sha256": train_executable_metadata[
            "resolved_executable_sha256"
        ],
        **source_identity,
        "environment": environment_record,
        "plan_and_preprocess_argv": (
            None if plan_argv is None else [str(item) for item in plan_argv]
        ),
        "plan_and_preprocess_skipped": bool(plan_and_preprocess_skipped),
        "transferred_plans": transfer_record,
        "continued_training": bool(continue_training),
        "train_argv": [str(item) for item in train_argv],
        "nnunet_raw_dir": str(raw_dir),
        "nnunet_preprocessed_dir": str(preprocessed_dir),
        "nnunet_results_dir": str(nnunet_results_dir),
        "nnunet_dataset_id": nnunet_dataset_id,
        "nnunet_configuration": nnunet_configuration,
        "trainer_name": trainer_name,
        "plans_identifier": plans_identifier,
        "planner": planner,
        "derived_input_planes": [
            {"marker_id": plane.marker_id, "prior_dir": str(plane.prior_dir)}
            for plane in derived_input_planes
        ]
        or None,
        "require_uniform_spacing": require_uniform_spacing,
        "channel_marker_ids": list(channel_marker_ids) if channel_marker_ids else None,
        "checkpoint_filename": checkpoint_filename,
        "device": device,
        "train_fold_index": (
            train_fold_index if train_fold_index == ALL_FOLDS else int(train_fold_index)
        ),
        "seed": seed,
        "fold_assignment_order": list(fold_assignment_order),
        "dataset_export": dataset_export.to_dict(),
        "splits_final_path": None if splits_final_path is None else str(splits_final_path),
        "splits_final_sha256": splits_final_sha256,
        "plans_path": str(plans_path),
        "plans_sha256": plans_sha256,
        "final_dataset_json_path": str(final_dataset_json_path),
        "final_dataset_json_sha256": final_dataset_json_sha256,
        "final_derived_channels_path": (
            None if final_derived_channels_path is None else str(final_derived_channels_path)
        ),
        "final_derived_channels_sha256": final_derived_channels_sha256,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "model_folder": str(model_folder),
        "trainer_settings_path": str(trainer_settings_path),
        "trainer_settings": trainer_settings,
        "trainer_variables_not_read": trainer_variables_not_read,
    }
    runtime_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        runtime_metadata_path,
        yaml.safe_dump(runtime_metadata, sort_keys=True),
        encoding="utf-8",
    )

    return NnUnetTrainingResult(
        dataset_export=dataset_export,
        splits_final_path=splits_final_path,
        splits_final_sha256=splits_final_sha256,
        plans_path=plans_path,
        plans_sha256=plans_sha256,
        final_dataset_json_path=final_dataset_json_path,
        final_dataset_json_sha256=final_dataset_json_sha256,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        runtime_metadata_path=runtime_metadata_path,
        final_derived_channels_path=final_derived_channels_path,
        final_derived_channels_sha256=final_derived_channels_sha256,
    )


def _require_raw_derived_channels(
    raw_dataset_folder: Path, dataset_export: NnUnetDatasetExport
) -> Path | None:
    """The raw dataset's derived-channel record, refusing a missing or changed one.

    nnU-Net would train on a ``noNorm`` channel whatever it holds; without the
    record nothing could later say which derived plane the trained model
    expects there, so such a dataset is not trained. The record must also be
    the one the export recorded: a continuing run reads the raw folder as it
    is now, and a record edited since the stop would otherwise be copied into
    the model folder as an identity the network never trained on.
    """

    dataset_json_path = raw_dataset_folder / "dataset.json"
    try:
        channels = derived_channels_beside(dataset_json_path)
    except ValueError as error:
        raise ValueError(f"refusing to train on {raw_dataset_folder}: {error}") from error
    record_path = dataset_json_path.with_name(DERIVED_CHANNELS_RECORD_NAME)
    recorded_sha256 = sha256_of_text_file(record_path) if channels else None
    if recorded_sha256 != dataset_export.derived_channels_sha256:
        raise ValueError(
            f"refusing to train on {raw_dataset_folder}: its {DERIVED_CHANNELS_RECORD_NAME} "
            f"(digest {recorded_sha256}) is not the one the dataset export recorded "
            f"(digest {dataset_export.derived_channels_sha256})"
        )
    return record_path if channels else None


def _export_dataset_for_training(
    *,
    dataset_manifest: DatasetManifest,
    split_manifest: SplitManifest,
    fold_assignment_order: tuple[str, ...],
    train_fold_index: int,
    output_root: str | Path,
    dataset_id: str,
    device: str,
    runtime_metadata_path: Path,
    subprocess_timeout_seconds: float = DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS,
    require_uniform_spacing: bool = True,
    derived_input_planes: Sequence[DerivedInputPlane] = (),
    export_auxiliary_targets: bool = False,
    channel_marker_ids: tuple[str, ...] | None = None,
    channel_marker_ids_by_case: Mapping[str, tuple[str, ...]] | None = None,
    export_workers: int = 1,
    supervision: _Supervision | None = None,
) -> NnUnetDatasetExport:
    # Materialize only the trained folds' training universe (train_ids plus the
    # confound-free selection_ids) as training cases. The held-out val_ids stay
    # out of imagesTr, so nnU-Net never fits its normalization fingerprint on
    # evaluation images; they are written under the test-set folders instead,
    # where only the whole-image auxiliary scoring reads them.
    sample_ids = training_universe_sample_ids(split_manifest, fold_assignment_order)
    # Only the trained fold's held-out images are staged for scoring; another
    # fold's held-out image may be this fold's training case.
    fold_position = 0 if train_fold_index == ALL_FOLDS else int(train_fold_index)
    held_out_ids = held_out_case_ids(
        split_manifest, (fold_assignment_order[fold_position],)
    )
    if device_requires_cpu_containment(device):
        return export_split_to_nnunet_dataset(
            dataset_manifest=dataset_manifest,
            split_manifest=split_manifest,
            output_root=output_root,
            dataset_id=dataset_id,
            sample_ids=sample_ids,
            channel_marker_ids=channel_marker_ids,
            require_uniform_spacing=require_uniform_spacing,
            derived_input_planes=tuple(derived_input_planes),
            export_auxiliary_targets=export_auxiliary_targets,
            held_out_case_ids=held_out_ids,
            channel_marker_ids_by_case=channel_marker_ids_by_case,
        )
    return _run_supervised_dataset_export(
        dataset_manifest=dataset_manifest,
        split_manifest=split_manifest,
        fold_assignment_order=fold_assignment_order,
        output_root=output_root,
        dataset_id=dataset_id,
        runtime_metadata_path=runtime_metadata_path,
        subprocess_timeout_seconds=subprocess_timeout_seconds,
        require_uniform_spacing=require_uniform_spacing,
        derived_input_planes=tuple(derived_input_planes),
        export_auxiliary_targets=export_auxiliary_targets,
        channel_marker_ids=channel_marker_ids,
        held_out_ids=held_out_ids,
        export_workers=export_workers,
        channel_marker_ids_by_case=channel_marker_ids_by_case,
        supervision=supervision,
    )


def _run_supervised_dataset_export(
    *,
    dataset_manifest: DatasetManifest,
    split_manifest: SplitManifest,
    fold_assignment_order: tuple[str, ...],
    output_root: str | Path,
    dataset_id: str,
    runtime_metadata_path: Path,
    subprocess_timeout_seconds: float = DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS,
    require_uniform_spacing: bool = True,
    derived_input_planes: Sequence[DerivedInputPlane] = (),
    export_auxiliary_targets: bool = False,
    channel_marker_ids: tuple[str, ...] | None = None,
    held_out_ids: tuple[str, ...] = (),
    export_workers: int = 1,
    channel_marker_ids_by_case: Mapping[str, tuple[str, ...]] | None = None,
    supervision: _Supervision | None = None,
) -> NnUnetDatasetExport:
    log_root = runtime_metadata_path.parent / ".ciliascope-nnunet-supervision"
    log_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="nnunet-dataset-export-",
        dir=log_root,
    ) as temp_dir:
        temp_root = Path(temp_dir)
        dataset_manifest_path = temp_root / "dataset.yaml"
        split_manifest_path = temp_root / "splits.yaml"
        result_path = temp_root / "dataset_export.yaml"
        markers_path = temp_root / "markers_by_case.yaml"
        dataset_manifest.write_yaml(dataset_manifest_path)
        split_manifest.write_yaml(split_manifest_path)
        if channel_marker_ids_by_case is not None:
            write_markers_by_case(markers_path, channel_marker_ids_by_case)
        env = _child_env_with_current_source_root(os.environ.copy())
        env[CPU_CONTAINMENT_ENV_VAR] = "desktop_friendly"
        run_supervised_process(
            [
                sys.executable,
                "-m",
                "ciliascope.training.nnunet.dataset_export_worker",
                "--dataset-manifest",
                str(dataset_manifest_path),
                "--split-manifest",
                str(split_manifest_path),
                "--output-root",
                str(output_root),
                "--dataset-id",
                dataset_id,
                "--result-yaml",
                str(result_path),
                "--num-workers",
                str(int(export_workers)),
                *(() if require_uniform_spacing else ("--allow-mixed-spacing",)),
                *(("--export-auxiliary-targets",) if export_auxiliary_targets else ()),
                *[
                    arg
                    for marker_id in (channel_marker_ids or ())
                    for arg in ("--channel-marker-id", marker_id)
                ],
                *(
                    ("--channel-markers-by-case", str(markers_path))
                    if channel_marker_ids_by_case is not None
                    else ()
                ),
                *[
                    arg
                    for name in fold_assignment_order
                    for arg in ("--fold-assignment", name)
                ],
                *[
                    arg
                    for case_id in held_out_ids
                    for arg in ("--held-out-case-id", case_id)
                ],
                *[
                    arg
                    for plane in derived_input_planes
                    for arg in (
                        "--derived-plane",
                        f"{plane.marker_id}={plane.prior_dir}",
                    )
                ],
            ],
            timeout_seconds=float(subprocess_timeout_seconds),
            log_root=log_root,
            run_name="nnunet-dataset-export",
            env=env,
            extra_summary_fields={
                "nnunet_dataset_id": dataset_id,
                "nnunet_training_stage": "dataset_export",
            },
            **(supervision or _Supervision()).kwargs(),
        )
        if not result_path.is_file():
            raise RuntimeError(
                f"nnU-Net dataset export did not produce expected result YAML at {result_path}"
            )
        payload = read_yaml_document(result_path)
    return _dataset_export_from_dict(payload)


def _case_export_from_dict(case: Mapping[str, object]) -> NnUnetCaseExport:
    if "case_id" not in case:
        # Only the export record a stopped run kept from before cases were
        # named by the key of their image lacks it; a fresh export always
        # names its cases. The run is refused rather than continued on cases
        # matched by sample id.
        raise ContinuationExportChanged(f"cannot continue training: {RECORDED_BEFORE_IMAGE_KEYS}")
    aux_sidecar_sha256 = case.get("aux_sidecar_sha256")
    return NnUnetCaseExport(
        sample_id=str(case["sample_id"]),
        case_id=str(case["case_id"]),
        source_mask_schema=str(case["source_mask_schema"]),
        image_paths=tuple(Path(path) for path in list(case["image_paths"])),
        image_sha256s=tuple(str(value) for value in list(case["image_sha256s"])),
        label_path=Path(str(case["label_path"])),
        label_sha256=str(case["label_sha256"]),
        marker_ids=tuple(str(value) for value in list(case.get("marker_ids", []))),
        plane_sha256s=tuple(str(value) for value in list(case.get("plane_sha256s", []))),
        aux_sidecar_sha256=None if aux_sidecar_sha256 is None else str(aux_sidecar_sha256),
    )


def _dataset_export_from_dict(payload: object) -> NnUnetDatasetExport:
    if not isinstance(payload, dict):
        raise TypeError("nnU-Net dataset export result must be a YAML mapping")
    return NnUnetDatasetExport(
        dataset_id=str(payload["dataset_id"]),
        dataset_root=Path(str(payload["dataset_root"])),
        dataset_json_path=Path(str(payload["dataset_json_path"])),
        dataset_json_sha256=str(payload["dataset_json_sha256"]),
        channel_names=tuple(str(value) for value in list(payload["channel_names"])),
        foreground_class_name=str(payload["foreground_class_name"]),
        pixel_size_um=(
            None
            if payload.get("pixel_size_um") is None
            else float(payload["pixel_size_um"])
        ),
        cases=tuple(_case_export_from_dict(case) for case in list(payload["cases"])),
        case_pixel_sizes=tuple(
            float(value) for value in list(payload.get("case_pixel_sizes", []))
        ),
        held_out_cases=tuple(
            _case_export_from_dict(case) for case in list(payload.get("held_out_cases", []))
        ),
        derived_channels_path=(
            None
            if payload.get("derived_channels_path") is None
            else Path(str(payload["derived_channels_path"]))
        ),
        derived_channels_sha256=(
            None
            if payload.get("derived_channels_sha256") is None
            else str(payload["derived_channels_sha256"])
        ),
    )


def build_nnunet_training_environment(
    *,
    base_env: Mapping[str, str],
    nnunet_raw: Path,
    nnunet_preprocessed: Path,
    nnunet_results: Path,
    nnunet_source_root: Path,
    cuda_visible_devices: str | None,
    extra_pythonpath: tuple[Path, ...] = (),
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
) -> tuple[dict[str, str], dict[str, object]]:
    """Compose the explicit subprocess environment plus its provenance record.

    The training path mounts a persistent ``nnUNet_preprocessed`` directory
    (planning, preprocessing and training all read it) and otherwise
    delegates to
    :func:`~ciliascope.runtime.nnunet_subprocess.compose_nnunet_environment`
    so the inference and training environments cannot drift.

    Parameters
    ----------
    base_env : Mapping[str, str]
        The parent environment; only the variables the shared composer
        preserves survive.
    nnunet_raw, nnunet_preprocessed, nnunet_results : Path
        The three nnU-Net directories, set as ``nnUNet_raw``,
        ``nnUNet_preprocessed`` and ``nnUNet_results``.
    nnunet_source_root : Path
        Folder holding ``nnunetv2``, placed on ``PYTHONPATH``.
    cuda_visible_devices : str | None
        Value for ``CUDA_VISIBLE_DEVICES``; ``None`` leaves it unset.
    extra_pythonpath : tuple[Path, ...]
        Directories appended to ``PYTHONPATH``.
    num_processes_preprocessing, num_processes_segmentation_export : int
        Validated as non-negative and recorded.

    Returns
    -------
    tuple[dict[str, str], dict[str, object]]
        The child environment and its provenance record. On Linux both also
        carry a fixed glibc mmap threshold (:data:`GLIBC_MMAP_THRESHOLD_BYTES`,
        as ``MALLOC_MMAP_THRESHOLD_`` and ``glibc_mmap_threshold_bytes``); see
        the constant for why.

    Raises
    ------
    ValueError
        When a process count is negative or not an integer.
    """
    env, record = compose_nnunet_environment(
        base_env=base_env,
        nnunet_raw=nnunet_raw,
        nnunet_preprocessed=nnunet_preprocessed,
        nnunet_results=nnunet_results,
        nnunet_source_root=nnunet_source_root,
        cuda_visible_devices=cuda_visible_devices,
        extra_pythonpath=extra_pythonpath,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
    )
    if sys.platform.startswith("linux"):
        env[GLIBC_MMAP_THRESHOLD_ENV] = str(GLIBC_MMAP_THRESHOLD_BYTES)
        record["glibc_mmap_threshold_bytes"] = GLIBC_MMAP_THRESHOLD_BYTES
    return env, record


def _require_nnunet_training_runtime_context(*, device: str) -> None:
    from ciliascope.runtime.runtime_safety import require_supervised_runtime_context

    validate_device(device)
    require_supervised_runtime_context(
        "nnU-Net training worker",
        cpu_containment_required=device_requires_cpu_containment(device),
    )


def _mark_nnunet_training_child_context(*, device: str) -> None:
    from ciliascope.runtime.child_process_worker import apply_containment_from_env
    from ciliascope.runtime.runtime_safety import mark_supervised_training_child_context

    validate_device(device)
    containment_record = apply_containment_from_env()
    if containment_record is not None and containment_record.get("verified") is False:
        raise RuntimeError(
            "nnU-Net training could not verify CPU containment before export "
            "or upstream commands"
        )
    mark_supervised_training_child_context(containment_record)
    _require_nnunet_training_runtime_context(device=device)


def _refuse_preexisting_training_outputs(*paths: Path) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise ValueError(
            "nnU-Net training output files already exist; explicit resume or "
            f"overwrite is not implemented: {joined}"
        )


def _build_splits_final_payload(
    *,
    split_manifest: SplitManifest,
    fold_assignment_order: tuple[str, ...],
    exported_case_ids: set[str],
) -> list[dict[str, list[str]]]:
    folds: list[dict[str, list[str]]] = []
    for assignment_name in fold_assignment_order:
        assignment = split_manifest.get_assignment(assignment_name)
        if not assignment.selection_ids:
            raise ValueError(
                f"split assignment {assignment_name!r} has no selection_ids; "
                "nnU-Net needs a checkpoint-selection fold drawn from the "
                "non-held-out groups, and the held-out val_ids must never serve "
                "as the trainer's validation set"
            )
        # nnU-Net's validation fold is the confound-free selection set, not the
        # held-out val_ids: the held-out group is scored only by the benchmark
        # and is kept out of training, checkpoint selection, and the dataset
        # fingerprint entirely.
        for split_name, case_ids in (
            ("train", assignment.train_ids),
            ("selection", assignment.selection_ids),
        ):
            missing = sorted(set(case_ids) - exported_case_ids)
            if missing:
                raise ValueError(
                    f"split assignment {assignment_name!r} {split_name} ids "
                    f"are not present in the exported nnU-Net dataset: {missing}"
                )
        folds.append(
            {
                "train": list(assignment.train_ids),
                "val": list(assignment.selection_ids),
            }
        )
    return folds


def _resolve_executable_metadata(
    executable: str,
    *,
    expected_sha256: str,
) -> dict[str, str]:
    return resolve_executable_metadata(
        executable,
        expected_sha256=expected_sha256,
        name_key="executable_name",
    )


def _preprocessed_dataset_matches_request(
    *,
    preprocessed_dir: Path,
    nnunet_dataset_id: str,
    plans_identifier: str,
    nnunet_configuration: str,
) -> bool:
    """Whether a shared preprocessed root is populated for this exact signature."""

    dataset_folder = preprocessed_dir / nnunet_dataset_id
    dataset_json = dataset_folder / "dataset.json"
    plans_json = dataset_folder / f"{plans_identifier}.json"
    if not dataset_json.is_file() or not plans_json.is_file():
        return False
    try:
        plans_payload = read_yaml_document(plans_json) or {}
    except yaml.YAMLError:
        return False
    configurations = plans_payload.get("configurations")
    if not isinstance(configurations, Mapping):
        return False
    return nnunet_configuration in configurations


def preprocessed_dataset_sha256s(
    dataset_folder: Path,
    *,
    plans_identifier: str,
    nnunet_configuration: str,
    workers: int = 1,
) -> dict[str, str]:
    """The SHA-256 of every preprocessed file nnU-Net trains this request from.

    Parameters
    ----------
    dataset_folder : Path
        ``<nnUNet_preprocessed>/<DatasetID>``.
    plans_identifier : str
        The plans whose ``<plans_identifier>.json`` is read and hashed.
    nnunet_configuration : str
        The configuration whose ``data_identifier`` names the data folder.
    workers : int
        Files hashed at once in threads (at least 1 is used); hashing
        releases the interpreter lock, so threads read and hash in parallel.

    Returns
    -------
    dict[str, str]
        sha256 keyed by path relative to ``dataset_folder`` in POSIX form,
        sorted by path.

    Raises
    ------
    ValueError
        When the plans file is missing, or names no ``data_identifier`` for
        the configuration.
    yaml.YAMLError
        When the plans file cannot be parsed.

    Notes
    -----
    The files are the plans (``<plans_identifier>.json``), the dataset's
    ``dataset.json`` and ``dataset_fingerprint.json`` where present, every
    file of the configuration's data folder (the per-case arrays and their
    properties, named by the plans' ``data_identifier``), and the ground-truth
    segmentations nnU-Net validates against (``gt_segmentations``).
    ``splits_final.json`` is not among them: the runner writes it after
    planning and checks it against the split manifest on its own. Another
    plans identifier's files in a shared preprocessed root are not read, nor
    is the auxiliary-head trainer's store of instance masks moved onto the
    grid (an ``AUX_SOURCE_STORE_DIRNAME`` directory at the top level of either
    hashed folder is skipped): the trainer writes it after this digest is
    taken, from these files and the sidecars, and records each sidecar's
    digest in it. The plans file is read as YAML, which parses nnU-Net's JSON.
    """

    plans_path = dataset_folder / f"{plans_identifier}.json"
    if not plans_path.is_file():
        raise ValueError(f"no plans {plans_path} to digest the preprocessed dataset by")
    configurations = (read_yaml_document(plans_path) or {}).get("configurations")
    configuration = (
        configurations.get(nnunet_configuration) if isinstance(configurations, Mapping) else None
    )
    data_identifier = (
        configuration.get("data_identifier") if isinstance(configuration, Mapping) else None
    )
    if not isinstance(data_identifier, str) or not data_identifier:
        raise ValueError(
            f"plans {plans_path} name no data_identifier for configuration "
            f"{nnunet_configuration!r}, so the preprocessed arrays cannot be located"
        )
    files = [plans_path]
    files.extend(
        path
        for path in (dataset_folder / "dataset.json", dataset_folder / "dataset_fingerprint.json")
        if path.is_file()
    )
    for subfolder in (data_identifier, "gt_segmentations"):
        root = dataset_folder / subfolder
        if root.is_dir():
            files.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and AUX_SOURCE_STORE_DIRNAME not in path.relative_to(root).parts[:1]
            )
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        digests = list(pool.map(sha256_of_file, files))
    return {
        path.relative_to(dataset_folder).as_posix(): digest
        for path, digest in sorted(zip(files, digests), key=lambda item: item[0].as_posix())
    }


def _preprocessed_record(
    *,
    preprocessed_dir: Path,
    nnunet_dataset_id: str,
    plans_identifier: str,
    nnunet_configuration: str,
    workers: int,
) -> dict[str, object]:
    """What :data:`PREPROCESSED_RECORD_NAME` holds for a run about to train."""

    return {
        "nnunet_dataset_id": nnunet_dataset_id,
        "plans_identifier": plans_identifier,
        "nnunet_configuration": nnunet_configuration,
        "files": preprocessed_dataset_sha256s(
            preprocessed_dir / nnunet_dataset_id,
            plans_identifier=plans_identifier,
            nnunet_configuration=nnunet_configuration,
            workers=workers,
        ),
    }


def reused_preprocessed_mismatch(
    record: Mapping[str, object],
    *,
    preprocessed_dir: Path,
    nnunet_dataset_id: str,
    plans_identifier: str,
    nnunet_configuration: str,
    workers: int = 1,
) -> str | None:
    """Why the preprocessed dataset is not the one ``record`` says training started on, or None.

    Parameters
    ----------
    record : Mapping[str, object]
        The run's :data:`PREPROCESSED_RECORD_NAME`, written after planning
        and preprocessing and before the first epoch.
    preprocessed_dir : Path
        The ``nnUNet_preprocessed`` root.
    nnunet_dataset_id, plans_identifier, nnunet_configuration : str
        What this run trains; each must equal the record's value.
    workers : int
        Hashing threads, as in :func:`preprocessed_dataset_sha256s`.

    Returns
    -------
    str | None
        The first mismatch found, as a sentence: a differing identifier, an
        empty file list, an unreadable plans file, or a file changed, removed
        or added since; ``None`` when every file
        :func:`preprocessed_dataset_sha256s` selects hashes as recorded.
    """

    for key, wanted in (
        ("nnunet_dataset_id", nnunet_dataset_id),
        ("plans_identifier", plans_identifier),
        ("nnunet_configuration", nnunet_configuration),
    ):
        if record.get(key) != wanted:
            return f"the preprocessed record names {key} {record.get(key)!r}, this run has {wanted!r}"
    recorded = record.get("files")
    if not isinstance(recorded, Mapping) or not recorded:
        return "the preprocessed record lists no files"
    try:
        observed = preprocessed_dataset_sha256s(
            preprocessed_dir / nnunet_dataset_id,
            plans_identifier=plans_identifier,
            nnunet_configuration=nnunet_configuration,
            workers=workers,
        )
    except (ValueError, yaml.YAMLError) as error:
        return f"the preprocessed dataset cannot be read: {error}"
    dataset_folder = preprocessed_dir / nnunet_dataset_id
    for name in sorted(set(recorded) | set(observed)):
        if name not in observed:
            return f"preprocessed file {dataset_folder / name} is missing"
        if name not in recorded:
            return f"preprocessed file {dataset_folder / name} was not there when training started"
        if observed[name] != recorded[name]:
            return f"preprocessed file {dataset_folder / name} no longer hashes to what training started on"
    return None


def installed_nnunet_source_root() -> Path:
    """The folder this interpreter imports the ``nnunetv2`` package from.

    Returns
    -------
    Path
        The resolved parent of the ``nnunetv2`` package directory.

    Raises
    ------
    ModuleNotFoundError
        When ``nnunetv2`` cannot be found.
    """

    spec = importlib.util.find_spec("nnunetv2")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("nnunetv2 package is not installed")
    return Path(spec.origin).resolve().parent.parent


def _resolve_source_identity(
    *,
    nnunet_source_root: Path,
    expected_tree_sha256: str,
    expected_package_version: str,
) -> dict[str, object]:
    package_dir = nnunet_source_root / "nnunetv2"
    if not package_dir.is_dir():
        raise ValueError(
            f"nnU-Net source root must contain nnunetv2/, got {nnunet_source_root}"
        )
    actual_tree_sha256 = compute_source_tree_sha256(package_dir)
    if actual_tree_sha256 != expected_tree_sha256:
        raise ValueError(
            "nnU-Net source-tree SHA-256 mismatch for "
            f"{package_dir}: expected {expected_tree_sha256}, "
            f"got {actual_tree_sha256}"
        )
    try:
        actual_version = importlib.metadata.version("nnunetv2")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ModuleNotFoundError("nnunetv2 package is not installed") from exc
    if actual_version != expected_package_version:
        raise ValueError(
            "nnU-Net package version mismatch: expected "
            f"{expected_package_version}, got {actual_version}"
        )
    return {
        "nnunet_package": "nnunetv2",
        "nnunet_package_version": actual_version,
        "nnunet_source_root": str(nnunet_source_root),
        "nnunet_source_tree_path": str(package_dir),
        "nnunet_source_tree_sha256": actual_tree_sha256,
    }


def _supervised_subprocess_runner(
    *,
    device: str,
    log_root: Path,
    timeout_seconds: float = DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS,
    supervision: _Supervision | None = None,
):
    def _runner(argv: list[str], env: dict[str, str]) -> None:
        _run_supervised_checked_subprocess(
            argv,
            env,
            device=device,
            log_root=log_root,
            run_name=_supervised_run_name(argv),
            timeout_seconds=float(timeout_seconds),
            supervision=supervision,
        )

    return _runner


def _run_supervised_checked_subprocess(
    argv: list[str],
    env: dict[str, str],
    *,
    device: str,
    log_root: str | Path,
    run_name: str,
    timeout_seconds: float,
    supervision: _Supervision | None = None,
) -> None:
    if not argv:
        raise ValueError("nnU-Net subprocess argv must not be empty")
    child_env = _child_env_with_current_source_root(dict(env))
    command = [
        sys.executable,
        "-m",
        "ciliascope.runtime.contained_subprocess",
        "--surface",
        "nnU-Net training subprocess",
        "--device",
        device,
    ]
    if device_requires_cpu_containment(device):
        command.extend(["--cpu-containment", "desktop_friendly"])
    command.extend(["--", *[str(item) for item in argv]])
    try:
        run_supervised_process(
            command,
            timeout_seconds=float(timeout_seconds),
            log_root=log_root,
            run_name=run_name,
            env=child_env,
            extra_summary_fields={
                "nnunet_device": device,
                "nnunet_wrapped_argv": [str(item) for item in argv],
            },
            **(supervision or _Supervision()).kwargs(),
        )
    except FileNotFoundError as exc:
        raise ModuleNotFoundError(
            f"nnU-Net executable {argv[0]!r} not found on PATH"
        ) from exc


def _child_env_with_current_source_root(env: dict[str, str]) -> dict[str, str]:
    """Build the supervised-child environment for an nnU-Net subprocess.

    Updates ``env`` in place (callers pass a copy): puts this source tree's
    import roots first, marks the environment as a supervised child's, and
    sets ``CUBLAS_WORKSPACE_CONFIG`` to
    ``:4096:8`` unless the parent already chose a value, so a deterministic
    nnU-Net training subprocess does not silently fall back to a
    non-deterministic CUDA kernel. ``PYTHONHASHSEED`` and the training seed
    arrive already set in ``env`` from the run's seed.
    """
    from ciliascope.runtime.child_env import child_env_with_current_source_root

    resolved = child_env_with_current_source_root(env)
    resolved.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return resolved


def _supervised_run_name(argv: Sequence[str]) -> str:
    executable = Path(str(argv[0])).stem if argv else "nnunet"
    safe = "".join(
        char if char.isalnum() or char in {"-", "_"} else "-"
        for char in executable
    )
    return safe.strip("-_") or "nnunet"


@dataclass(frozen=True)
class _Supervision:
    """The parent's hooks into every supervised child: progress, Stop and a ceiling."""

    activity_probe: Callable[[], float | None] | None = None
    cancel_event: threading.Event | None = None
    max_total_seconds: float | None = None

    def kwargs(self) -> dict[str, object]:
        return {
            "activity_probe": self.activity_probe,
            "cancel_event": self.cancel_event,
            "max_total_seconds": self.max_total_seconds,
        }


def _write_phase(phase_path: str | Path | None, phase: str) -> None:
    """Record the stage about to run, for a supervisor that reports progress."""

    if phase_path is None:
        return
    path = Path(phase_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        yaml.safe_dump(
            {"phase": phase, "started": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _transfer_plans_and_preprocess(
    *,
    transferred_plans: TransferredPlans,
    dataset_export: NnUnetDatasetExport,
    preprocessed_dir: Path,
    nnunet_dataset_id: str,
    dataset_id_numeric: str,
    nnunet_configuration: str,
    num_processes: int,
    extract_executable: str,
    preprocess_executable: str,
    runner,
    env: dict[str, str],
    phase_path: str | Path | None,
) -> dict[str, object]:
    """Register a trained model's plans for this dataset and preprocess under them.

    nnU-Net's plans transfer reads the source plans from the source dataset's
    preprocessed folder, which a model pack does not carry, so the base
    ``plans.json`` is staged there inside the run's own preprocessed root and
    nnU-Net's function does the rest. Its trainer copies the dataset
    fingerprint at train start, so the fingerprint is extracted although no
    planning happens.
    """

    base_dataset_json_path = transferred_plans.base_model_folder / "dataset.json"
    base_dataset_json = read_yaml_document(base_dataset_json_path)
    run_dataset_json = read_yaml_document(dataset_export.dataset_json_path)
    base_channels = dataset_json_channel_names(base_dataset_json_path)
    run_channels = dataset_json_channel_names(dataset_export.dataset_json_path)
    # nnU-Net identifies channels only by position, so the weights carried over
    # expect each position to hold the same channel it was trained on: the same
    # name, and for a "noNorm" channel the same derived plane.
    if base_channels != run_channels:
        raise ValueError(
            f"the base model takes the channels {base_channels}; this run exports {run_channels}"
        )
    try:
        base_derived = derived_channels_beside(base_dataset_json_path, base_channels)
    except ValueError as error:
        raise ValueError(f"the base model's derived channels cannot be read: {error}") from error
    run_derived = derived_channels_beside(dataset_export.dataset_json_path, run_channels)
    if base_derived != run_derived:
        raise ValueError(
            f"the base model's derived channels {[c.to_mapping() for c in base_derived]} "
            f"differ from this run's {[c.to_mapping() for c in run_derived]}"
        )
    if dict(base_dataset_json.get("labels", {})) != dict(run_dataset_json.get("labels", {})):
        raise ValueError(
            f"the base model's labels {base_dataset_json.get('labels')} differ from "
            f"this run's {run_dataset_json.get('labels')}"
        )
    _write_phase(phase_path, "plan")
    fingerprint_argv = build_extract_fingerprint_argv(
        executable=extract_executable,
        dataset_id_numeric=dataset_id_numeric,
        num_processes=num_processes,
    )
    runner(fingerprint_argv, env)
    staged = (
        preprocessed_dir
        / transferred_plans.base_dataset_name
        / f"{transferred_plans.base_plans_identifier}.json"
    )
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(transferred_plans.base_model_folder / "plans.json", staged)
    move_argv = [
        sys.executable,
        "-c",
        _MOVE_PLANS_PROGRAM,
        transferred_plans.base_dataset_name,
        nnunet_dataset_id,
        transferred_plans.base_plans_identifier,
        transferred_plans.target_plans_identifier,
    ]
    runner(move_argv, env)
    moved = preprocessed_dir / nnunet_dataset_id / f"{transferred_plans.target_plans_identifier}.json"
    _require_file(moved, "transferred plans")
    # nnU-Net's planner copies the raw dataset.json beside the plans, and its
    # preprocessor and trainer read it from there; a transfer skips the planner.
    shutil.copyfile(dataset_export.dataset_json_path, preprocessed_dir / nnunet_dataset_id / "dataset.json")
    _write_phase(phase_path, "preprocess")
    preprocess_argv = build_preprocess_argv(
        executable=preprocess_executable,
        dataset_id_numeric=dataset_id_numeric,
        plans_identifier=transferred_plans.target_plans_identifier,
        configuration=nnunet_configuration,
        num_processes=num_processes,
    )
    runner(preprocess_argv, env)
    return {
        "extract_fingerprint_argv": [str(item) for item in fingerprint_argv],
        "move_plans_argv": [str(item) for item in move_argv],
        "preprocess_argv": [str(item) for item in preprocess_argv],
        "transferred_plans_path": str(moved),
        "transferred_plans_sha256": sha256_of_file(moved),
    }


class ContinuationExportChanged(ValueError):
    """A stopped run's export differs from what the continuing request would export.

    A subclass of ``ValueError``; :func:`main` exits with
    :data:`EXIT_CONTINUATION_REFUSED` (44) on it. Continuing trains on the
    stopped run's preprocessed data, so a run whose channels, images, derived
    planes, labels or auxiliary targets have since
    changed would finish its schedule on inputs the request no longer names.
    Raised too when that preprocessed data is no longer what the run recorded
    before its first epoch, or the record is missing.
    """


def _export_identity(export: NnUnetDatasetExport, files_root: Path) -> dict[str, object]:
    """What an export contains, with every path made relative to its dataset folder.

    ``files_root`` is where the export's files are read: the folder nnU-Net
    reads for a stopped run, the scratch folder for the request. Image and
    label digests are taken from the decoded images there
    (:func:`nifti_content_sha256`), not from the compressed file bytes the
    record holds, so a different zlib build does not make one export look
    like two. The record's absolute folder is not part of what was exported.
    """
    from ciliascope.io.formats.nnunet_nifti import nifti_content_sha256

    root = export.dataset_root

    def relative(path: Path) -> str:
        return path.relative_to(root).as_posix()

    def case(entry: NnUnetCaseExport) -> dict[str, object]:
        payload = entry.to_dict()
        payload["image_paths"] = [relative(path) for path in entry.image_paths]
        payload["label_path"] = relative(entry.label_path)
        payload["image_sha256s"] = [
            nifti_content_sha256(files_root / name) for name in payload["image_paths"]
        ]
        payload["label_sha256"] = nifti_content_sha256(files_root / payload["label_path"])
        # The record's sidecar digest covers the zarr store's bytes; sidecars
        # are compared by the masks and records they hold
        # (:func:`_aux_sidecar_difference`) instead.
        del payload["aux_sidecar_sha256"]
        return payload

    payload = export.to_dict()
    del payload["dataset_root"]
    payload["dataset_json_path"] = relative(export.dataset_json_path)
    if export.derived_channels_path is not None:
        payload["derived_channels_path"] = relative(export.derived_channels_path)
    payload["cases"] = [case(entry) for entry in export.cases]
    payload["held_out_cases"] = [case(entry) for entry in export.held_out_cases]
    return payload


def _aux_sidecar_difference(stored_root: Path, requested_root: Path) -> str | None:
    """How two exports' auxiliary-target sidecars differ, or None when they agree.

    Each case's sidecar is compared by what it holds (its instance masks and
    its source records), not by the bytes of its zarr store.
    """
    import numpy as np

    from ciliascope.training.nnunet.aux_target_sidecar import (
        AUX_SIDECAR_DIRNAME,
        HELD_OUT_AUX_SIDECAR_DIRNAME,
        read_aux_target_sidecar,
    )

    for dirname in (AUX_SIDECAR_DIRNAME, HELD_OUT_AUX_SIDECAR_DIRNAME):
        stored_dir, requested_dir = stored_root / dirname, requested_root / dirname
        if stored_dir.is_dir() != requested_dir.is_dir():
            writer = "this request" if requested_dir.is_dir() else "the stopped training"
            return f"only {writer} exports auxiliary targets under {dirname}"
        if not stored_dir.is_dir():
            continue
        stored_ids = sorted(path.stem for path in stored_dir.glob("*.yaml"))
        requested_ids = sorted(path.stem for path in requested_dir.glob("*.yaml"))
        if stored_ids != requested_ids:
            return f"{dirname} holds sidecars for {stored_ids}, this request writes {requested_ids}"
        for case_id in stored_ids:
            stored = read_aux_target_sidecar(stored_dir, case_id)
            requested = read_aux_target_sidecar(requested_dir, case_id)
            if not (
                np.array_equal(stored.cilium_instances, requested.cilium_instances)
                and np.array_equal(stored.nucleus_instances, requested.nucleus_instances)
                and stored.pixel_size_um == requested.pixel_size_um
                and stored.parent_links == requested.parent_links
                and stored.basal_records == requested.basal_records
            ):
                return f"the {dirname} sidecar of {case_id} differs"
    return None


def export_difference(
    stored: NnUnetDatasetExport, requested: NnUnetDatasetExport, *, stored_root: Path
) -> str | None:
    """The first way ``requested`` differs from ``stored``, or None when they are the same export.

    Parameters
    ----------
    stored : NnUnetDatasetExport
        The stopped run's export record.
    requested : NnUnetDatasetExport
        The export the continuing request produces; its files are read from
        its own ``dataset_root``.
    stored_root : Path
        The folder whose files the continuing training reads
        (``$nnUNet_raw/<dataset>``), which need not be the folder the stopped
        run's record names if the run's output has moved since.

    Returns
    -------
    str | None
        A sentence naming the first difference; ``None`` when they agree.

    Raises
    ------
    ValueError
        When a recorded path does not lie under its export's
        ``dataset_root``.

    Notes
    -----
    Compares the export records with every path made relative to the
    dataset folder (channel names, ``dataset.json``'s digest, the
    derived-channel record, pixel sizes, and every training and held-out
    case's ids, order, markers, source-plane digests and decoded image and
    label contents), and then the auxiliary-target sidecars by the masks and
    records they hold. Image and label contents are compared decoded, not by
    compressed bytes, so a different zlib build does not make one export look
    like two. The channel set is reported first because it is the most common
    way a run's definition changes.
    """
    before = _export_identity(stored, stored_root)
    after = _export_identity(requested, requested.dataset_root)
    for key in ("channel_names", *sorted(set(before) | set(after))):
        if key in ("cases", "held_out_cases") or before.get(key) == after.get(key):
            continue
        return f"{key} was {before.get(key)!r}, this request has {after.get(key)!r}"
    for key in ("cases", "held_out_cases"):
        stored_cases = {case["case_id"]: case for case in before[key]}
        requested_cases = {case["case_id"]: case for case in after[key]}
        if list(stored_cases) != list(requested_cases):
            return f"{key} were {list(stored_cases)}, this request has {list(requested_cases)}"
        for case_id, case in stored_cases.items():
            for field_name, value in case.items():
                if requested_cases[case_id][field_name] != value:
                    return f"{field_name} of {case_id} in {key} differs"
    return _aux_sidecar_difference(stored_root, requested.dataset_root)


def _require_continuable_run(
    *,
    checkpoint_path: Path,
    dataset_export_record_path: Path,
    preprocessed_dir: Path,
    preprocessed_record_path: Path,
    nnunet_dataset_id: str,
    plans_identifier: str,
    nnunet_configuration: str,
    hash_workers: int = 1,
) -> None:
    """Check that a stopped run left what a continuation reuses, unchanged.

    Raises ``ValueError`` when the run already finished, has no checkpoint to
    continue from, or has lost its export record or preprocessed data, and
    :class:`ContinuationExportChanged` when its preprocessed dataset is not
    the one training started on or that record is missing (see
    :func:`reused_preprocessed_mismatch`).
    """
    latest = checkpoint_path.with_name("checkpoint_latest.pth")
    if checkpoint_path.exists():
        raise ValueError(f"the run already finished; {checkpoint_path} exists")
    if not latest.is_file():
        raise ValueError(f"no checkpoint to continue from at {latest}")
    if not dataset_export_record_path.is_file():
        raise ValueError(f"the run's export record is missing at {dataset_export_record_path}")
    if not _preprocessed_dataset_matches_request(
        preprocessed_dir=preprocessed_dir,
        nnunet_dataset_id=nnunet_dataset_id,
        plans_identifier=plans_identifier,
        nnunet_configuration=nnunet_configuration,
    ):
        raise ValueError(
            f"the run's preprocessed data for {nnunet_dataset_id} under plans "
            f"{plans_identifier!r} are missing"
        )
    if not preprocessed_record_path.is_file():
        raise ContinuationExportChanged(
            f"no record of the preprocessed dataset training started on at {preprocessed_record_path}"
        )
    try:
        record = read_yaml_document(preprocessed_record_path)
    except yaml.YAMLError as error:
        raise ContinuationExportChanged(
            f"the preprocessed record at {preprocessed_record_path} cannot be read: {error}"
        ) from error
    if not isinstance(record, Mapping):
        raise ContinuationExportChanged(
            f"the preprocessed record at {preprocessed_record_path} is not a mapping"
        )
    mismatch = reused_preprocessed_mismatch(
        record,
        preprocessed_dir=preprocessed_dir,
        nnunet_dataset_id=nnunet_dataset_id,
        plans_identifier=plans_identifier,
        nnunet_configuration=nnunet_configuration,
        workers=hash_workers,
    )
    if mismatch is not None:
        raise ContinuationExportChanged(f"cannot continue training: {mismatch}")


class ContinuationSettingsChanged(ContinuationExportChanged):
    """The continued trainer refused: its settings differ from the stopped run's record.

    The trainer compares every setting it resolved with the record it wrote when
    the run started and exits with :data:`EXIT_CONTINUATION_REFUSED` before
    training; the message is the reason it gave.
    """


def _last_log_line(path: Path) -> str:
    """The last non-empty line of a child's log, where a refusing trainer states its reason."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        return f"the trainer refused to continue and its log {path} cannot be read ({error})"
    return next(
        (line for line in reversed(lines) if line.strip()),
        f"the trainer refused to continue and left no reason in {path}",
    )


def _trainer_settings_for_record(
    path: Path, *, trainer_name: str, forwarded: Mapping[str, str]
) -> tuple[dict, list[str]]:
    """The trainer's settings record, and the forwarded variables no setting was read from.

    Every trainer the runner accepts writes its resolved settings when training
    starts, so a missing or malformed record, or one written by another trainer,
    is an error. A forwarded variable that no setting records as read (one this
    trainer does not read, or reads only in another configuration) is listed so
    the run record does not imply it shaped the run.

    Raises
    ------
    RuntimeError
        If the record is missing or malformed, or names another trainer.
    """
    try:
        record = read_trainer_settings_record(path)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"the trainer left no readable record of its settings: {error}") from error
    if record["trainer_name"] != trainer_name:
        raise RuntimeError(
            f"{path} records the settings of {record['trainer_name']}, not of {trainer_name}"
        )
    read = {
        entry["variable"]
        for entry in record["settings"].values()
        if entry["source"] == SOURCE_ENVIRONMENT
    }
    return record, sorted(set(forwarded) - read)


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(
            f"nnU-Net training did not produce expected {label} at {path}"
        )


def _dataset_id_numeric(dataset_id: str) -> str:
    """Return the 3-digit numeric portion of an nnU-Net DatasetNNN_Name id.

    nnU-Net's CLIs accept either the integer dataset id or the full
    folder name; the integer is passed because that is the only form
    documented in the upstream argparse help. The format is enforced as
    ``DatasetNNN_<name>`` with exactly three decimal digits and a non-empty
    name. The exporter checks only that the id starts with ``Dataset`` and
    contains ``_``; a training run calls this before exporting, so the
    stricter shape governs every id that reaches an export from here.
    """
    prefix = "Dataset"
    if not dataset_id.startswith(prefix):
        raise ValueError(f"dataset_id must start with {prefix!r}, got {dataset_id!r}")
    remainder = dataset_id[len(prefix) :]
    underscore = remainder.find("_")
    if underscore == -1:
        raise ValueError(
            f"dataset_id must follow nnU-Net's DatasetNNN_Name convention with "
            f"a '_' separator, got {dataset_id!r}"
        )
    digits = remainder[:underscore]
    name = remainder[underscore + 1 :]
    if not digits.isdecimal() or len(digits) != 3:
        raise ValueError(
            f"dataset_id numeric prefix must be exactly 3 digits, got {dataset_id!r}"
        )
    if not name:
        raise ValueError(
            f"dataset_id must include a non-empty name after 'NNN_', got {dataset_id!r}"
        )
    return digits


def _parse_cli_derived_planes(values: Sequence[str]) -> tuple[DerivedInputPlane, ...]:
    """Parse repeated ``MARKER=PRIOR_DIR`` derived-plane arguments.

    The prior directory may itself contain ``=``, so the marker id is the text
    before the first separator and the remainder is the path. Training stacks
    each plane's raster as given; nothing on this path checks which source or
    representation produced a prior.
    """

    planes: list[DerivedInputPlane] = []
    for value in values:
        marker_id, sep, prior_dir = value.partition("=")
        if not sep or not marker_id or not prior_dir:
            raise ValueError(
                f"--derived-plane expects MARKER=PRIOR_DIR, got {value!r}"
            )
        planes.append(DerivedInputPlane(marker_id=marker_id, prior_dir=Path(prior_dir)))
    return tuple(planes)


def _fold_argument(value: str) -> int | str:
    return ALL_FOLDS if value == ALL_FOLDS else int(value)


def main(argv: list[str] | None = None) -> int:
    """Run :func:`run_nnunet_training_worker` from the command line, in a supervised child.

    Marks this process as a supervised training child (applying and checking
    CPU containment from the environment), reads the dataset and split
    manifests, and passes the flags through. No activity probe or cancel
    event is connected.

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        :data:`EXIT_OK` (0) on success; :data:`EXIT_MISSING_NNUNET` (41) on
        ``ModuleNotFoundError``; :data:`EXIT_CONTINUATION_REFUSED` (44) on
        :class:`ContinuationExportChanged`; :data:`EXIT_INVALID_OUTPUT` (42) on
        any other ``ValueError``; :data:`EXIT_RUNTIME_FAILURE` (43) on any
        other exception, with its full traceback on standard error. The other
        codes print the message only.

    Raises
    ------
    SystemExit
        From ``argparse`` when the arguments do not parse, or when exactly
        one of ``--transfer-plans-from`` and ``--target-plans-identifier`` is
        given.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--fold-assignment", action="append", required=True)
    parser.add_argument(
        "--train-fold-index",
        required=True,
        type=_fold_argument,
        help="fold number, or 'all' to train a fixed schedule on every case",
    )
    parser.add_argument("--nnunet-dataset-id", required=True)
    parser.add_argument("--nnunet-results-dir", required=True)
    parser.add_argument("--nnunet-preprocessed-dir", default=None)
    parser.add_argument("--runtime-metadata", required=True)
    parser.add_argument(
        "--nnunet-source-root",
        default=None,
        help="the folder holding the nnunetv2 package; by default the one this interpreter imports",
    )
    parser.add_argument("--nnunet-source-tree-sha256", required=True)
    parser.add_argument("--nnunet-package-version", required=True)
    parser.add_argument(
        "--plan-and-preprocess-executable",
        default=DEFAULT_PLAN_AND_PREPROCESS_EXECUTABLE,
    )
    parser.add_argument("--plan-and-preprocess-executable-sha256", required=True)
    parser.add_argument("--train-executable", default=DEFAULT_TRAIN_EXECUTABLE)
    parser.add_argument("--train-executable-sha256", required=True)
    parser.add_argument("--nnunet-configuration", default=DEFAULT_CONFIGURATION)
    parser.add_argument("--trainer-name", default=DEFAULT_TRAINER_NAME)
    parser.add_argument("--plans-identifier", default=DEFAULT_PLANS_IDENTIFIER)
    parser.add_argument(
        "--planner",
        default=None,
        help=(
            "experiment planner passed to plan_and_preprocess (-pl). Omit for "
            "nnU-Net's default planner (stock nnUNetPlans); set "
            "nnUNetPlannerResEncM for the ResEnc arm"
        ),
    )
    parser.add_argument(
        "--allow-mixed-spacing",
        action="store_true",
        help=(
            "export each case at its own pixel size so nnU-Net's planner "
            "resamples a whole-corpus run spanning several pixel sizes"
        ),
    )
    parser.add_argument("--checkpoint-filename", default="checkpoint_final.pth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-processes-preprocessing", required=True, type=int)
    parser.add_argument(
        "--num-processes-segmentation-export",
        required=True,
        type=int,
    )
    parser.add_argument("--train-extra-arg", action="append", default=[])
    parser.add_argument("--cuda-visible-devices")
    parser.add_argument("--extra-pythonpath", action="append", default=[])
    parser.add_argument(
        "--skip-plan-if-preprocessed",
        action="store_true",
        help=(
            "skip nnUNetv2_plan_and_preprocess when --nnunet-preprocessed-dir "
            "already contains the requested dataset/plans/configuration"
        ),
    )
    parser.add_argument(
        "--export-auxiliary-targets",
        action="store_true",
        help=(
            "have the dataset export write the auxiliary-head target rasters "
            "(nucleus, pericentrin) alongside the segmentation label, for arms "
            "whose trainer reads them"
        ),
    )
    parser.add_argument(
        "--channel-marker-id",
        action="append",
        default=[],
        help=(
            "select and order the package image channels the export stacks, by "
            "marker id; repeat once per channel. Omit for the default package "
            "channel order (dapi then arl13b)"
        ),
    )
    parser.add_argument(
        "--derived-plane",
        action="append",
        default=[],
        metavar="MARKER=PRIOR_DIR",
        help=(
            "append a computed input plane read from PRIOR_DIR/{sample_id}.zarr "
            "after the package channels; repeat once per plane. The nucleus-prior "
            "arms pass their materialized prior directory here"
        ),
    )
    parser.add_argument(
        "--subprocess-timeout-seconds",
        type=float,
        default=DEFAULT_NNUNET_TRAINING_SUBPROCESS_TIMEOUT_SECONDS,
        help=(
            "wall-clock bound the supervised harness enforces on each nnU-Net "
            "subprocess (dataset export, plan_and_preprocess, train). A real "
            "training run outlasts the short interactive default, so a batch "
            "launcher sets this from the scheduler's remaining walltime"
        ),
    )
    parser.add_argument(
        "--channel-markers-by-case",
        default=None,
        help="YAML mapping each case, named as the dataset manifest names it, to its markers for the dataset channels",
    )
    parser.add_argument("--transfer-plans-from", default=None,
                        help="trained model folder whose plans this run reuses")
    parser.add_argument("--target-plans-identifier", default=None)
    parser.add_argument("--extract-fingerprint-executable", default=DEFAULT_EXTRACT_FINGERPRINT_EXECUTABLE)
    parser.add_argument("--extract-fingerprint-executable-sha256", default=None)
    parser.add_argument("--preprocess-executable", default=DEFAULT_PREPROCESS_EXECUTABLE)
    parser.add_argument("--preprocess-executable-sha256", default=None)
    parser.add_argument("--phase-file", default=None,
                        help="YAML file rewritten with each stage before it runs")
    parser.add_argument("--continue-training", action="store_true",
                        help="continue a stopped run from its latest checkpoint")
    parser.add_argument("--prepare-only", action="store_true",
                        help="export, plan and preprocess, then stop without training")
    parser.add_argument("--max-total-seconds", type=float, default=None,
                        help="wall-clock ceiling on each supervised nnU-Net child")
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help=(
            "campaign seed; recorded, and passed to the nnU-Net subprocesses as "
            "PYTHONHASHSEED and as the trainer's training seed"
        ),
    )
    args = parser.parse_args(argv)
    if (args.transfer_plans_from is None) != (args.target_plans_identifier is None):
        parser.error("--transfer-plans-from and --target-plans-identifier go together")

    try:
        _mark_nnunet_training_child_context(device=args.device)
        dataset_manifest = DatasetManifest.from_dict(
            read_yaml_document(args.dataset_manifest),
            root_dir=Path(args.dataset_manifest).parent,
        )
        split_manifest = SplitManifest.read_yaml(args.split_manifest)
        run_nnunet_training_worker(
            dataset_manifest=dataset_manifest,
            split_manifest=split_manifest,
            fold_assignment_order=tuple(args.fold_assignment),
            train_fold_index=args.train_fold_index,
            nnunet_dataset_id=args.nnunet_dataset_id,
            nnunet_results_dir=args.nnunet_results_dir,
            nnunet_preprocessed_dir=args.nnunet_preprocessed_dir,
            runtime_metadata_path=args.runtime_metadata,
            nnunet_source_root=args.nnunet_source_root,
            nnunet_source_tree_sha256=args.nnunet_source_tree_sha256,
            nnunet_package_version=args.nnunet_package_version,
            seed=args.seed,
            plan_and_preprocess_executable=args.plan_and_preprocess_executable,
            plan_and_preprocess_executable_sha256=args.plan_and_preprocess_executable_sha256,
            train_executable=args.train_executable,
            train_executable_sha256=args.train_executable_sha256,
            nnunet_configuration=args.nnunet_configuration,
            trainer_name=args.trainer_name,
            plans_identifier=args.plans_identifier,
            planner=args.planner,
            require_uniform_spacing=not args.allow_mixed_spacing,
            checkpoint_filename=args.checkpoint_filename,
            device=args.device,
            num_processes_preprocessing=args.num_processes_preprocessing,
            num_processes_segmentation_export=args.num_processes_segmentation_export,
            train_extra_argv=tuple(args.train_extra_arg),
            cuda_visible_devices=args.cuda_visible_devices,
            extra_pythonpath=tuple(args.extra_pythonpath),
            skip_plan_if_preprocessed=args.skip_plan_if_preprocessed,
            subprocess_timeout_seconds=args.subprocess_timeout_seconds,
            export_auxiliary_targets=args.export_auxiliary_targets,
            channel_marker_ids=(
                tuple(args.channel_marker_id) if args.channel_marker_id else None
            ),
            derived_input_planes=_parse_cli_derived_planes(args.derived_plane),
            channel_marker_ids_by_case=(
                None
                if args.channel_markers_by_case is None
                else read_markers_by_case(args.channel_markers_by_case)
            ),
            transferred_plans=(
                None
                if args.transfer_plans_from is None
                else TransferredPlans(
                    base_model_folder=Path(args.transfer_plans_from),
                    target_plans_identifier=args.target_plans_identifier,
                )
            ),
            extract_fingerprint_executable=args.extract_fingerprint_executable,
            extract_fingerprint_executable_sha256=args.extract_fingerprint_executable_sha256,
            preprocess_executable=args.preprocess_executable,
            preprocess_executable_sha256=args.preprocess_executable_sha256,
            phase_path=args.phase_file,
            continue_training=args.continue_training,
            prepare_only=args.prepare_only,
            max_total_seconds=args.max_total_seconds,
        )
    except ModuleNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MISSING_NNUNET
    except ContinuationExportChanged as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_CONTINUATION_REFUSED
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INVALID_OUTPUT
    except Exception:
        # Print the full traceback so the parent process can diagnose
        # CUDA OOMs, data-loader corruption, or any other upstream
        # failure mode. Returning only ``str(exc)`` would hide the
        # call site of the failure, which is the most diagnostic
        # piece of information for an HPC-driven training run.
        import traceback

        traceback.print_exc(file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
