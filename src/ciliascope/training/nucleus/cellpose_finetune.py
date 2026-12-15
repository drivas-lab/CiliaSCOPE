"""Fine-tune Cellpose-SAM for nucleus segmentation, with reproducible provenance.

Fine-tunes with Cellpose's own training procedure (``train.train_seg``),
starting from the ``cpsam`` default checkpoint or from an installed fine-tuned
nucleus checkpoint the caller names, on the DAPI/instance-mask pairs of one
fold of an exported nucleus dataset, with the recipe of :class:`FineTuneRecipe`.
The Cellpose training is reached through an injectable backend so the
orchestration and provenance are testable without a GPU; the default backend
trains through
:func:`ciliascope.training.nucleus.cellpose_streaming.train_seg_streaming`,
which reproduces ``train_seg`` while holding one batch in memory instead of the
whole fold, and deletes and rebuilds its working folder
``prepared-training-fields`` under the output directory.
"""

from __future__ import annotations

import inspect
import logging
import random
import shutil
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import tifffile
from ciliascope.io.yaml_files import read_yaml_document

# Cellpose's name for its built-in Cellpose-SAM weights.
STOCK_CPSAM = "cpsam"
# Cellpose's train_seg default: an image with fewer annotated nuclei than this
# is removed from the training set. Stated here so the run records it.
CELLPOSE_MIN_TRAIN_MASKS = 5
# The file the default backend logs train_seg's progress to, in the run's
# output folder, where a supervisor reads it.
TRAINING_LOG_NAME = "cellpose_train.log"
# The folder, in the run's output folder, that holds each field's normalised
# image and flow targets while training reads them batch by batch.
PREPARED_FIELDS_DIR_NAME = "prepared-training-fields"


@dataclass(frozen=True)
class FineTuneRecipe:
    """The documented Cellpose-SAM fine-tune hyperparameters.

    Attributes
    ----------
    learning_rate : float
        Peak AdamW learning rate, ``1e-5``.
    weight_decay : float
        AdamW weight decay, ``0.1``.
    n_epochs : int
        Training epochs, ``100``.
    batch_size : int
        Images per optimizer step, ``1``.
    """

    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    n_epochs: int = 100
    batch_size: int = 1


DEFAULT_FINETUNE_RECIPE = FineTuneRecipe()


@dataclass(frozen=True)
class FineTuneProvenance:
    """Everything needed to reproduce and attribute a fine-tune run.

    Attributes
    ----------
    seed : int
        Seed of the Python, NumPy and torch generators.
    base_checkpoint : str
        ``cpsam`` or the path of the starting checkpoint.
    dataset_id, dataset_fingerprint : str
        As the dataset manifest records them.
    train_case_ids, val_case_ids : tuple[str, ...]
        The fold's cases, sorted.
    recipe : FineTuneRecipe
        Hyperparameters.
    rng_state : dict[str, str]
        Generator state captured immediately after seeding, as hex: the torch
        CPU state (``"torch"``), the NumPy Mersenne Twister key array
        (``"numpy"``) and the Python Mersenne Twister state words
        (``"python"``).
    training_commit_sha : str | None
        The commit the caller names, or ``None`` when it named none.
    base_checkpoint_sha256 : str | None
        Digest of the base checkpoint when the caller resolved and checked
        it, otherwise ``None``.
    min_train_masks : int
        Images with fewer nuclei are removed from the training set.
    """

    seed: int
    base_checkpoint: str
    dataset_id: str
    dataset_fingerprint: str
    train_case_ids: tuple[str, ...]
    val_case_ids: tuple[str, ...]
    recipe: FineTuneRecipe
    rng_state: dict[str, str]
    training_commit_sha: str | None
    base_checkpoint_sha256: str | None = None
    min_train_masks: int = CELLPOSE_MIN_TRAIN_MASKS


@dataclass(frozen=True)
class FineTuneResult:
    """The trained checkpoint, its provenance, and the training images dropped.

    Attributes
    ----------
    checkpoint_path : Path
        The checkpoint the backend wrote.
    provenance : FineTuneProvenance
        The run's provenance.
    dropped_case_ids : tuple[str, ...]
        Training cases whose manifest ``n_nuclei`` is below
        ``min_train_masks``.
    """

    checkpoint_path: Path
    provenance: FineTuneProvenance
    # Training images with fewer nuclei than min_train_masks, which train_seg
    # removes from the training set.
    dropped_case_ids: tuple[str, ...] = ()


class CpsamTrainBackend(Protocol):
    """The seam over the heavy cellpose training call."""

    def train(
        self,
        *,
        base_checkpoint: str,
        train_images: Sequence[np.ndarray],
        train_labels: Sequence[np.ndarray],
        val_images: Sequence[np.ndarray],
        val_labels: Sequence[np.ndarray],
        recipe: FineTuneRecipe,
        output_dir: Path,
        model_name: str,
        use_gpu: bool,
        min_train_masks: int,
        seed: int = 0,
    ) -> Path: ...


def finetune_cpsam_nucleus(
    manifest_path: str | Path,
    *,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
    output_dir: str | Path,
    seed: int,
    backend: CpsamTrainBackend | None = None,
    recipe: FineTuneRecipe = DEFAULT_FINETUNE_RECIPE,
    training_commit_sha: str | None = None,
    use_gpu: bool = True,
    model_name: str = "cpsam-nucleus-finetune",
    base_checkpoint: str | Path = STOCK_CPSAM,
    base_checkpoint_sha256: str | None = None,
    min_train_masks: int = CELLPOSE_MIN_TRAIN_MASKS,
) -> FineTuneResult:
    """Fine-tune Cellpose-SAM on disjoint training and validation cases. Seed Python,
    NumPy and Torch, including CUDA. Record case IDs and exclusions below
    min_train_masks. Refuse a CPU fallback when GPU training was requested.
    """

    train_ids = sorted(train_case_ids)
    val_ids = sorted(val_case_ids)
    overlap = set(train_ids) & set(val_ids)
    if overlap:
        raise ValueError(
            f"train and val cases overlap (leakage): {sorted(overlap)}"
        )

    manifest_path = Path(manifest_path)
    manifest = read_yaml_document(manifest_path)
    images_dir = manifest_path.parent / manifest["images_subdir"]
    by_id = {record["case_id"]: record for record in manifest["samples"]}

    train_images, train_labels = _load_pairs(train_ids, by_id, images_dir)
    val_images, val_labels = _load_pairs(val_ids, by_id, images_dir)

    min_masks = int(min_train_masks)
    dropped = tuple(
        case_id for case_id in train_ids if int(by_id[case_id]["n_nuclei"]) < min_masks
    )

    rng_state = _seed_everything(seed)

    backend = backend or _CellposeTrainBackend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_kwargs: dict[str, object] = {
        "base_checkpoint": str(base_checkpoint),
        "train_images": train_images,
        "train_labels": train_labels,
        "val_images": val_images,
        "val_labels": val_labels,
        "recipe": recipe,
        "output_dir": output_dir,
        "model_name": model_name,
        "use_gpu": use_gpu,
        "min_train_masks": min_masks,
    }
    if "seed" in inspect.signature(backend.train).parameters:
        train_kwargs["seed"] = int(seed)
    checkpoint_path = backend.train(**train_kwargs)

    provenance = FineTuneProvenance(
        seed=seed,
        base_checkpoint=str(base_checkpoint),
        dataset_id=str(manifest["dataset_id"]),
        dataset_fingerprint=str(manifest["dataset_fingerprint"]),
        train_case_ids=tuple(train_ids),
        val_case_ids=tuple(val_ids),
        recipe=recipe,
        rng_state=rng_state,
        training_commit_sha=training_commit_sha,
        base_checkpoint_sha256=base_checkpoint_sha256,
        min_train_masks=min_masks,
    )
    return FineTuneResult(
        checkpoint_path=Path(checkpoint_path),
        provenance=provenance,
        dropped_case_ids=dropped,
    )


def stock_cpsam_checkpoint_file() -> Path:
    """The file Cellpose loads for its built-in ``cpsam`` weights, fetched by Cellpose if absent.

    Cellpose 4.2 locates every built-in model through ``cache_model_path(name)``
    and has ``cpsam_v2`` as its default; 4.0 and 4.1 provide only
    ``cache_CPSAM_model_path()``. Both fetch ``cpsam`` from the same address
    into the same file, which is what ``CellposeModel(pretrained_model="cpsam")``
    loads, so the digest recorded for a stock fine-tune names those weights.

    Returns
    -------
    Path
        The cached ``cpsam`` weights file.
    """

    from cellpose import models

    if hasattr(models, "cache_model_path"):
        return Path(models.cache_model_path(STOCK_CPSAM))
    return Path(models.cache_CPSAM_model_path())


def _load_pairs(
    case_ids: Sequence[str],
    by_id: dict[str, dict],
    images_dir: Path,
) -> tuple["_TiffSequence", "_TiffSequence"]:
    """The fold's images and masks, read from disk each time one is indexed.

    A fold of ~200 full fields is several GB as arrays; reading on demand keeps
    the training process to the field it is working on.
    """

    image_files: list[Path] = []
    mask_files: list[Path] = []
    for case_id in case_ids:
        record = by_id.get(case_id)
        if record is None:
            raise ValueError(f"unknown case not in manifest: {case_id!r}")
        for name in (record["image_file"], record["mask_file"]):
            if not (images_dir / name).is_file():
                raise FileNotFoundError(f"{case_id}: {images_dir / name} is missing")
        image_files.append(images_dir / record["image_file"])
        mask_files.append(images_dir / record["mask_file"])
    return _TiffSequence(image_files), _TiffSequence(mask_files)


class _TiffSequence(SequenceABC):
    """A sequence of TIFF images, each read when indexed."""

    def __init__(self, files: Sequence[Path]):
        self._files = tuple(files)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _TiffSequence(self._files[index])
        return np.asarray(tifffile.imread(self._files[index]))


def _seed_everything(seed: int) -> dict[str, str]:
    """Seed Python, NumPy, and Torch RNGs; return the captured state as hex.

    Cellpose's training draws from the global generators, so global seeding
    before training is the reproducibility lever the Cellpose API exposes;
    the captured state lets a run be attributed and compared.
    """

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    state = {
        "torch": torch.random.get_rng_state().numpy().tobytes().hex(),
        "numpy": np.random.get_state()[1].tobytes().hex(),
        "python": _python_state_hex(),
    }
    return state


def _python_state_hex() -> str:
    state = random.getstate()
    return "".join(f"{value:08x}" for value in state[1])


@dataclass
class _CellposeTrainBackend:
    """Default backend: build a CellposeModel from the base checkpoint and train it.

    train_seg's progress lines go to ``TRAINING_LOG_NAME`` in the output folder
    as well as to the usual handlers, so a supervisor can report the epoch.
    Before training, any ``PREPARED_FIELDS_DIR_NAME`` folder left in the output
    folder by a stopped run is deleted; prepared fields are always recomputed.
    """

    def train(
        self,
        *,
        base_checkpoint: str,
        train_images: Sequence[np.ndarray],
        train_labels: Sequence[np.ndarray],
        val_images: Sequence[np.ndarray],
        val_labels: Sequence[np.ndarray],
        recipe: FineTuneRecipe,
        output_dir: Path,
        model_name: str,
        use_gpu: bool,
        min_train_masks: int,
        seed: int = 0,
    ) -> Path:
        from cellpose import train as cellpose_train
        from cellpose.models import CellposeModel

        handler = logging.FileHandler(output_dir / TRAINING_LOG_NAME, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        train_logger = logging.getLogger(cellpose_train.__name__)
        train_logger.addHandler(handler)
        if train_logger.getEffectiveLevel() > logging.INFO:
            train_logger.setLevel(logging.INFO)
        try:
            model = CellposeModel(gpu=use_gpu, pretrained_model=base_checkpoint)
            # Cellpose drops to the CPU without an error when its GPU check
            # fails; a run asked to train on a GPU stops instead of training
            # for days on the CPU.
            if use_gpu and model.device.type == "cpu":
                raise RuntimeError("Cellpose could not use the GPU and would train on the CPU; "
                                   "check that PyTorch sees the GPU")
            return self._train(model, train_images, train_labels, val_images, val_labels,
                               recipe, output_dir, model_name, min_train_masks, seed=int(seed))
        finally:
            train_logger.removeHandler(handler)
            handler.close()

    @staticmethod
    def _train(model, train_images, train_labels, val_images, val_labels, recipe,
               output_dir, model_name, min_train_masks, *, seed: int = 0) -> Path:
        from ciliascope.training.nucleus.cellpose_streaming import train_seg_streaming

        prepared = output_dir / PREPARED_FIELDS_DIR_NAME
        # A run stopped mid-training leaves its prepared fields behind; they are
        # recomputed from the fold's images, never reused.
        shutil.rmtree(prepared, ignore_errors=True)
        checkpoint_path, _train_losses, _test_losses = train_seg_streaming(
            model.net,
            train_images=train_images,
            train_labels=train_labels,
            val_images=val_images,
            val_labels=val_labels,
            prepared_dir=prepared,
            save_path=output_dir,
            model_name=model_name,
            n_epochs=recipe.n_epochs,
            learning_rate=recipe.learning_rate,
            weight_decay=recipe.weight_decay,
            batch_size=recipe.batch_size,
            min_train_masks=min_train_masks,
            normalize=True,
            seed=int(seed),
        )
        return Path(checkpoint_path)
