"""How nnU-Net finds CiliaSCOPE's trainers, and which trainers a run may train.

nnU-Net v2.8.0 resolves a trainer class by name (``-tr`` at training, the
checkpoint's ``trainer_name`` at prediction) through
``recursive_find_trainer_class_by_name``: it searches the ``nnunetv2`` package
first and then every directory named in ``nnUNet_extTrainer``. CiliaSCOPE's
trainers live in ``ciliascope.training.nnunet.trainers`` and are reached
through the re-export directory ``ciliascope.training.nnunet.ext_trainers``.
Every nnU-Net child process CiliaSCOPE starts receives that directory through
:func:`trainer_discovery_environment`, and an in-process lookup (a predictor
built from a trained folder, a network rebuilt from a checkpoint) runs inside
:func:`trainer_discovery_in_process`.

Importing this module imports neither nnU-Net nor torch.
"""

from __future__ import annotations

import io
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

NNUNET_EXT_TRAINER_ENV = "nnUNet_extTrainer"
EXT_TRAINER_DIRECTORY = Path(__file__).resolve().parent / "ext_trainers"

#: Every trainer class CiliaSCOPE defines, each re-exported once from
#: ``ext_trainers``. All derive from ``nnUNetTrainerSeeded``.
CILIASCOPE_TRAINER_NAMES: tuple[str, ...] = (
    "nnUNetTrainerSeeded",
    "nnUNetTrainerSeeded_500epochs",
    "nnUNetTrainerSeeded_1epoch",
    "nnUNetTrainerCiliaScope",
    "nnUNetTrainerCiliaScopeFineTune",
    "nnUNetTrainerAuxHeads",
    "nnUNetTrainerAuxHeads_1epoch",
    "nnUNetTrainerRestrictedAug",
    "nnUNetTrainerRestrictedAug_1epoch",
    "nnUNetTrainerSkeletonRecall",
    "nnUNetTrainerSkeletonRecall_1epoch",
    "nnUNetTrainerSkeletonRecall_3epochs",
    "nnUNetTrainerCenterlineRecall",
    "nnUNetTrainerPericentrinMaskedInput",
    "nnUNetTrainerPericentrinMaskedInput_1epoch",
    "nnUNetTrainerPericentrinMaskedInputPresence",
    "nnUNetTrainerPericentrinMaskedInputPresence_1epoch",
    "nnUNetTrainerPericentrinDistillStudent",
    "nnUNetTrainerPericentrinDistillStudent_1epoch",
    "nnUNetTrainerPericentrinEndpointDistillStudent",
    "nnUNetTrainerPericentrinEndpointDistillStudent_1epoch",
    "nnUNetTrainerAcTubBranch",
    "nnUNetTrainerAcTubBranchLC",
)

#: nnU-Net's own base trainer. On stock nnU-Net it trains with whatever state
#: the process's generators are in and always for 1000 epochs, so a CiliaSCOPE
#: run trains ``nnUNetTrainerSeeded`` in its place. A checkpoint that names it
#: still predicts.
UPSTREAM_BASE_TRAINER = "nnUNetTrainer"
SEEDED_BASE_TRAINER = "nnUNetTrainerSeeded"
#: nnU-Net's fixed-length trainers that have a seeded equivalent here.
_SEEDED_EQUIVALENTS = {
    UPSTREAM_BASE_TRAINER: SEEDED_BASE_TRAINER,
    "nnUNetTrainer_500epochs": "nnUNetTrainerSeeded_500epochs",
    "nnUNetTrainer_1epoch": "nnUNetTrainerSeeded_1epoch",
}


def trainer_discovery_environment() -> dict[str, str]:
    """The environment entries an nnU-Net process needs to find CiliaSCOPE's trainers.

    Returns
    -------
    dict[str, str]
        ``{"nnUNet_extTrainer": <absolute path of the ext_trainers directory>}``,
        to be merged into a child process's environment.
    """
    return {NNUNET_EXT_TRAINER_ENV: str(EXT_TRAINER_DIRECTORY)}


@contextmanager
def trainer_discovery_in_process() -> Iterator[None]:
    """Let nnU-Net lookups made in this process find CiliaSCOPE's trainers.

    Sets ``nnUNet_extTrainer`` in ``os.environ`` for the duration of the block
    and redirects the block's standard output into a buffer.

    Yields
    ------
    None

    Raises
    ------
    BaseException
        Whatever the block raises is re-raised unchanged, after the held-back
        standard output has been written to standard error.

    Notes
    -----
    nnU-Net reads ``nnUNet_extTrainer`` at each lookup, so the variable is set
    for the duration of the block and its previous value, or its absence, is
    put back afterwards. A lookup that reaches that directory prints where it
    searches to standard output, which for a command whose output is a
    document (``ciliascope train run`` and ``ciliascope infer`` print YAML)
    would corrupt it. What the block prints is therefore held back, and
    written to standard error only if the block raises, where it says where
    nnU-Net looked for a trainer it did not find; on normal exit it is
    discarded.
    """
    previous = os.environ.get(NNUNET_EXT_TRAINER_ENV)
    os.environ.update(trainer_discovery_environment())
    printed = io.StringIO()
    try:
        with redirect_stdout(printed):
            yield
    except BaseException:
        sys.stderr.write(printed.getvalue())
        raise
    finally:
        if previous is None:
            os.environ.pop(NNUNET_EXT_TRAINER_ENV, None)
        else:
            os.environ[NNUNET_EXT_TRAINER_ENV] = previous


def find_trainer_class(trainer_name: str):
    """The trainer class nnU-Net resolves ``trainer_name`` to, CiliaSCOPE's included.

    Parameters
    ----------
    trainer_name : str
        Class name of the trainer, as given to ``-tr`` or stored as a
        checkpoint's ``trainer_name``.

    Returns
    -------
    type
        The trainer class, a subclass of nnU-Net's ``nnUNetTrainer``.

    Raises
    ------
    RuntimeError
        Raised by nnU-Net when no class of that name exists in ``nnunetv2``
        or in the ``nnUNet_extTrainer`` directory.
    AssertionError
        Raised by nnU-Net when the class found does not derive from
        ``nnUNetTrainer``.
    """
    from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name

    with trainer_discovery_in_process():
        return recursive_find_trainer_class_by_name(trainer_name)


def require_seeded_training_trainer(trainer_name: str) -> None:
    """Refuse to train any trainer that is not one of CiliaSCOPE's seeded trainers.

    Parameters
    ----------
    trainer_name : str
        Class name of the trainer a run is about to train.

    Raises
    ------
    ValueError
        When ``trainer_name`` is not in :data:`CILIASCOPE_TRAINER_NAMES`. The
        message names the seeded equivalent for ``nnUNetTrainer``,
        ``nnUNetTrainer_500epochs`` and ``nnUNetTrainer_1epoch``, and the full
        list of CiliaSCOPE trainers otherwise.

    Notes
    -----
    Every class in :data:`CILIASCOPE_TRAINER_NAMES` derives from
    ``nnUNetTrainerSeeded``. Any other trainer nnU-Net can find, its own base and
    fixed-length trainers among them, trains unseeded and saves no random state
    to resume from. The refusal names the seeded equivalent where one exists:
    ``nnUNetTrainerSeeded`` for upstream's base, which also honours
    ``CILIASCOPE_MAX_EPOCHS``, and the seeded fixed-length trainer for each of
    upstream's, which keeps upstream's fixed count whatever that variable says.
    Prediction is not affected: a trained folder whose checkpoint names an
    upstream trainer still predicts through upstream's class.
    """
    if trainer_name in CILIASCOPE_TRAINER_NAMES:
        return
    seeded = _SEEDED_EQUIVALENTS.get(trainer_name)
    if seeded == SEEDED_BASE_TRAINER:
        instead = (
            f"train {seeded} instead, which is the same trainer with the run's seed, "
            "its CILIASCOPE_MAX_EPOCHS epoch budget and resumable random state"
        )
    elif seeded is not None:
        instead = (
            f"train {seeded} instead, which is the same fixed-length trainer with the "
            "run's seed and resumable random state"
        )
    else:
        instead = f"train one of CiliaSCOPE's seeded trainers: {', '.join(CILIASCOPE_TRAINER_NAMES)}"
    raise ValueError(
        f"{trainer_name} is not a CiliaSCOPE trainer: it would train unseeded and save "
        f"no random state to resume from; {instead}"
    )
