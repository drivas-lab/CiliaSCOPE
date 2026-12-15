"""Pair the trained basal-body-marker teacher with the student and precompute its logits.

Between the teacher's training run and the student's, this driver runs once: it
reconstructs the trained three-channel teacher from its checkpoint, pairs the
teacher's and student's preprocessed cases by id and geometry, forwards the teacher
over each case at the student's grid, and writes the per-case logit store and its
manifest that the student loader reads (:func:`precompute_basal_body_teacher_logits`).
Run as ``python -m ciliascope.training.nnunet.basal_body_distillation.teacher_logit_driver``
(:func:`main`).

Notes
-----
Every run of the ``basal_body_student`` recipe, the public training job included,
starts this driver as its own process
(:func:`~ciliascope.training.nnunet.basal_body_distillation.recipe.teacher_logit_command`)
rather than calling it in the training parent. A process that has touched CUDA keeps
its context and its cached allocations on the card until it exits, and the student's
nnU-Net training child then runs on the same card: on an 11 GB card the two together
ran out of memory, and on a card in exclusive-process compute mode the child could not
open the device at all.

This is orchestration, so it lives with the other training orchestration in the headless
core (like :mod:`ciliascope.training.nnunet.training_runner`) rather than with the
trainers in :mod:`ciliascope.training.nnunet.trainers`, which nnU-Net's ``-tr`` class
finder reaches by name; this driver is invoked directly and only looks the teacher's
trainer class up. Its nnU-Net imports are deferred to call time so importing this module
does not pull nnU-Net into the rest of the core.

The science it wires is itself headless-core and tested there:
:func:`~ciliascope.training.nnunet.basal_body_distillation.teacher_logit_precompute.pair_teacher_student_cases`
checks that every student case has a teacher case at matched geometry, and
:func:`~ciliascope.training.nnunet.basal_body_distillation.teacher_logit_precompute.precompute_teacher_logits`
forwards the teacher and writes each case's logits. This module supplies only the
nnU-Net-coupled plumbing: rebuilding the network from an nnU-Net checkpoint and reading
the two preprocessed datasets.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from ciliascope.training.nnunet.basal_body_distillation.teacher_logit_precompute import (
    pair_teacher_student_cases,
    precompute_teacher_logits,
)
from ciliascope.training.nnunet.teacher_logit_store import write_teacher_logit_manifest


def _teacher_fold(value: str) -> int | str:
    """Parse CLI fold argument as ``"all"`` or an integer fold index."""
    return "all" if value == "all" else int(value)


def _reconstruct_teacher_network(
    teacher_model_folder: str,
    teacher_fold: int | str,
    checkpoint_name: str,
    device: torch.device,
):
    """Reconstruct the trained teacher network in eval mode from its weights-only
    checkpoint with ``enable_deep_supervision=False`` and ``seg_only_forward=False``,
    returning ``(network, trainer_name, plans_manager, forward_settings)``.
    """
    from batchgenerators.utilities.file_and_folder_operations import join, load_json
    from nnunetv2.utilities.label_handling.label_handling import (
        determine_num_input_channels,
    )
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    plans = load_json(join(teacher_model_folder, "plans.json"))
    dataset_json = load_json(join(teacher_model_folder, "dataset.json"))
    plans_manager = PlansManager(plans)
    from ciliascope.training.nnunet.checkpoint_reading import load_checkpoint_weights_only

    # Read weights-only (see checkpoint_reading).
    checkpoint = load_checkpoint_weights_only(
        join(teacher_model_folder, f"fold_{teacher_fold}", checkpoint_name), mmap=False
    )
    trainer_name = checkpoint["trainer_name"]
    configuration_name = checkpoint["init_args"]["configuration"]
    configuration_manager = plans_manager.get_configuration(configuration_name)
    num_input_channels = determine_num_input_channels(
        plans_manager, configuration_manager, dataset_json
    )
    num_output_channels = plans_manager.get_label_manager(
        dataset_json
    ).num_segmentation_heads
    from ciliascope.training.nnunet.trainer_discovery import find_trainer_class

    trainer_class = find_trainer_class(trainer_name)
    network = trainer_class.build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=False,
    )
    # Deep supervision off gives full-resolution logits, which the student distils on.
    # But the multi-head network also reads that build-time flag as "the segmentation
    # predictor wants a bare tensor" and would then drop its heads; the precompute needs
    # the seg and base-head dict, so it asks for the full multi-head forward explicitly.
    # Only the two build-time-deep-supervision-off callers exist -- nnU-Net's predictor
    # (wants the bare tensor) and this reconstruction (wants the dict) -- and this is the
    # one that wants the heads.
    if hasattr(network, "seg_only_forward"):
        network.seg_only_forward = False
    network.load_state_dict(checkpoint["network_weights"])
    network.to(device)
    network.eval()
    from ciliascope.training.nnunet.inference_mirroring import resolve_inference_mirror_axes

    patch_size = tuple(int(v) for v in configuration_manager.patch_size)
    forward_settings = {
        "tile_size": patch_size[-2:],
        "mirror_axes": resolve_inference_mirror_axes(
            checkpoint.get("inference_allowed_mirroring_axes"),
            trainer_class=trainer_class,
            spatial_dims=len(patch_size),
        ),
    }
    return network, trainer_name, plans_manager, forward_settings


def _open_preprocessed_dataset(dataset_dir: str, data_identifier: str):
    from batchgenerators.utilities.file_and_folder_operations import join
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    folder = join(dataset_dir, data_identifier)
    dataset_class = infer_dataset_class(folder)
    identifiers = list(dataset_class.get_identifiers(folder))
    return dataset_class(folder, identifiers), identifiers


def _case_properties(dataset, identifiers) -> Mapping[str, Mapping[str, object]]:
    return {case_id: dataset.load_case(case_id)[3] for case_id in identifiers}


def precompute_basal_body_teacher_logits(
    *,
    teacher_model_folder: str | Path,
    teacher_fold: int | str,
    teacher_preprocessed_dataset_dir: str | Path,
    student_preprocessed_dataset_dir: str | Path,
    store_dir: str | Path,
    teacher_arm: str,
    training_commit: str,
    checkpoint_name: str = "checkpoint_final.pth",
    device: str | torch.device = "cpu",
) -> tuple[str, ...]:
    """Verify stock ``nnunetv2`` 2.8.0, rebuild the teacher, verify teacher/student case
    coverage and geometry parity on the ``2d`` data identifier, write per-case
    teacher logits and ``teacher_logit_manifest.yaml``, and return sorted case IDs.

    Raises ``RuntimeError`` on non-stock nnU-Net and ``ValueError`` on missing
    teacher cases, geometry mismatch, or invalid manifest provenance.
    """
    from ciliascope.training.jobs.nnunet_installation import imported_stock_nnunet

    imported_stock_nnunet()
    device = torch.device(device)
    network, trainer_name, plans_manager, forward_settings = _reconstruct_teacher_network(
        str(teacher_model_folder), _teacher_fold(str(teacher_fold)), checkpoint_name, device
    )
    data_identifier = plans_manager.get_configuration("2d").data_identifier

    teacher_dataset, teacher_ids = _open_preprocessed_dataset(
        str(teacher_preprocessed_dataset_dir), data_identifier
    )
    student_dataset, student_ids = _open_preprocessed_dataset(
        str(student_preprocessed_dataset_dir), data_identifier
    )

    paired = pair_teacher_student_cases(
        _case_properties(teacher_dataset, teacher_ids),
        _case_properties(student_dataset, student_ids),
    )

    def _teacher_cases():
        for case_id in paired:
            data, _seg, _seg_prev, _properties = teacher_dataset.load_case(case_id)
            # nnU-Net's 2d cases carry a singleton depth axis; the teacher network is
            # two-dimensional, so drop it to the (C, H, W) image the forward expects.
            yield case_id, np.ascontiguousarray(data[:, 0])

    written = precompute_teacher_logits(
        network, _teacher_cases(), store_dir, device=device, **forward_settings
    )
    write_teacher_logit_manifest(
        store_dir,
        teacher_arm=teacher_arm,
        teacher_trainer=trainer_name,
        teacher_fold=_teacher_fold(str(teacher_fold)),
        training_commit=training_commit,
        case_ids=written,
    )
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point mirroring :func:`precompute_basal_body_teacher_logits`
    (defaulting ``--checkpoint-name`` to ``checkpoint_final.pth`` and ``--device`` to
    ``cpu``). It prints case count and returns 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher-model-folder", required=True, type=Path)
    parser.add_argument("--teacher-fold", required=True, type=_teacher_fold)
    parser.add_argument("--teacher-preprocessed-dataset-dir", required=True, type=Path)
    parser.add_argument("--student-preprocessed-dataset-dir", required=True, type=Path)
    parser.add_argument("--store-dir", required=True, type=Path)
    parser.add_argument("--teacher-arm", required=True)
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--checkpoint-name", default="checkpoint_final.pth")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    written = precompute_basal_body_teacher_logits(
        teacher_model_folder=args.teacher_model_folder,
        teacher_fold=args.teacher_fold,
        teacher_preprocessed_dataset_dir=args.teacher_preprocessed_dataset_dir,
        student_preprocessed_dataset_dir=args.student_preprocessed_dataset_dir,
        store_dir=args.store_dir,
        teacher_arm=args.teacher_arm,
        training_commit=args.training_commit,
        checkpoint_name=args.checkpoint_name,
        device=args.device,
    )
    print(f"teacher logits written for {len(written)} cases to {args.store_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
