"""Verify teacher/student preprocessed geometry alignment and write tiled+TTA teacher
segmentation and base-head logits into the per-case store.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from ciliascope.training.nnunet.teacher_logit_store import (
    empty_teacher_logit_store,
    write_teacher_logits,
)
from ciliascope.training.nnunet.whole_image_forward import (
    DEFAULT_TILE_STEP_SIZE,
    predict_tiled_multihead,
)


def assert_matched_case_geometry(
    case_id: str,
    teacher_properties: Mapping[str, object],
    student_properties: Mapping[str, object],
) -> None:
    """Require matching original shapes and crop boxes. Missing geometry cannot
    establish alignment of the student input and teacher logits.
    """
    keys = ("shape_before_cropping", "bbox_used_for_cropping")
    for key in keys:
        missing_from = [
            side
            for side, props in (
                ("teacher", teacher_properties),
                ("student", student_properties),
            )
            if key not in props
        ]
        if missing_from:
            raise ValueError(
                f"case {case_id}: preprocessing properties are missing {key!r} on the "
                f"{' and '.join(missing_from)} side; the geometry guard cannot confirm "
                "the teacher logits and student input share a grid, so the distillation "
                "hand-off is refused rather than paired on an unchecked geometry"
            )
        teacher_value = teacher_properties[key]
        student_value = student_properties[key]
        if _as_comparable(teacher_value) != _as_comparable(student_value):
            raise ValueError(
                f"case {case_id}: teacher and student preprocessing disagree on "
                f"{key} ({teacher_value!r} vs {student_value!r}); the teacher logits "
                "would land on a different grid than the student input, so the "
                "distillation hand-off cannot pair them without resampling"
            )


def _as_comparable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_as_comparable(v) for v in value]
    return value


def pair_teacher_student_cases(
    teacher_properties: Mapping[str, Mapping[str, object]],
    student_properties: Mapping[str, Mapping[str, object]],
) -> tuple[str, ...]:
    """Verify every student case exists in ``teacher_properties`` with matched geometry
    and return sorted student case IDs. Extra teacher cases are allowed, while
    missing cases or geometry mismatches raise ``ValueError``.
    """
    student_ids = set(student_properties)
    missing = sorted(student_ids - set(teacher_properties))
    if missing:
        raise ValueError(
            f"the teacher preprocessed set is missing student cases {missing}; the "
            "distillation hand-off cannot pair them, so the teacher precompute did not "
            "cover the student's fold"
        )
    ordered = tuple(sorted(student_ids))
    for case_id in ordered:
        assert_matched_case_geometry(
            case_id, teacher_properties[case_id], student_properties[case_id]
        )
    return ordered


def _finest_seg(seg_output) -> torch.Tensor:
    if isinstance(seg_output, (list, tuple)):
        return seg_output[0]
    return seg_output


def precompute_teacher_logits(
    network: torch.nn.Module,
    cases: Iterable[tuple[str, np.ndarray]],
    store_dir: str | Path,
    *,
    tile_size: tuple[int, int],
    mirror_axes: Sequence[int],
    device: torch.device | str = "cpu",
    step_size: float = DEFAULT_TILE_STEP_SIZE,
    use_gaussian: bool = True,
) -> tuple[str, ...]:
    """Run tiled inference on (C, H, W) cases in evaluation mode, then restore the
    network’s prior mode. Write segmentation and base logits with has_teacher=True.
    Return case IDs in input order.

    The store is emptied first (:func:`empty_teacher_logit_store`), so afterwards it
    holds exactly the cases written here; a directory that holds anything but store
    entries is refused with ``ValueError`` and left as it is.
    """
    store_dir = Path(store_dir)
    empty_teacher_logit_store(store_dir)
    run_device = torch.device(device)
    was_training = network.training
    network.eval()
    written: list[str] = []
    try:
        for case_id, image_chw in cases:
            image = np.ascontiguousarray(image_chw, dtype=np.float32)
            if image.ndim != 3:
                raise ValueError(
                    f"case {case_id}: teacher input must be (C, H, W); got {image.shape}"
                )
            planes = predict_tiled_multihead(
                network,
                image,
                tile_size=tile_size,
                step_size=step_size,
                use_gaussian=use_gaussian,
                mirror_axes=mirror_axes,
                device=run_device,
            )
            write_teacher_logits(
                store_dir,
                case_id,
                planes["seg_logits"],
                planes["base_logits"],
            )
            written.append(case_id)
    finally:
        if was_training:
            network.train()
    return tuple(written)
