"""Multi-head dataloader that carries the teacher's logits alongside the input.

The distillation student matches a three-channel teacher's precomputed logits. Those
logits are dense maps at the case's preprocessed geometry, so they must ride the
student's dihedral and affine augmentation and patch crop pixel-for-pixel with the
input image. The loader reads the teacher's segmentation and base logits and the
in-field mask for the same source box as the input planes and appends them as
extra channels (``stack_teacher_planes``, so the order is
``[input..., teacher_seg..., teacher_base, valid_mask]``, the teacher planes in
float32), and the inherited auxiliary loader transforms the stack as one patch
(under the continuous transform, with the same bilinear warp as the input). The
photometric steps act only on the input's fluorescence channels, so the teacher
planes are not intensity-augmented. The student trainer splits the teacher planes
back off before the two-channel network forward.

Reading the teacher logits is also where the hand-off is checked: a case the teacher
never wrote raises there (through the store's own guard) rather than silently
distilling on nothing, and logits on a grid other than the input's raise rather
than misaligning.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.training.nnunet.distillation_student import stack_teacher_planes
from ciliascope.training.nnunet.loaders.aux_heads import nnUNetDataLoaderAuxHeads
from ciliascope.training.nnunet.teacher_logit_store import read_teacher_logit_box


class nnUNetDataLoaderDistillStudent(nnUNetDataLoaderAuxHeads):
    """The multi-head loader with the teacher's logits stacked behind the input planes.

    Extends :class:`~ciliascope.training.nnunet.loaders.aux_heads.nnUNetDataLoaderAuxHeads`
    and takes its arguments, plus:

    Parameters
    ----------
    teacher_logit_store_dir
        Directory of the teacher-logit store written for this fold.
    """

    def __init__(self, *args, teacher_logit_store_dir, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._teacher_logit_store_dir = Path(teacher_logit_store_dir)

    def _crop_image(self, case_id, data, source_bbox):
        image = super()._crop_image(case_id, data, source_bbox)
        teacher_seg, teacher_base, valid_mask = read_teacher_logit_box(
            self._teacher_logit_store_dir,
            case_id,
            rows=tuple(source_bbox[-2]),
            cols=tuple(source_bbox[-1]),
            plane_shape=tuple(int(v) for v in data.shape[-2:]),
            return_valid_mask=True,
        )
        return stack_teacher_planes(image, teacher_seg, teacher_base, valid_mask)
