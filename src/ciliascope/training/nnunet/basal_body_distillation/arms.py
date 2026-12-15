"""``ArmSpec`` schema and shared ``basal_body_student`` stage definitions
(``TEACHER_ARM``, ``STUDENT_ARM``, ``CONTROL_ARM``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

_RESENC_PLANNER = "nnUNetPlannerResEncM"
_RESENC_PLANS = "nnUNetResEncUNetMPlans"

_DATASET_PERICENTRIN_3CH = "Dataset958_DecisionRunPericentrinThreeChannel"
_DATASET_PERICENTRIN_2CH = "Dataset959_DecisionRunPericentrinTwoChannel"

DEFAULT_ARM_MAX_EPOCHS = 500
_EPOCH_ENV = "CILIASCOPE_MAX_EPOCHS"

# Which auxiliary heads an arm supervises is set by the ``CILIASCOPE_AUX_HEADS``
# selection in its trainer environment: ``base`` trains the base-endpoint head,
# ``base_nucleus_distance`` trains it beside the nucleus-distance head. Both
# selections train the base head, so an arm with a selection carries a real
# base-side value and an arm without one carries none.
_AUX_HEADS_ENV = "CILIASCOPE_AUX_HEADS"
_BASE_HEAD_SELECTIONS = frozenset({"base", "base_nucleus_distance"})


@dataclass(frozen=True)
class ArmSpec:
    """Immutable specification of one nnU-Net training arm: trainer, planner, plans,
    configuration, dataset ID, input markers, ``preprocessing_variant``,
    ``sample_subset``, dependencies, and ordered ``trainer_env`` provenance pairs.
    """

    name: str
    axis: str | None
    trainer_name: str
    planner: str | None
    plans_identifier: str
    configuration: str = "2d"
    nnunet_dataset_id: str = ""
    input_markers: tuple[str, ...] = ("dapi", "arl13b")
    preprocessing_variant: str = ""
    sample_subset: str = "full_corpus"
    warm_start_from: str | None = None
    depends_on: tuple[str, ...] = ()
    trainer_env: tuple[tuple[str, str], ...] = ()
    notes: str = ""


def _default_trainer_env(*pairs: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    return ((_EPOCH_ENV, str(DEFAULT_ARM_MAX_EPOCHS)), *pairs)


TEACHER_ARM = ArmSpec(
    name="pericentrin_distillation_teacher",
    axis="pericentrin",
    trainer_name="nnUNetTrainerAuxHeads",
    planner=_RESENC_PLANNER,
    plans_identifier=_RESENC_PLANS,
    nnunet_dataset_id=_DATASET_PERICENTRIN_3CH,
    input_markers=("dapi", "arl13b", "centrosome"),
    sample_subset="pericentrin_subset",
    trainer_env=_default_trainer_env(("CILIASCOPE_AUX_HEADS", "base")),
    notes=(
        "Three-channel multi-head teacher (segmentation plus the base head) whose "
        "segmentation and base-head logits the two-channel student distils."
    ),
)

STUDENT_ARM = ArmSpec(
    name="pericentrin_distillation_student",
    axis="pericentrin",
    trainer_name="nnUNetTrainerPericentrinDistillStudent",
    planner=_RESENC_PLANNER,
    plans_identifier=_RESENC_PLANS,
    nnunet_dataset_id=_DATASET_PERICENTRIN_2CH,
    input_markers=("dapi", "arl13b"),
    sample_subset="pericentrin_subset",
    # The student depends on the teacher (whose logits it distils) and on the
    # control: the control shares the student's two-channel dataset, so its
    # preprocessed cases are the grid the teacher's logits are paired onto before
    # the student trains. Both run ahead of the student in the same job.
    depends_on=("pericentrin_distillation_teacher", "pericentrin_control"),
    trainer_env=_default_trainer_env(
        ("CILIASCOPE_AUX_HEADS", "base"),
        ("CILIASCOPE_KD_WEIGHT", "1.0"),
        ("CILIASCOPE_KD_TEMPERATURE", "2.0"),
    ),
    notes=(
        "Two-channel multi-head student trained to match the teacher's precomputed "
        "segmentation and base-head logits plus its own reviewed-base supervision."
    ),
)

CONTROL_ARM = ArmSpec(
    name="pericentrin_control",
    axis="pericentrin",
    trainer_name="nnUNetTrainerAuxHeads",
    planner=_RESENC_PLANNER,
    plans_identifier=_RESENC_PLANS,
    nnunet_dataset_id=_DATASET_PERICENTRIN_2CH,
    input_markers=("dapi", "arl13b"),
    sample_subset="pericentrin_subset",
    trainer_env=_default_trainer_env(("CILIASCOPE_AUX_HEADS", "base")),
    notes=(
        "Two-channel multi-head control (segmentation plus the base head) without "
        "the privileged signal, matched to both mechanisms and measured on the same "
        "base head."
    ),
)

BASAL_BODY_DISTILLATION_ARMS: tuple[ArmSpec, ...] = (
    TEACHER_ARM,
    STUDENT_ARM,
    CONTROL_ARM,
)


def arm_aux_head_selection(arm: ArmSpec) -> str | None:
    """Return the last ``CILIASCOPE_AUX_HEADS`` value in ``arm.trainer_env``, or
    ``None`` if absent.
    """
    return dict(arm.trainer_env).get(_AUX_HEADS_ENV)


def arm_supervises_base_head(arm: ArmSpec) -> bool:
    """Return ``True`` when ``arm`` selects ``base`` or ``base_nucleus_distance`` in
    ``CILIASCOPE_AUX_HEADS``.
    """
    return arm_aux_head_selection(arm) in _BASE_HEAD_SELECTIONS


def arm_needs_auxiliary_targets(arm: ArmSpec) -> bool:
    """Return ``True`` when ``arm`` declares any ``CILIASCOPE_AUX_HEADS`` selection and
    therefore requires exported auxiliary target sidecars.
    """
    return arm_aux_head_selection(arm) is not None


def arm_max_epochs(arm: ArmSpec) -> int | None:
    """Return the integer ``CILIASCOPE_MAX_EPOCHS`` value in ``arm.trainer_env``, or
    ``None`` if absent. Raises ``ValueError`` if non-integer.
    """

    for name, value in arm.trainer_env:
        if name == _EPOCH_ENV:
            return int(value)
    return None


def arm_with_max_epochs(arm: ArmSpec, epochs: int) -> ArmSpec:
    """Return a copy of ``arm`` with ``CILIASCOPE_MAX_EPOCHS`` replaced by ``epochs``.
    Raises ``ValueError`` for non-positive/boolean epochs or if ``arm`` carries no
    ``CILIASCOPE_MAX_EPOCHS``.
    """

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"an epoch count must be a positive integer, got {epochs!r}")
    if arm_max_epochs(arm) is None:
        raise ValueError(f"arm {arm.name!r} carries no {_EPOCH_ENV} to set")

    return replace(
        arm,
        trainer_env=tuple(
            (name, str(epochs) if name == _EPOCH_ENV else value)
            for name, value in arm.trainer_env
        ),
    )


__all__ = [
    "ArmSpec",
    "BASAL_BODY_DISTILLATION_ARMS",
    "CONTROL_ARM",
    "DEFAULT_ARM_MAX_EPOCHS",
    "STUDENT_ARM",
    "TEACHER_ARM",
    "arm_aux_head_selection",
    "arm_max_epochs",
    "arm_needs_auxiliary_targets",
    "arm_supervises_base_head",
    "arm_with_max_epochs",
]
