"""Stage definitions and helpers for the ``basal_body_student`` recipe: a 3-channel
teacher (nucleus, cilium, centrosome-category marker), offline logit precomputation,
a 2-channel student, and an optional matched 2-channel control.

Arm and trainer names retain ``pericentrin`` for checkpoint/record compatibility,
while each package's basal-body plane is resolved dynamically via the marker
library's ``centrosome`` category.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.hashing import package_tree_records_sha256, sha256_of_file
from ciliascope.knowledge.markers import CENTROSOME_CATEGORY, MarkerLibrary, centrosome_marker_ids
from ciliascope.training.nnunet.basal_body_distillation.arms import (
    ArmSpec,
    CONTROL_ARM,
    STUDENT_ARM,
    TEACHER_ARM,
    arm_needs_auxiliary_targets,
    arm_with_max_epochs,
)

#: The arms of the recipe. A public job trains the teacher and the student, and
#: the control when the job asks for it; a run that trains all three can read the
#: control's preprocessed images as the student's grid.
TEACHER_ARM_NAME = TEACHER_ARM.name
CONTROL_ARM_NAME = CONTROL_ARM.name
STUDENT_ARM_NAME = STUDENT_ARM.name

#: The environment variable naming the teacher-logit store the student's loader
#: reads; the student trainer reads the same name
#: (``ciliascope.training.nnunet.trainers.basal_body.TEACHER_LOGIT_STORE_ENV``).
TEACHER_LOGITS_ENV = "CILIASCOPE_TEACHER_LOGITS"

#: How a package's basal-body marker channel is selected: the marker library's
#: centrosome category, resolved per package to its one bindable channel there.
BASAL_BODY_MARKER_SELECTOR = CENTROSOME_CATEGORY

#: The child that forwards the trained teacher and writes the logit store.
TEACHER_LOGIT_DRIVER_MODULE = "ciliascope.training.nnunet.basal_body_distillation.teacher_logit_driver"


def trainer_environment(
    trainer_env: Iterable[tuple[str, str]], teacher_store: Path | None = None
) -> dict[str, str]:
    """Convert an arm's ``trainer_env`` pairs to a string dict, adding
    ``CILIASCOPE_TEACHER_LOGITS`` when ``teacher_store`` is provided.
    """

    env = {str(name): str(value) for name, value in trainer_env}
    if teacher_store is not None:
        env[TEACHER_LOGITS_ENV] = str(teacher_store)
    return env


@dataclass(frozen=True)
class RecipeStage:
    """Wrapper around an :class:`ArmSpec` exposing its input markers, auxiliary-target
    flag, and trainer environment.
    """

    arm: ArmSpec

    @property
    def channel_marker_ids(self) -> tuple[str, ...]:
        """The model's input markers in input order; the basal-body slot is the category selector."""

        return tuple(self.arm.input_markers)

    @property
    def export_auxiliary_targets(self) -> bool:
        """Whether the export writes this stage's auxiliary target sources (:func:`arm_needs_auxiliary_targets`)."""
        return arm_needs_auxiliary_targets(self.arm)

    def trainer_environment(self, teacher_store: Path | None = None) -> dict[str, str]:
        """This stage's trainer environment (module-level :func:`trainer_environment`)."""
        return trainer_environment(self.arm.trainer_env, teacher_store)


def basal_body_student_stages(epochs: int | None = None) -> tuple[RecipeStage, RecipeStage]:
    """Return ``(teacher, student)`` :class:`RecipeStage` instances, optionally
    overriding ``CILIASCOPE_MAX_EPOCHS`` on both. Raises ``ValueError`` for invalid
    ``epochs``.
    """

    arms = (TEACHER_ARM, STUDENT_ARM)
    if epochs is not None:
        arms = tuple(arm_with_max_epochs(arm, epochs) for arm in arms)
    return RecipeStage(arms[0]), RecipeStage(arms[1])


def matched_control_stage(epochs: int | None = None) -> RecipeStage:
    """Return the matched two-channel :class:`RecipeStage` (``CONTROL_ARM``) trained
    without teacher logits, optionally overriding ``CILIASCOPE_MAX_EPOCHS``. Raises
    ``ValueError`` for invalid ``epochs``.
    """

    return RecipeStage(CONTROL_ARM if epochs is None else arm_with_max_epochs(CONTROL_ARM, epochs))


def basal_body_input_slot(arm: ArmSpec) -> int:
    """Return the channel index of ``BASAL_BODY_MARKER_SELECTOR`` in
    ``arm.input_markers``. Raises ``ValueError`` if absent.
    """

    return arm.input_markers.index(BASAL_BODY_MARKER_SELECTOR)


def basal_body_marker_channel(
    sample_id: str, channels: SampleChannels, library: MarkerLibrary
) -> ChannelAssignment:
    """Resolve a package's unique bindable centrosome-category channel. Raises
    ``ValueError`` if none or more than one exists.
    """

    matches = channels.for_selector(BASAL_BODY_MARKER_SELECTOR, library)
    if not matches:
        registered = ", ".join(sorted(centrosome_marker_ids(library)))
        raise ValueError(
            f"sample {sample_id} carries no basal-body marker channel; the basal_body_student "
            "recipe's teacher reads one, a marker the marker library registers in the "
            f"{BASAL_BODY_MARKER_SELECTOR} category ({registered})"
        )
    if len(matches) > 1:
        raise ValueError(
            f"sample {sample_id} carries {len(matches)} basal-body marker channels "
            f"({', '.join(match.marker_id for match in matches)}); the teacher reads exactly one"
        )
    return matches[0]


def teacher_logit_command(
    *,
    python: str,
    teacher_model_folder: Path,
    teacher_fold: int | str,
    teacher_preprocessed_dataset_dir: Path,
    student_preprocessed_dataset_dir: Path,
    store_dir: Path,
    teacher_arm: str,
    training_commit: str,
    device: str,
) -> list[str]:
    """Build the ``python -m`` argv list for :data:`TEACHER_LOGIT_DRIVER_MODULE` using
    its default ``checkpoint_final.pth``.
    """

    return [
        python,
        "-m",
        TEACHER_LOGIT_DRIVER_MODULE,
        "--teacher-model-folder",
        str(teacher_model_folder),
        "--teacher-fold",
        str(teacher_fold),
        "--teacher-preprocessed-dataset-dir",
        str(teacher_preprocessed_dataset_dir),
        "--student-preprocessed-dataset-dir",
        str(student_preprocessed_dataset_dir),
        "--store-dir",
        str(store_dir),
        "--teacher-arm",
        teacher_arm,
        "--training-commit",
        training_commit,
        "--device",
        device,
    ]


def teacher_store_sha256(store: Path) -> str:
    """Compute ``package_tree_records_sha256`` over every file in ``store`` (including
    its manifest).
    """

    return package_tree_records_sha256(
        (path.relative_to(store).as_posix(), path.stat().st_size, sha256_of_file(path))
        for path in Path(store).rglob("*")
        if path.is_file()
    )


def stage_case_markers(
    stage: RecipeStage,
    markers_by_role: Mapping[str, str],
    basal_body_marker: str,
) -> tuple[str, ...]:
    """Resolve a package's concrete channel marker IDs for ``stage`` in input order,
    mapping ``dapi`` -> nucleus role, ``arl13b`` -> cilium role, and ``centrosome``
    -> ``basal_body_marker``. Raises ``KeyError`` or ``ValueError`` on missing roles
    or unsupported arm inputs.
    """

    by_input = {"dapi": markers_by_role["nucleus"], "arl13b": markers_by_role["cilium"],
                BASAL_BODY_MARKER_SELECTOR: basal_body_marker}
    unknown = [marker for marker in stage.channel_marker_ids if marker not in by_input]
    if unknown:
        raise ValueError(f"arm {stage.arm.name!r} takes inputs {unknown} a training job does not name")
    return tuple(by_input[marker] for marker in stage.channel_marker_ids)


__all__ = [
    "BASAL_BODY_MARKER_SELECTOR",
    "CONTROL_ARM_NAME",
    "RecipeStage",
    "STUDENT_ARM_NAME",
    "TEACHER_ARM_NAME",
    "TEACHER_LOGITS_ENV",
    "TEACHER_LOGIT_DRIVER_MODULE",
    "basal_body_input_slot",
    "basal_body_marker_channel",
    "basal_body_student_stages",
    "matched_control_stage",
    "stage_case_markers",
    "teacher_logit_command",
    "teacher_store_sha256",
    "trainer_environment",
]
