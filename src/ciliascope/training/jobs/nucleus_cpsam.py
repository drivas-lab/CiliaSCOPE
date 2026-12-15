"""Run one Cellpose-SAM nucleus fine-tuning job from sample packages to an installed
checkpoint with lineage.

Cellpose fine-tunes retain no resumable state, so stopped runs cannot resume and must
restart.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_lineage import HeldOutSummary, TrainingLineage
from ciliascope.contracts.model_profiles import ModelProfileEntry
from ciliascope.contracts.training_job import TrainingJob
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_document, write_yaml
from ciliascope.training.jobs._common import (
    ProgressCallback,
    base_environment,
    check_packages,
    child_command,
    refuse_installed_name,
    run_code_provenance,
    supervise_child,
)
from ciliascope.training.evaluation.held_out_scoring import ScoredModel
from ciliascope.training.jobs.errors import TrainingFailed, TrainingRefused, TrainingStopped
from ciliascope.training.jobs.held_out import compare_new_model, excluded_seen_by_base, score_baseline
from ciliascope.training.jobs.run_directory import RunDirectory, read_phase, write_state
from ciliascope.training.jobs.supervision import TrainingProgress, parse_cellpose_log
from ciliascope.training.nucleus.cellpose_finetune import (
    CELLPOSE_MIN_TRAIN_MASKS,
    DEFAULT_FINETUNE_RECIPE,
    STOCK_CPSAM,
    TRAINING_LOG_NAME,
    stock_cpsam_checkpoint_file,
)

STOCK_PROFILE_ID = "cellpose-sam-cpsam"
TRAINER = "cellpose train_seg"


@dataclass(frozen=True)
class NucleusJobResult:
    """Outputs of a finished nucleus run: installed ``profile_id``, ``checkpoint_path``,
    ``run_record.yaml`` path, and optional held-out comparison.
    """

    profile_id: str
    checkpoint_path: Path
    record_path: Path
    held_out_comparison: HeldOutSummary | None = None


def _resolve_base(job: TrainingJob) -> tuple[str, str, TrainingLineage | None]:
    base, digest, lineage = resolve_nucleus_base(job.start.base_profile_id)
    if digest != job.start.base_weights_sha256:
        raise TrainingRefused(
            f"{job.start.base_profile_id!r} holds weights {digest[:12]}, not the "
            f"{job.start.base_weights_sha256[:12]} the job names"
        )
    return base, digest, lineage


def resolve_nucleus_base(profile_id: str) -> tuple[str, str, TrainingLineage | None]:
    """Resolve the Cellpose checkpoint argument (``"cpsam"`` or file path), its SHA-256,
    and optional lineage for ``profile_id``. Raises ``TrainingRefused`` if unknown,
    not Cellpose-SAM, or missing on disk.
    """

    lineage = None
    if profile_id == STOCK_PROFILE_ID:
        base, path = STOCK_CPSAM, stock_cpsam_checkpoint_file()
    else:
        from ciliascope.inference.profiles.model_profile_store import (
            ProfileUnknown,
            nucleus_checkpoint_path_for_profile_id,
            resolve_profile,
        )

        try:
            profile = resolve_profile("nucleus", profile_id, include_annotation_assist=True)
        except ProfileUnknown as error:
            raise TrainingRefused(f"no installed nucleus model has id {profile_id!r}") from error
        if profile.runner_id != STOCK_PROFILE_ID or profile.artifact_format != "cellpose_checkpoint_dir":
            raise TrainingRefused(
                f"{profile_id!r} is a {profile.model_family} model; a nucleus fine-tune starts from Cellpose-SAM"
            )
        checkpoint = nucleus_checkpoint_path_for_profile_id(profile.profile_id)
        if checkpoint is None:
            raise TrainingRefused(f"{profile_id!r} carries no checkpoint file to start from")
        base, path = checkpoint, Path(checkpoint)
        profile_file = Path(profile.model_dir) / "profile.yaml" if profile.model_dir is not None else None
        if profile_file is not None and profile_file.is_file():
            lineage = ModelProfileEntry.from_dict(read_yaml_document(profile_file)).lineage
    if not Path(path).is_file():
        raise TrainingRefused(f"the weights of {profile_id!r} are not on this computer ({path})")
    return str(base), sha256_of_file(path), lineage


def run_nucleus_job(
    job: TrainingJob,
    run: RunDirectory,
    *,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> NucleusJobResult:
    """Fine-tune and install Cellpose-SAM with the job seed. Record images below the
    Cellpose mask minimum and exclude them from training lineage. Cancelled and
    timed-out jobs must restart.
    """
    if job.seed is None:
        raise TrainingRefused("the run's job must carry its resolved seed")
    write_state(run, status="running", phase="check")
    checked = check_packages(job)
    refuse_installed_name(job)
    base_checkpoint, base_sha256, base_lineage = _resolve_base(job)
    excluded = excluded_seen_by_base(checked, base_lineage)
    base_model = ScoredModel("nucleus", job.start.base_profile_id, base_checkpoint)
    code, code_problem = run_code_provenance(run, continue_training=False)
    score_baseline(job, run, checked, base_model, excluded, progress=progress, cancel=cancel)
    if cancel is not None and cancel.is_set():
        detail = "stopped before training began; nothing was trained, so start the job again in a new run folder"
        write_state(run, status="stopped", phase="baseline", detail=detail)
        raise TrainingStopped(f"training {detail}", run_dir=run.root, resumable_from_epoch=None)

    held_out = set(checked.held_out_keys)
    training = [
        package
        for image_key, package in zip(checked.image_keys, checked.packages, strict=True)
        if image_key not in held_out
    ]
    held_out_planes = checked.planes_of(checked.held_out_keys)

    work = run.work_dir
    request = {
        "package_dirs": [str(path) for path, _, _ in training],
        "nucleus_marker_by_case": {key: checked.by_key()[key][2]["nucleus"] for key in checked.training_keys},
        "base_checkpoint": base_checkpoint,
        "base_checkpoint_sha256": base_sha256,
        "epochs": job.epochs,
        "min_train_masks": CELLPOSE_MIN_TRAIN_MASKS,
        "seed": job.seed,
        "model_name": job.profile_id(),
        "output_dir": str(work),
        "phase_path": str(run.phase_path),
        "training_commit_sha": None if code is None else code.training_commit_sha,
    }
    request_path = work / "finetune_request.yaml"
    result_path = work / "finetune_result.yaml"
    write_yaml(request_path, request)
    write_state(run, status="running", phase="export")
    try:
        supervise_child(
            child_command("ciliascope.training.nucleus.finetune_worker",
                          ["--request", request_path, "--result", result_path]),
            run=run, job=job, env=base_environment({}), progress=progress, cancel=cancel,
            log_root=work / "train", log_pattern=TRAINING_LOG_NAME, log_parser=parse_cellpose_log,
            cumulative_log_seconds=True, run_name="cellpose-finetune", resumable_epoch=lambda: None,
        )
    except TrainingStopped as stop:
        detail = "stopped; a Cellpose fine-tune keeps no state to resume from, so running it again starts over"
        write_state(run, status="stopped", phase=read_phase(run), detail=detail)
        raise TrainingStopped(f"training stopped; {detail}", run_dir=run.root, resumable_from_epoch=None) from stop

    result = read_yaml_document(result_path)
    # The fine-tuned checkpoint scores the held-out images before it is
    # installed, so the installed profile carries the comparison from the start.
    summary = compare_new_model(job, run, checked, ScoredModel("nucleus", job.profile_id(), result["checkpoint_path"]),
                                base_model, excluded, progress=progress, cancel=cancel)
    if progress is not None:
        progress(TrainingProgress(phase="register", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="register")
    # Cellpose drops an image with too few nuclei before training, so the
    # model saw only the images it kept; the lineage names those alone.
    dropped = set(result["dropped_image_keys"])
    trained = [sample for sample in result["samples"] if sample["image_key"] not in dropped]
    markers = sorted({sample["nucleus_marker"] for sample in trained})
    lineage = TrainingLineage(
        trainer=TRAINER,
        epochs=job.epochs,
        seed=job.seed,
        plans_identifier=None,
        base_profile_id=job.start.base_profile_id,
        base_weights_sha256=base_sha256,
        markers_by_role={"nucleus": tuple(markers)},
        training_plane_sha256s=tuple(sorted({sample["plane_sha256"] for sample in trained})),
        selection_plane_sha256s=(),
        evaluation_mode=job.evaluation.mode,
        evaluation_grouping=job.evaluation.grouping_key if job.evaluation.mode == "held_out" else None,
        held_out_plane_sha256s=tuple(sorted(set(held_out_planes))),
        code=code,
        held_out_comparison=summary,
    )
    sizes = sorted({round(float(sample["pixel_size_um"]), 4) for sample in trained})
    from ciliascope.inference.profiles.trained_model_registry import (
        register_cellpose_nucleus_checkpoint,
    )

    try:
        entry = register_cellpose_nucleus_checkpoint(
            result["checkpoint_path"],
            profile_id=job.profile_id(),
            display_name=job.model_name,
            intended_use=f"Cellpose-SAM nucleus segmentation, fine-tuned from {job.start.base_profile_id} "
                         f"for {job.epochs} epochs.",
            training_domain=f"{len(trained)} annotated images ({', '.join(markers)}); pixel sizes "
                            f"{', '.join(f'{size:g}' for size in sizes)} um/px.",
            lineage=lineage,
            replace_existing=False,
        )
    except FileExistsError as error:
        reason = "an installed model already has this model's id"
        write_state(run, status="failed", phase="register", detail=reason, error=error)
        raise TrainingFailed(f"the trained model could not be installed: {error}", run_dir=run.root,
                             reason=reason) from error

    log = work / "train" / TRAINING_LOG_NAME
    records = parse_cellpose_log(log.read_text(encoding="utf-8")) if log.is_file() else []
    write_yaml(run.record_path, {
        "job": job.to_dict(),
        "seed": job.seed,
        "profile_id": entry.profile_id,
        "checkpoint_path": result["checkpoint_path"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "base": {"profile_id": job.start.base_profile_id, "checkpoint": base_checkpoint,
                 "checkpoint_sha256": base_sha256},
        "recipe": {"learning_rate": DEFAULT_FINETUNE_RECIPE.learning_rate,
                   "weight_decay": DEFAULT_FINETUNE_RECIPE.weight_decay,
                   "batch_size": DEFAULT_FINETUNE_RECIPE.batch_size, "n_epochs": job.epochs},
        "min_train_masks": CELLPOSE_MIN_TRAIN_MASKS,
        "dropped_sample_ids": result["dropped_sample_ids"],
        "dropped_image_keys": result["dropped_image_keys"],
        "images": result["samples"],
        "held_out_sample_ids": sorted(checked.sample_ids_of(checked.held_out_keys)),
        "held_out_image_keys": sorted(held_out),
        "held_out_plane_sha256s": sorted(set(held_out_planes)),
        "evaluation_grouping": job.evaluation.grouping_key,
        "held_out_image_keys_excluded_seen_by_base": list(excluded),
        "held_out_comparison": None if summary is None else summary.to_dict(),
        "epochs_logged": [record.epoch for record in records],
        "code_provenance_unresolved": code_problem,
    })
    write_state(run, status="finished", phase="register")
    return NucleusJobResult(profile_id=entry.profile_id, checkpoint_path=Path(result["checkpoint_path"]),
                            record_path=run.record_path, held_out_comparison=summary)



__all__ = ["NucleusJobResult", "STOCK_PROFILE_ID", "resolve_nucleus_base", "run_nucleus_job"]
