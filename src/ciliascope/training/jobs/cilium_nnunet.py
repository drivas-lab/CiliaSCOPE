"""Run one cilium nnU-Net training job from validated sample packages to a packed,
registered model with lineage.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_lineage import HeldOutSummary, TrainingLineage
from ciliascope.contracts.model_profiles import ModelProfileEntry
from ciliascope.contracts.sample_catalog import NAMED_BY_IMAGE_KEY, DatasetEntry, DatasetManifest
from ciliascope.contracts.training_datasets import SplitAssignment, SplitManifest
from ciliascope.contracts.training_job import (
    BASAL_BODY_STUDENT_RECIPE,
    NNUNET_NEW_MODEL_PEAK_LR,
    NNUNET_NEW_MODEL_WARMUP_EPOCHS,
    TrainingJob,
)
from ciliascope.distribution.nnunet_cilium_pack import build_nnunet_cilium_pack
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_document, write_yaml
from ciliascope.training.jobs._common import (
    ProgressCallback,
    base_environment,
    check_packages,
    child_command,
    child_seconds,
    refuse_installed_name,
    remaining_seconds,
    run_code_provenance,
    supervise_child,
)
from ciliascope.training.evaluation.held_out_scoring import ScoredModel
from ciliascope.training.jobs.errors import TrainingFailed, TrainingRefused, TrainingStopped, cause_in_words
from ciliascope.training.jobs.held_out import (
    compare_new_model,
    compare_with_matched_control,
    excluded_seen_by_base,
    score_baseline,
    with_comparison,
)
from ciliascope.training.jobs.nnunet_installation import installed_nnunet
from ciliascope.training.jobs.run_directory import RunDirectory, write_state
from ciliascope.training.jobs.supervision import TrainingProgress, parse_nnunet_log
from ciliascope.training.nnunet.dataset_export import write_markers_by_case

NEW_MODEL_TRAINER = "nnUNetTrainerCiliaScope"
FINE_TUNE_TRAINER = "nnUNetTrainerCiliaScopeFineTune"
CONFIGURATION = "2d"
CHECKPOINT_NAME = "checkpoint_final.pth"
NEW_MODEL_PLANS = "nnUNetPlans"
# The run's private nnU-Net dataset. It only has to differ from the base
# model's, whose plans are staged beside it.
RUN_DATASET_IDS = ("Dataset990_CiliaScopeRun", "Dataset991_CiliaScopeRun")
# Where a basal-body student run packs its matched control: beside the student's
# pack, never installed.
MATCHED_CONTROL_PACK_DIRNAME = "matched_control_pack"
# A new model's channels are named by the roles the cilium runner feeds by.
NEW_MODEL_CHANNEL_ROLES = (("dapi", "nucleus"), ("arl13b", "cilium"))
# How often the trainer writes checkpoint_latest, which bounds how many epochs
# a stop costs: every epoch for a short run, every tenth for a long one, where
# a ~470 MB checkpoint per epoch would be most of the run's disk traffic.
SHORT_RUN_EPOCHS = 100


def save_every_for(epochs: int) -> int:
    """Epochs between ``checkpoint_latest`` writes: 1 below ``SHORT_RUN_EPOCHS`` epochs, else 10."""
    return 1 if epochs < SHORT_RUN_EPOCHS else 10


@dataclass(frozen=True)
class CiliumJobResult:
    """Outputs of a finished cilium run: installed ``profile_id``, ``model_pack/`` path,
    ``run_record.yaml`` path, and optional held-out comparison.
    """

    profile_id: str
    pack_dir: Path
    record_path: Path
    held_out_comparison: HeldOutSummary | None = None


@dataclass(frozen=True)
class _Base:
    profile_id: str
    display_name: str
    pack_dir: Path
    model_folder: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    channel_roles: tuple[tuple[str, str], ...]  # (dataset channel name, role) in channel order
    spacing_um: float
    target_plans_identifier: str
    lineage: TrainingLineage | None


def _resolve_base(job: TrainingJob) -> _Base:
    """Resolve and verify the base model before writing run files, checking its weights
    digest and weights-only unpickling so refused bases fail before baseline scoring
    or export.
    """

    from ciliascope.training.nnunet.checkpoint_reading import (
        UntrustedCheckpointRefused,
        load_checkpoint_weights_only,
    )

    base = resolve_cilium_base(job.start.base_profile_id)
    if base.checkpoint_sha256 != job.start.base_weights_sha256:
        raise TrainingRefused(
            f"{base.profile_id!r} holds weights {base.checkpoint_sha256[:12]}, not the "
            f"{job.start.base_weights_sha256[:12]} the job names"
        )
    try:
        load_checkpoint_weights_only(base.checkpoint_path)
    except UntrustedCheckpointRefused as error:
        raise TrainingRefused(f"{base.profile_id!r} cannot be fine-tuned from: {error}") from error
    return base


def resolve_cilium_base(profile_id: str, *, verify_hashes: bool = True) -> _Base:
    """Resolve an installed nnU-Net cilium model as a fine-tuning base, verifying its
    artifact digests when ``verify_hashes`` is true.

    Raises ``TrainingRefused`` if unknown, unavailable, unreadable, not an nnU-Net
    cilium model, anisotropically spaced in-plane, or lacking exactly one nucleus and
    one cilium channel. Derives ``spacing_um`` from the plans and
    ``target_plans_identifier`` as ``cs_base_<plans_sha256[:8]>``.
    """

    from ciliascope.contracts.model_profiles import NNUNET_CILIUM_RUNNER_ID
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        validate_nnunet_cilium_artifact,
    )
    from ciliascope.inference.profiles.model_profile_store import ProfileUnknown, resolve_profile

    try:
        profile = resolve_profile("cilium", profile_id, include_annotation_assist=True)
    except ProfileUnknown as error:
        raise TrainingRefused(f"no installed cilium model has id {profile_id!r}") from error
    if profile.runner_id != NNUNET_CILIUM_RUNNER_ID or profile.model_dir is None:
        raise TrainingRefused(
            f"{profile.profile_id!r} is a {profile.model_family} model; a cilium fine-tune starts from an "
            "nnU-Net cilium model"
        )
    if profile.unavailable_reasons:
        raise TrainingRefused(f"{profile.profile_id!r} cannot be used: {'; '.join(profile.unavailable_reasons)}")
    try:
        artifact = validate_nnunet_cilium_artifact(profile.model_dir, verify_hashes=verify_hashes)
    except Exception as error:  # a damaged or partly copied model is a reason, not a crash
        raise TrainingRefused(f"{profile.profile_id!r} cannot be read: {cause_in_words(error)}") from error
    manifest = artifact.manifest
    plans = read_yaml_document(artifact.model_folder / "plans.json")
    spacing = plans["configurations"][manifest.nnunet_configuration]["spacing"]
    if len(set(float(value) for value in spacing[-2:])) != 1:
        raise TrainingRefused(f"{profile.profile_id!r} plans an anisotropic in-plane spacing {spacing}")
    # The cilium runner feeds exactly a nucleus plane and a cilium plane, so a
    # base with any other input layout cannot be fine-tuned from packages.
    if (len(manifest.channel_order) != 2 or manifest.nucleus_role not in manifest.channel_order
            or manifest.cilium_role not in manifest.channel_order):
        raise TrainingRefused(
            f"{profile.profile_id!r} takes the inputs {list(manifest.channel_order)}; a fine-tune needs a base "
            "whose inputs are one nucleus and one cilium channel"
        )
    roles = tuple((name, "nucleus" if name == manifest.nucleus_role else "cilium")
                  for name in manifest.channel_order)
    profile_file = profile.model_dir / "profile.yaml"
    base_lineage = (ModelProfileEntry.from_dict(read_yaml_document(profile_file)).lineage
                    if profile_file.is_file() else None)
    return _Base(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        pack_dir=Path(profile.model_dir),
        model_folder=artifact.model_folder,
        checkpoint_path=artifact.checkpoint_path,
        checkpoint_sha256=artifact.checkpoint_sha256,
        channel_roles=roles,
        spacing_um=float(spacing[-1]),
        target_plans_identifier="cs_base_" + sha256_of_file(artifact.model_folder / "plans.json")[:8],
        lineage=base_lineage,
    )


def _run_dataset_id(base: _Base | None) -> str:
    if base is not None and base.model_folder.parent.name == RUN_DATASET_IDS[0]:
        return RUN_DATASET_IDS[1]
    return RUN_DATASET_IDS[0]


def _latest_epoch(fold_dir: Path, epochs: int):
    """The epoch a continued run would start from; ``epochs`` once training finished."""

    def read() -> int | None:
        # A run whose schedule finished (nnU-Net then removes checkpoint_latest)
        # needs no more training, only packing.
        if (fold_dir / CHECKPOINT_NAME).is_file():
            return epochs
        latest = fold_dir / "checkpoint_latest.pth"
        if not latest.is_file():
            return None
        from ciliascope.training.nnunet.checkpoint_reading import load_checkpoint_weights_only

        # Memory-mapped, so only the epoch counter is read from a checkpoint of
        # several hundred megabytes; one cut off mid-write raises here, and one
        # holding an object outside the weights-only allowlist is refused.
        checkpoint = load_checkpoint_weights_only(latest)
        return int(checkpoint["current_epoch"])

    return read


def run_cilium_job(
    job: TrainingJob,
    run: RunDirectory,
    *,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    continue_training: bool = False,
) -> CiliumJobResult:
    """Train and install a 2-D nnU-Net on fold all. Its patch Dice measures training
    fit. Only the separate held-out comparison estimates generalization.

    Fine-tuning keeps the base plans and spacing. The basal-body recipe distills a
    three-channel teacher into a two-channel student. Resume requires matching code
    and reuses the exported data and latest checkpoint.
    """
    if job.seed is None or job.device is None:
        raise TrainingRefused("the run's job must carry its resolved seed and device")
    write_state(run, status="running", phase="check")
    checked = check_packages(job)
    refuse_installed_name(job)
    base = None if job.start is None else _resolve_base(job)
    excluded = excluded_seen_by_base(checked, None if base is None else base.lineage)
    base_model = None if base is None else ScoredModel("cilium", base.profile_id, str(base.pack_dir))
    remaining_seconds(job, run)
    code, code_problem = run_code_provenance(run, continue_training=continue_training)
    try:
        installation = installed_nnunet()
    except RuntimeError as error:
        raise TrainingRefused(str(error)) from error
    if job.recipe == BASAL_BODY_STUDENT_RECIPE:
        return _run_basal_body_student(job, run, checked, installation, code, code_problem, excluded,
                                       progress=progress, cancel=cancel, continue_training=continue_training)
    dataset_id = _run_dataset_id(base)
    channel_roles = base.channel_roles if base is not None else NEW_MODEL_CHANNEL_ROLES
    channel_names = tuple(name for name, _ in channel_roles)
    trainer = NEW_MODEL_TRAINER if base is None else FINE_TUNE_TRAINER
    plans_identifier = NEW_MODEL_PLANS if base is None else base.target_plans_identifier

    work = run.work_dir
    # The run's dataset names each image by its image key, so images that
    # share a sample id export as separate nnU-Net cases.
    entries = [
        DatasetEntry.from_sample_package(sample, package_dir=path, image_key=image_key)
        for image_key, (path, sample, _) in zip(checked.image_keys, checked.packages, strict=True)
    ]
    dataset = DatasetManifest(
        dataset_id="training-run", entries=entries, named_by=NAMED_BY_IMAGE_KEY, root_dir=None
    )
    split = SplitManifest(dataset_id="training-run", strategy="training_job", group_field=None, assignments=[
        SplitAssignment(name="all", train_ids=list(checked.training_keys), val_ids=list(checked.held_out_keys))])
    markers_by_case = {
        image_key: tuple(roles[role] for _, role in channel_roles)
        for image_key, (_, _, roles) in zip(checked.image_keys, checked.packages, strict=True)
    }
    if not continue_training:
        dataset.write_yaml(work / "dataset.yaml")
        split.write_yaml(work / "split.yaml")
        write_markers_by_case(work / "markers_by_case.yaml", markers_by_case)

    results_dir = work / "nnUNet_results"
    model_folder = results_dir / dataset_id / f"{trainer}__{plans_identifier}__{CONFIGURATION}"
    runtime_metadata = work / "runtime.yaml"
    executables = installation.executables
    budget = remaining_seconds(job, run)
    args = [
        "--dataset-manifest", work / "dataset.yaml",
        "--split-manifest", work / "split.yaml",
        "--fold-assignment", "all",
        "--train-fold-index", "all",
        "--nnunet-dataset-id", dataset_id,
        "--nnunet-results-dir", results_dir,
        "--runtime-metadata", runtime_metadata,
        "--nnunet-source-tree-sha256", installation.source_tree_sha256,
        "--nnunet-package-version", installation.package_version,
        "--plan-and-preprocess-executable", executables["nnUNetv2_plan_and_preprocess"][0],
        "--plan-and-preprocess-executable-sha256", executables["nnUNetv2_plan_and_preprocess"][1],
        "--train-executable", executables["nnUNetv2_train"][0],
        "--train-executable-sha256", executables["nnUNetv2_train"][1],
        "--nnunet-configuration", CONFIGURATION,
        "--trainer-name", trainer,
        "--plans-identifier", plans_identifier,
        "--allow-mixed-spacing",
        "--checkpoint-filename", CHECKPOINT_NAME,
        "--device", job.device,
        "--num-processes-preprocessing", max(1, min(4, os.cpu_count() or 1)),
        "--num-processes-segmentation-export", 1,
        "--seed", job.seed,
        "--phase-file", run.phase_path,
        "--subprocess-timeout-seconds", child_seconds(budget),
        "--channel-markers-by-case", work / "markers_by_case.yaml",
    ]
    for name in channel_names:
        args += ["--channel-marker-id", name]
    peak_lr, warmup = NNUNET_NEW_MODEL_PEAK_LR, NNUNET_NEW_MODEL_WARMUP_EPOCHS
    settings = {"CILIASCOPE_MAX_EPOCHS": job.epochs, "CILIASCOPE_SAVE_EVERY": save_every_for(job.epochs)}
    if base is not None:
        peak_lr, warmup = job.start.peak_lr, job.start.warmup_epochs
        args += [
            "--transfer-plans-from", base.model_folder,
            "--target-plans-identifier", base.target_plans_identifier,
            "--extract-fingerprint-executable", executables["nnUNetv2_extract_fingerprint"][0],
            "--extract-fingerprint-executable-sha256", executables["nnUNetv2_extract_fingerprint"][1],
            "--preprocess-executable", executables["nnUNetv2_preprocess"][0],
            "--preprocess-executable-sha256", executables["nnUNetv2_preprocess"][1],
        ]
        settings["CILIASCOPE_FINETUNE_FROM"] = base.checkpoint_path
        settings["CILIASCOPE_FINETUNE_HEADS"] = job.start.heads
    settings["CILIASCOPE_PEAK_LR"] = peak_lr
    settings["CILIASCOPE_WARMUP_EPOCHS"] = warmup
    if continue_training:
        args.append("--continue-training")
    if budget is not None:
        args += ["--max-total-seconds", child_seconds(budget)]

    trained = (model_folder / "fold_all" / CHECKPOINT_NAME).is_file()
    if not trained:
        if not continue_training:
            score_baseline(job, run, checked, base_model, excluded, progress=progress, cancel=cancel)
            _stop_if_cancelled_before_training(run, cancel)
        write_state(run, status="running", phase="train" if continue_training else "export")
        supervise_child(
            child_command("ciliascope.training.nnunet.training_runner", args),
            run=run, job=job, env=base_environment({key: str(value) for key, value in settings.items()}),
            progress=progress, cancel=cancel, log_root=results_dir, log_pattern="training_log_*.txt",
            log_parser=parse_nnunet_log, cumulative_log_seconds=False, run_name="nnunet-training",
            resumable_epoch=_latest_epoch(model_folder / "fold_all", job.epochs),
        )
    try:
        return _pack_and_install(job, run, checked, base, installation, channel_roles, trainer, plans_identifier,
                                 model_folder, runtime_metadata, code, code_problem, progress, peak_lr, warmup,
                                 held_out=(base_model, excluded, cancel), save_every=save_every_for(job.epochs))
    except TrainingFailed:
        raise
    except Exception as error:
        _record_pack_failure(job, run, error)


def _record_pack_failure(job: TrainingJob, run: RunDirectory, error: Exception):
    """The schedule finished; packing or installing failed, which a resume repeats without training."""

    from ciliascope.training.jobs.run_directory import read_state

    phase = read_state(run).get("phase")
    reason = "the trained model could not be packed or installed"
    write_state(run, status="failed", phase=phase, detail=reason, error=error,
                resumable_from_epoch=job.epochs)
    raise TrainingFailed(f"{reason}: {error}", run_dir=run.root, reason=reason) from error


def _pack_and_install(job, run, checked, base, installation, channel_roles, trainer, plans_identifier,
                      model_folder, runtime_metadata, code, code_problem, progress, peak_lr, warmup,
                      held_out, *, save_every, recipe_record=None, how_trained=None,
                      matched_control: ScoredModel | None = None) -> CiliumJobResult:

    # The worker records its export beside its runtime metadata; a continued
    # run reads the record the first run wrote.
    export = read_yaml_document(runtime_metadata.with_name("dataset_export.yaml"))
    if progress is not None:
        progress(TrainingProgress(phase="pack", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="pack")
    if run.pack_dir.exists():
        # A pack left by an earlier attempt that failed to install is rebuilt.
        shutil.rmtree(run.pack_dir)
    lineage = _lineage(job, export, channel_roles, base, trainer, plans_identifier, code)
    pixel_sizes = {
        image_key: float(sample.pixel_size_um)
        for image_key, (_, sample, _) in zip(checked.image_keys, checked.packages, strict=True)
    }
    training_domain = _training_domain(lineage, checked.training_keys, pixel_sizes)
    if how_trained is None:
        how_trained = f"fine-tuned from {base.display_name}" if base is not None else "trained from scratch"
    intended_use = f"nnU-Net v2 2D cilium segmentation, {how_trained} for {job.epochs} epochs."
    pack = build_nnunet_cilium_pack(
        model_folder=model_folder, out_dir=run.pack_dir, profile_id=job.profile_id(),
        display_name=job.model_name, fold="all", nnunet_package_version=installation.package_version,
        intended_use=intended_use, training_domain=training_domain,
        training_commit=None if code is None else code.training_commit_sha,
        nucleus_role=next(name for name, role in channel_roles if role == "nucleus"),
        cilium_role=next(name for name, role in channel_roles if role == "cilium"),
        checkpoint_name=CHECKPOINT_NAME, lineage=lineage,
        # The training runner's record of the run: the pack reads from it
        # which auxiliary heads the trainer was given, none for these trainers.
        training_record=runtime_metadata,
    )
    # The packed model scores the held-out images before it is installed, so
    # the installed profile carries the comparison from the start.
    base_model, excluded, cancel = held_out
    new_model = ScoredModel("cilium", job.profile_id(), str(pack.pack_dir))
    summary = compare_new_model(job, run, checked, new_model, base_model, excluded, progress=progress, cancel=cancel)
    if recipe_record is not None:
        recipe_record = {**recipe_record, "held_out_matched_control": None if matched_control is None else (
            compare_with_matched_control(job, run, checked, new_model, matched_control, excluded,
                                         progress=progress, cancel=cancel))}
    if summary is not None:
        from dataclasses import replace

        write_yaml(pack.pack_dir / "profile.yaml",
                   replace(pack.entry, lineage=with_comparison(lineage, summary)).to_dict())
    if progress is not None:
        progress(TrainingProgress(phase="register", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="register")
    from ciliascope.inference.profiles.trained_model_registry import register_cilium_artifact

    try:
        entry = register_cilium_artifact(pack.pack_dir, replace_existing=False)
    except FileExistsError as error:
        reason = "an installed model already has this model's id"
        write_state(run, status="failed", phase="register", detail=reason, error=error,
                resumable_from_epoch=job.epochs)
        raise TrainingFailed(f"the trained model could not be installed: {error}", run_dir=run.root,
                             reason=reason) from error

    # A resumed run writes one log per start; together, in the order written,
    # they cover the whole run. An epoch cut off by a stop and trained again
    # after the resume is counted once, from its completed record.
    records_by_epoch = {}
    for log in sorted((model_folder / "fold_all").glob("training_log_*.txt"), key=lambda path: path.stat().st_mtime):
        for record in parse_nnunet_log(log.read_text(encoding="utf-8", errors="replace")):
            if record.train_loss is not None:
                records_by_epoch[record.epoch] = record
    log_records = [records_by_epoch[epoch] for epoch in sorted(records_by_epoch)]
    last_dice = next((r.pseudo_dice for r in reversed(log_records) if r.pseudo_dice is not None), None)
    write_yaml(run.record_path, {
        "job": job.to_dict(),
        "seed": job.seed,
        "profile_id": entry.profile_id,
        "pack_dir": str(pack.pack_dir),
        "packed_checkpoint_sha256": pack.checkpoint_sha256,
        "trainer": trainer,
        "plans_identifier": plans_identifier,
        "peak_lr": peak_lr,
        "warmup_epochs": warmup,
        # The checkpoint cadence, where the run sets it: the basal-body recipe's
        # trainers keep nnU-Net's own, which the run neither sets nor reads.
        **({} if save_every is None else {"save_every": save_every}),
        "nnunet": installation.to_dict(),
        "base": None if base is None else {
            "profile_id": base.profile_id, "checkpoint_sha256": base.checkpoint_sha256,
            "spacing_um": base.spacing_um, "heads": job.start.heads,
        },
        "images": [
            {
                "sample_id": case["sample_id"],
                "image_key": case["case_id"],
                "marker_ids": case.get("marker_ids", []),
                "plane_sha256s": case.get("plane_sha256s", []),
                "pixel_size_um": pixel_sizes[case["case_id"]],
                **({} if base is None else {
                    "native_to_target_spacing_ratio": pixel_sizes[case["case_id"]] / base.spacing_um}),
            }
            for case in export["cases"]
        ],
        "held_out": [
            {
                "sample_id": case["sample_id"],
                "image_key": case["case_id"],
                "plane_sha256s": case.get("plane_sha256s", []),
            }
            for case in export.get("held_out_cases", [])
        ],
        "evaluation_grouping": job.evaluation.grouping_key,
        "held_out_image_keys_excluded_seen_by_base": list(excluded),
        "held_out_comparison": None if summary is None else summary.to_dict(),
        "epochs_logged": len(log_records),
        "pseudo_dice_on_training_patches": None if last_dice is None else list(last_dice),
        "runtime_metadata": str(runtime_metadata),
        "code_provenance_unresolved": code_problem,
        **({} if recipe_record is None else dict(recipe_record)),
    })
    write_state(run, status="finished", phase="register")
    return CiliumJobResult(profile_id=entry.profile_id, pack_dir=pack.pack_dir, record_path=run.record_path,
                           held_out_comparison=summary)


def _stage_model_folder(stage_dir: Path, arm) -> Path:
    return (stage_dir / "nnUNet_results" / arm.nnunet_dataset_id
            / f"{arm.trainer_name}__{arm.plans_identifier}__{arm.configuration}")


def _stage_runner_args(stage, stage_dir: Path, *, work: Path, markers_path: Path, installation, job: TrainingJob,
                       run: RunDirectory, budget: float | None, preprocessed_root: Path | None = None,
                       prepare_only: bool = False, continue_training: bool = False) -> list:
    """Build ``training_runner`` CLI arguments for one ``basal_body_student`` stage on
    fold ``all`` with mixed-spacing export and arm-defined planner, plans, markers,
    and auxiliary targets.
    """

    arm = stage.arm
    executables = installation.executables
    args = [
        "--dataset-manifest", work / "dataset.yaml",
        "--split-manifest", work / "split.yaml",
        "--fold-assignment", "all",
        "--train-fold-index", "all",
        "--nnunet-dataset-id", arm.nnunet_dataset_id,
        "--nnunet-results-dir", stage_dir / "nnUNet_results",
        "--runtime-metadata", stage_dir / "runtime.yaml",
        "--nnunet-source-tree-sha256", installation.source_tree_sha256,
        "--nnunet-package-version", installation.package_version,
        "--plan-and-preprocess-executable", executables["nnUNetv2_plan_and_preprocess"][0],
        "--plan-and-preprocess-executable-sha256", executables["nnUNetv2_plan_and_preprocess"][1],
        "--train-executable", executables["nnUNetv2_train"][0],
        "--train-executable-sha256", executables["nnUNetv2_train"][1],
        "--nnunet-configuration", arm.configuration,
        "--trainer-name", arm.trainer_name,
        "--plans-identifier", arm.plans_identifier,
        "--allow-mixed-spacing",
        "--checkpoint-filename", CHECKPOINT_NAME,
        "--device", job.device,
        "--num-processes-preprocessing", max(1, min(4, os.cpu_count() or 1)),
        "--num-processes-segmentation-export", 1,
        "--seed", job.seed,
        "--phase-file", run.phase_path,
        "--subprocess-timeout-seconds", child_seconds(budget),
        "--channel-markers-by-case", markers_path,
    ]
    if arm.planner is not None:
        args += ["--planner", arm.planner]
    for marker in stage.channel_marker_ids:
        args += ["--channel-marker-id", marker]
    if stage.export_auxiliary_targets:
        args.append("--export-auxiliary-targets")
    if preprocessed_root is not None:
        args += ["--nnunet-preprocessed-dir", preprocessed_root, "--skip-plan-if-preprocessed"]
    if prepare_only:
        args.append("--prepare-only")
    if continue_training:
        args.append("--continue-training")
    if budget is not None:
        args += ["--max-total-seconds", child_seconds(budget)]
    return args


def _training_image_scores(*model_folders: Path) -> dict[str, object]:
    """Record fold-``all`` ``checkpoint_best.pth`` and selection-panel paths with
    ``used=False`` so scores computed on training images are never misread as
    validation.
    """

    from ciliascope.training.nnunet.aux_held_out_scoring import SELECTION_PANEL_FILE

    files = [
        str(path)
        for folder in model_folders
        for path in (folder / "fold_all" / "checkpoint_best.pth", folder / "fold_all" / SELECTION_PANEL_FILE)
        if path.is_file()
    ]
    return {
        "files": files,
        "scored_on": "the training images: nnU-Net's fold all validates on the images it trains on",
        "used": False,
    }


def _basal_body_markers(checked) -> dict[str, tuple[int, str]]:
    """Each image's basal-body marker channel, by image key, as ``(plane index, marker id)``."""

    from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers
    from ciliascope.training.nnunet.basal_body_distillation.recipe import basal_body_marker_channel

    local = local_declared_markers()
    markers = {}
    for image_key, (path, sample, _) in zip(checked.image_keys, checked.packages, strict=True):
        try:
            library = package_declared_markers(local, sample, path).library
            channel = basal_body_marker_channel(sample.sample_id, sample.channels, library)
        except ValueError as error:
            raise TrainingRefused(str(error)) from error
        markers[image_key] = (int(channel.index), channel.marker_id)
    return markers


def _run_basal_body_student(job, run, checked, installation, code, code_problem, excluded, *, progress, cancel,
                            continue_training) -> CiliumJobResult:
    """Execute the ``basal_body_student`` pipeline: train 3-channel teacher, prepare
    student grid, precompute teacher logits, train optional matched control and
    2-channel student, then pack and install. Completed stages are skipped on resume.
    Interrupted training resumes from its latest checkpoint, while partial
    preparation or logit stores are deleted and rebuilt.
    """

    from ciliascope.training.nnunet.basal_body_distillation.recipe import (
        CONTROL_ARM_NAME,
        STUDENT_ARM_NAME,
        TEACHER_ARM_NAME,
        basal_body_input_slot,
        basal_body_student_stages,
        matched_control_stage,
        stage_case_markers,
        teacher_logit_command,
        teacher_store_sha256,
    )
    from ciliascope.training.nnunet.teacher_logit_store import read_teacher_logit_manifest
    from ciliascope.training.nnunet.training_runner import DATASET_EXPORT_RECORD_NAME, PREPROCESSED_RECORD_NAME

    if code is None:
        raise TrainingRefused(
            "the basal_body_student recipe records, with the teacher's logits, the identity of the code that "
            f"trained the teacher, and the running CiliaSCOPE's identity could not be resolved: {code_problem}"
        )
    # The code's git commit where it has one; installed without git, the digest of its source.
    teacher_code = code.training_commit_sha or code.code_fingerprint
    basal_markers = _basal_body_markers(checked)
    teacher, student = basal_body_student_stages(job.epochs)
    control = matched_control_stage(job.epochs) if job.with_control else None
    work = run.work_dir
    teacher_dir, grid_dir, student_dir = work / "teacher", work / "student_grid", work / "student"
    control_dir = work / "control"
    store_dir = student_dir / "teacher_logits"
    teacher_markers_path = work / "teacher_markers_by_case.yaml"
    student_markers_path = work / "student_markers_by_case.yaml"
    control_markers_path = work / "control_markers_by_case.yaml"
    marker_files = [(teacher, teacher_markers_path), (student, student_markers_path)]
    if control is not None:
        marker_files.append((control, control_markers_path))
    if not continue_training:
        entries = [
            DatasetEntry.from_sample_package(sample, package_dir=path, image_key=image_key)
            for image_key, (path, sample, _) in zip(checked.image_keys, checked.packages, strict=True)
        ]
        DatasetManifest(dataset_id="training-run", entries=entries, named_by=NAMED_BY_IMAGE_KEY,
                        root_dir=None).write_yaml(work / "dataset.yaml")
        SplitManifest(dataset_id="training-run", strategy="training_job", group_field=None, assignments=[
            SplitAssignment(name="all", train_ids=list(checked.training_keys),
                            val_ids=list(checked.held_out_keys))]).write_yaml(work / "split.yaml")
        for stage, path in marker_files:
            write_markers_by_case(path, {
                image_key: stage_case_markers(stage, roles, basal_markers[image_key][1])
                for image_key, (_, _, roles) in zip(checked.image_keys, checked.packages, strict=True)
            })
        score_baseline(job, run, checked, None, excluded, progress=progress, cancel=cancel)
        _stop_if_cancelled_before_training(run, cancel)

    teacher_folder = _stage_model_folder(teacher_dir, teacher.arm)
    student_folder = _stage_model_folder(student_dir, student.arm)
    control_folder = None if control is None else _stage_model_folder(control_dir, control.arm)

    def teacher_trained() -> int:
        # Every step after the teacher's training starts from the trained teacher.
        return job.epochs

    def supervise(command, *, log_root, run_name, resumable_epoch, env):
        supervise_child(
            command, run=run, job=job, env=base_environment(env),
            progress=progress, cancel=cancel, log_root=log_root, log_pattern="training_log_*.txt",
            log_parser=parse_nnunet_log, cumulative_log_seconds=False, run_name=run_name,
            resumable_epoch=resumable_epoch,
        )

    def runner(stage, stage_dir, markers_path, **options):
        return child_command("ciliascope.training.nnunet.training_runner", _stage_runner_args(
            stage, stage_dir, work=work, markers_path=markers_path, installation=installation, job=job,
            run=run, budget=remaining_seconds(job, run), **options))

    if not (teacher_folder / "fold_all" / CHECKPOINT_NAME).is_file():
        resume = continue_training and (teacher_dir / DATASET_EXPORT_RECORD_NAME).is_file()
        write_state(run, status="running", phase="train" if resume else "export")
        supervise(runner(teacher, teacher_dir, teacher_markers_path, continue_training=resume),
                  log_root=teacher_dir / "nnUNet_results", run_name="nnunet-teacher-training",
                  resumable_epoch=_latest_epoch(teacher_folder / "fold_all", job.epochs),
                  env=teacher.trainer_environment())

    if not (grid_dir / PREPROCESSED_RECORD_NAME).is_file():
        # Preparing trains nothing, so one cut off part-way is prepared again.
        shutil.rmtree(grid_dir, ignore_errors=True)
        supervise(runner(student, grid_dir, student_markers_path, prepare_only=True),
                  log_root=grid_dir, run_name="nnunet-student-preparation",
                  resumable_epoch=teacher_trained, env=student.trainer_environment())
    grid_preprocessed = grid_dir / "nnUNet_preprocessed"

    try:
        read_teacher_logit_manifest(store_dir)
    except KeyError:
        shutil.rmtree(store_dir, ignore_errors=True)
        write_yaml(run.phase_path, {"phase": "teacher_logits"})
        write_state(run, status="running", phase="teacher_logits")
        supervise(
            teacher_logit_command(
                python=sys.executable, teacher_model_folder=teacher_folder, teacher_fold="all",
                teacher_preprocessed_dataset_dir=(teacher_dir / "nnUNet_preprocessed"
                                                  / teacher.arm.nnunet_dataset_id),
                student_preprocessed_dataset_dir=grid_preprocessed / student.arm.nnunet_dataset_id,
                store_dir=store_dir, teacher_arm=TEACHER_ARM_NAME, training_commit=teacher_code,
                device=job.device,
            ),
            log_root=store_dir, run_name="teacher-logits", resumable_epoch=teacher_trained, env={},
        )

    if control is not None and not (control_folder / "fold_all" / CHECKPOINT_NAME).is_file():
        # The control trains from the student's preprocessed images, so the two
        # networks see identical inputs; it reads no teacher logits.
        resume = continue_training and (control_dir / DATASET_EXPORT_RECORD_NAME).is_file()
        write_state(run, status="running", phase="train" if resume else "export")
        supervise(runner(control, control_dir, control_markers_path, preprocessed_root=grid_preprocessed,
                         continue_training=resume),
                  log_root=control_dir / "nnUNet_results", run_name="nnunet-control-training",
                  resumable_epoch=_latest_epoch(control_folder / "fold_all", job.epochs),
                  env=control.trainer_environment())

    if not (student_folder / "fold_all" / CHECKPOINT_NAME).is_file():
        resume = continue_training and (student_dir / DATASET_EXPORT_RECORD_NAME).is_file()
        write_state(run, status="running", phase="train" if resume else "export")
        supervise(runner(student, student_dir, student_markers_path, preprocessed_root=grid_preprocessed,
                         continue_training=resume),
                  log_root=student_dir / "nnUNet_results", run_name="nnunet-student-training",
                  resumable_epoch=_latest_epoch(student_folder / "fold_all", job.epochs),
                  env=student.trainer_environment(store_dir))

    teacher_record = read_yaml_document(teacher_dir / "runtime.yaml")
    teacher_export = read_yaml_document(teacher_dir / DATASET_EXPORT_RECORD_NAME)
    slot = basal_body_input_slot(teacher.arm)
    by_key = dict(zip(checked.image_keys, checked.packages, strict=True))
    recipe_record = {
        "recipe": BASAL_BODY_STUDENT_RECIPE,
        "teacher": {
            "arm": TEACHER_ARM_NAME,
            "trainer": teacher.arm.trainer_name,
            "plans_identifier": teacher.arm.plans_identifier,
            "model_folder": str(teacher_folder),
            "code_identity": teacher_code,
            "checkpoint_sha256": teacher_record["checkpoint_sha256"],
            "runtime_metadata": str(teacher_dir / "runtime.yaml"),
            "trainer_environment": teacher.trainer_environment(),
        },
        "student": {
            "arm": STUDENT_ARM_NAME,
            "trainer_environment": student.trainer_environment(store_dir),
        },
        # The student is packed from, and the teacher's logits are taken from,
        # each training's final checkpoint, as a supervised cilium run packs
        # its final checkpoint.
        "packed_checkpoint": CHECKPOINT_NAME,
        "teacher_logits_checkpoint": CHECKPOINT_NAME,
        "scores_on_training_images": _training_image_scores(
            teacher_folder, student_folder, *(() if control_folder is None else (control_folder,))),
        "matched_control": None,
        "teacher_logits_store": str(store_dir),
        "teacher_logits_store_sha256": teacher_store_sha256(store_dir),
        # Each training image's basal-body marker as the teacher read it: the
        # package plane the export selected and the marker it carries.
        "basal_body_markers": [
            {
                "sample_id": case["sample_id"],
                "image_key": case["case_id"],
                "marker_id": case["marker_ids"][slot],
                "plane_index": basal_markers[case["case_id"]][0],
                "sample_package": str(by_key[case["case_id"]][0]),
            }
            for case in teacher_export["cases"]
        ],
    }
    teacher_markers = ", ".join(sorted({entry["marker_id"] for entry in recipe_record["basal_body_markers"]}))
    try:
        matched_control = None
        if control is not None:
            matched_control = _pack_matched_control(job, run, checked, installation, control, control_folder,
                                                    control_dir, code)
            recipe_record["matched_control"] = {
                "arm": CONTROL_ARM_NAME,
                "trainer": control.arm.trainer_name,
                "plans_identifier": control.arm.plans_identifier,
                "model_folder": str(control_folder),
                "runtime_metadata": str(control_dir / "runtime.yaml"),
                "trainer_environment": control.trainer_environment(),
                "pack_dir": matched_control.location,
                "packed_checkpoint": str(_packed_checkpoint(Path(matched_control.location), control_folder)),
                "packed_checkpoint_sha256": sha256_of_file(
                    _packed_checkpoint(Path(matched_control.location), control_folder)),
                "installed": False,
            }
        return _pack_and_install(
            job, run, checked, None, installation, NEW_MODEL_CHANNEL_ROLES, student.arm.trainer_name,
            student.arm.plans_identifier, student_folder, student_dir / "runtime.yaml", code, code_problem,
            progress, NNUNET_NEW_MODEL_PEAK_LR, NNUNET_NEW_MODEL_WARMUP_EPOCHS,
            held_out=(None, excluded, cancel), save_every=None, recipe_record=recipe_record,
            how_trained=("trained from scratch by distillation from a three-channel teacher reading the "
                         f"basal-body marker ({teacher_markers})"),
            matched_control=matched_control,
        )
    except TrainingFailed:
        raise
    except Exception as error:
        _record_pack_failure(job, run, error)


def _packed_checkpoint(pack_dir: Path, model_folder: Path) -> Path:
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import NNUNET_RESULTS_DIRNAME

    return (pack_dir / NNUNET_RESULTS_DIRNAME / model_folder.parent.name / model_folder.name / "fold_all"
            / CHECKPOINT_NAME)


def _pack_matched_control(job, run, checked, installation, control, control_folder, control_dir,
                          code) -> ScoredModel:
    """Pack the trained matched control in the run folder, where it is scored and kept, never installed."""

    from ciliascope.training.nnunet.training_runner import DATASET_EXPORT_RECORD_NAME

    pack_dir = run.root / MATCHED_CONTROL_PACK_DIRNAME
    if pack_dir.exists():
        # A pack left by an earlier attempt whose packing or installing failed is rebuilt.
        shutil.rmtree(pack_dir)
    export = read_yaml_document(control_dir / DATASET_EXPORT_RECORD_NAME)
    lineage = _lineage(job, export, NEW_MODEL_CHANNEL_ROLES, None, control.arm.trainer_name,
                       control.arm.plans_identifier, code)
    pixel_sizes = {
        image_key: float(sample.pixel_size_um)
        for image_key, (_, sample, _) in zip(checked.image_keys, checked.packages, strict=True)
    }
    profile_id = f"{job.profile_id()}-matched-control"
    build_nnunet_cilium_pack(
        model_folder=control_folder, out_dir=pack_dir, profile_id=profile_id,
        display_name=f"{job.model_name} (matched control)", fold="all",
        nnunet_package_version=installation.package_version,
        intended_use=("nnU-Net v2 2D cilium segmentation: the matched control of the basal-body student, its "
                      f"two-channel network trained from scratch without distillation for {job.epochs} epochs, "
                      "kept to compare the student against; not installed."),
        training_domain=_training_domain(lineage, checked.training_keys, pixel_sizes),
        training_commit=None if code is None else code.training_commit_sha,
        nucleus_role=next(name for name, role in NEW_MODEL_CHANNEL_ROLES if role == "nucleus"),
        cilium_role=next(name for name, role in NEW_MODEL_CHANNEL_ROLES if role == "cilium"),
        checkpoint_name=CHECKPOINT_NAME, lineage=lineage, training_record=control_dir / "runtime.yaml",
    )
    return ScoredModel("cilium", profile_id, str(pack_dir))


def _stop_if_cancelled_before_training(run: RunDirectory, cancel: threading.Event | None) -> None:
    """A stop while the starting model was scored ends the run before anything was trained."""

    if cancel is None or not cancel.is_set():
        return
    detail = "stopped before training began; nothing was trained, so start the job again in a new run folder"
    write_state(run, status="stopped", phase="baseline", detail=detail)
    raise TrainingStopped(f"training {detail}", run_dir=run.root, resumable_from_epoch=None)


def _lineage(job, export, channel_roles, base, trainer, plans_identifier, code) -> TrainingLineage:
    roles = [role for _, role in channel_roles]
    markers: dict[str, set[str]] = {"nucleus": set(), "cilium": set()}
    training_planes: set[str] = set()
    for case in export["cases"]:
        for role, marker in zip(roles, case.get("marker_ids", []), strict=True):
            markers[role].add(marker)
        training_planes.update(case.get("plane_sha256s", []))
    held_out_planes = {digest for case in export.get("held_out_cases", []) for digest in case.get("plane_sha256s", [])}
    held_out = job.evaluation.mode == "held_out"
    return TrainingLineage(
        trainer=trainer,
        epochs=job.epochs,
        seed=job.seed,
        plans_identifier=plans_identifier,
        base_profile_id=None if base is None else base.profile_id,
        base_weights_sha256=None if base is None else base.checkpoint_sha256,
        markers_by_role={role: tuple(values) for role, values in markers.items()},
        training_plane_sha256s=tuple(sorted(training_planes)),
        selection_plane_sha256s=(),
        evaluation_mode=job.evaluation.mode,
        evaluation_grouping=job.evaluation.grouping_key if held_out else None,
        held_out_plane_sha256s=tuple(sorted(held_out_planes)) if held_out else (),
        code=code,
    )


def _training_domain(lineage: TrainingLineage, training_keys, pixel_sizes) -> str:
    sizes = sorted({round(pixel_sizes[image_key], 4) for image_key in training_keys})
    markers = ", ".join(f"{role} {'/'.join(values)}" for role, values in lineage.markers_by_role)
    return (f"{len(training_keys)} annotated images ({markers}); pixel sizes "
            f"{', '.join(f'{size:g}' for size in sizes)} um/px.")


__all__ = ["CiliumJobResult", "FINE_TUNE_TRAINER", "NEW_MODEL_TRAINER", "resolve_cilium_base", "run_cilium_job",
           "save_every_for"]
