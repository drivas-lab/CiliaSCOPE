"""Package checks, provenance and process supervision for training jobs."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.contracts.code_provenance import CodeProvenance
from ciliascope.contracts.sample_catalog import DatasetEntry
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.training_job import CILIUM_NNUNET, TrainingJob
from ciliascope.data.pixel_identity import selected_plane_sha256s
from ciliascope.io.package.image_key import package_image_key
from ciliascope.io.package.reader import (
    current_payload_fingerprint,
    load_sample_package,
    load_sample_payload,
)
from ciliascope.io.yaml_files import read_yaml_document, write_yaml
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.runtime.child_env import child_env_with_current_source_root
from ciliascope.runtime.process import run_supervised_process
from ciliascope.runtime.results import SupervisedInferenceError
from ciliascope.runtime.runtime_safety import MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS
from ciliascope.training.jobs.errors import TrainingFailed, TrainingRefused, TrainingStopped
from ciliascope.training.jobs.readiness import classify_packages
from ciliascope.training.jobs.run_directory import RunDirectory, read_phase, read_state, write_state
from ciliascope.training.jobs.supervision import (
    SILENCE_BUDGET_SECONDS,
    ProgressReporter,
    TrainingProgress,
    WorkTreeActivity,
)
from ciliascope.training.nnunet.checkpoint_reading import UntrustedCheckpointRefused

# The training worker's own children (the dataset export, nnU-Net's planner and
# trainer) are each bounded by the run's time limit, and never by more than the
# longest deadline a supervised training child accepts; the run's supervisor
# stops a silent run long before either.
UNBOUNDED_CHILD_SECONDS = MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS


def child_seconds(budget: float | None) -> float:
    """The bound handed to the worker's children for a run with ``budget`` seconds left."""

    return UNBOUNDED_CHILD_SECONDS if budget is None else min(float(budget), UNBOUNDED_CHILD_SECONDS)
_STDERR_TAIL_LINES = 40

ProgressCallback = Callable[[TrainingProgress], None]


@dataclass(frozen=True)
class CheckedPackages:
    """Loaded job packages split into training and held-out sets keyed by image key
    (distinguishing packages that share a ``sample_id``). ``image_keys`` aligns with
    ``packages``. ``training_keys``, ``held_out_keys``, and ``plane_sha256s`` all use
    image keys.
    """

    packages: tuple[tuple[Path, SamplePackage, Mapping[str, str]], ...]
    image_keys: tuple[str, ...]
    training_keys: tuple[str, ...]
    held_out_keys: tuple[str, ...]
    # The digests of the role-channel planes each image feeds the model.
    plane_sha256s: Mapping[str, tuple[str, ...]]

    def planes_of(self, image_keys) -> set[str]:
        return {digest for key in image_keys for digest in self.plane_sha256s[key]}

    def by_key(self) -> dict[str, tuple[Path, SamplePackage, Mapping[str, str]]]:
        return dict(zip(self.image_keys, self.packages, strict=True))

    def sample_ids_of(self, image_keys) -> tuple[str, ...]:
        """The sample ids of the packages holding ``image_keys``, in that order."""

        by_key = self.by_key()
        return tuple(by_key[key][1].sample_id for key in image_keys)


def role_planes(kind: str, sample: SamplePackage, package_dir: Path, roles: Mapping[str, str],
                marker_library) -> tuple[str, ...]:
    """The digests of the channel planes a ``kind`` model reads from the package, in role order."""

    if kind == CILIUM_NNUNET:
        from ciliascope.training.nnunet.dataset_export import _resolve_case_channel_plane_indices

        indices = _resolve_case_channel_plane_indices(
            sample.sample_id, sample.channels, tuple(roles[role] for role in sorted(roles)),
            marker_library=marker_library)
    else:
        from ciliascope.datasets.cpsam_nucleus_export import dapi_channel_index

        indices = (dapi_channel_index(sample, roles["nucleus"]),)
    return selected_plane_sha256s(np.asarray(load_sample_payload(package_dir).image), indices)


def group_value(sample: SamplePackage, package_dir: Path, key: str) -> str | None:
    """Return the image's group under ``key``, or ``None`` if unrecorded.

    ``source_lab`` names are normalized ignoring case and whitespace runs
    (:func:`~ciliascope.contracts.provenance.source_lab_group`) so spelling variants
    stay in one group.
    """

    from ciliascope.datasets.splits import _group_value as entry_group_value
    from ciliascope.training.jobs.grouping import IMAGE_KEY, PREFIX_KEY, acquisition_prefix

    if key == IMAGE_KEY:
        return package_image_key(package_dir)
    if key == PREFIX_KEY:
        return acquisition_prefix(sample.sample_id)
    value = entry_group_value(DatasetEntry.from_sample_package(sample, package_dir=package_dir), key)
    return None if value is None else str(value)


def _refuse_group_leak(job: TrainingJob, loaded, image_keys, held_out: set[str]) -> None:
    """A held-out group must not also be a training group, or its score would include trained-on conditions."""

    from ciliascope.training.jobs.grouping import IMAGE_KEY

    key = job.evaluation.grouping_key
    # Grouped by image, each image is its own group, whatever its sample id.
    groups = {
        image_key: image_key if key == IMAGE_KEY else group_value(sample, path, key)
        for image_key, (path, sample, _) in zip(image_keys, loaded, strict=True)
    }
    names = {image_key: sample.sample_id for image_key, (_, sample, _) in zip(image_keys, loaded, strict=True)}
    missing = sorted(names[image_key] for image_key, value in groups.items() if value is None)
    if missing:
        raise TrainingRefused(f"the job holds images out by {key!r}, which sample(s) {missing} do not record")
    shared = sorted({groups[s] for s in held_out} & {groups[s] for s in groups if s not in held_out})
    if shared:
        raise TrainingRefused(
            f"held-out {key} group(s) {shared} also have training images; hold out every image of a group "
            "or none"
        )


def refuse_unready(readiness) -> None:
    """Raise ``TrainingRefused`` if any readiness entry is not ready, listing the first
    few packages with their failure reasons and counting the rest.
    """

    not_ready = [entry for entry in readiness if not entry.ready]
    if not_ready:
        lines = [f"  {entry.sample_id or entry.package_dir}: {'; '.join(entry.refusals)}" for entry in not_ready]
        raise TrainingRefused(f"{len(not_ready)} package(s) cannot train:\n" + some_names(lines, shown=TOOLTIP_NAMES_SHOWN, separator="\n"))


def check_packages(job: TrainingJob) -> CheckedPackages:
    """Load and validate the job's packages, splitting them into training and held-out
    image keys.

    Raises ``TrainingRefused`` on readiness failures, drifted payload fingerprints,
    duplicate images, unknown or all-held-out keys, missing or leaked group values,
    or identical model-input channel planes across training and held-out sides.
    """

    refuse_unready(classify_packages(
        job.kind, [(package.path, dict(package.channel_roles)) for package in job.packages], recipe=job.recipe))
    loaded = []
    drifted = []
    for package in job.packages:
        live = current_payload_fingerprint(package.path)
        if live != package.payload_fingerprint:
            drifted.append(f"  {package.path}: the job names {package.payload_fingerprint[:12]}, "
                           f"the package now holds {live[:12]}")
        loaded.append((package.path, load_sample_package(package.path), dict(package.channel_roles)))
    if drifted:
        raise TrainingRefused(
            "package(s) changed since the job was written; write the job again from the packages as they are:\n"
            + some_names(drifted, shown=TOOLTIP_NAMES_SHOWN, separator="\n")
        )
    # Packages are told apart by their images, so two that share a sample id
    # but hold different images both train; one image in two packages is
    # refused, as it would be counted twice.
    image_keys = [package_image_key(path) for path, _, _ in loaded]
    holders: dict[str, Path] = {}
    for image_key, (path, _, _) in zip(image_keys, loaded, strict=True):
        if image_key in holders:
            raise TrainingRefused(f"the packages {holders[image_key]} and {path} hold the same image")
        holders[image_key] = path
    names = {image_key: sample.sample_id for image_key, (_, sample, _) in zip(image_keys, loaded, strict=True)}
    held_out = tuple(job.evaluation.held_out_image_keys)
    unknown = sorted(set(held_out) - set(image_keys))
    if unknown:
        raise TrainingRefused(f"the held-out image key(s) {unknown} are not among the job's packages")
    training = tuple(image_key for image_key in image_keys if image_key not in set(held_out))
    if not training:
        raise TrainingRefused("every package is held out; nothing is left to train on")
    if held_out:
        _refuse_group_leak(job, loaded, image_keys, set(held_out))
    from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers

    local_markers = local_declared_markers() if job.kind == CILIUM_NNUNET else None
    planes = {
        image_key: role_planes(job.kind, sample, path, roles, None if local_markers is None
                               else package_declared_markers(local_markers, sample, path).library)
        for image_key, (path, sample, roles) in zip(image_keys, loaded, strict=True)
    }
    checked = CheckedPackages(packages=tuple(loaded), image_keys=tuple(image_keys),
                              training_keys=training, held_out_keys=held_out, plane_sha256s=planes)
    # Two images that differ in a channel the model does not read feed it the
    # same planes; one on each side would put a held-out input among the
    # training inputs.
    shared = checked.planes_of(training) & checked.planes_of(held_out)
    if shared:
        sharing = sorted(names[s] for s in image_keys if set(planes[s]) & shared)
        raise TrainingRefused(f"sample(s) {sharing} hold the same image planes on both the training and the "
                              "held-out side")
    return checked


def refuse_installed_name(job: TrainingJob) -> None:
    """Refuse a model name whose profile id or display name is already installed in the role."""

    conflict = installed_name_conflict(job.target_role, job.profile_id(), job.model_name)
    if conflict is not None:
        raise TrainingRefused(conflict)


def installed_name_conflict(role: str, profile_id: str, model_name: str) -> str | None:
    """Why a new ``role`` model cannot take this id and name, or ``None`` when it can."""

    from ciliascope.inference.profiles.model_profile_store import (
        clear_profile_cache,
        discover_available_profiles,
    )
    from ciliascope.inference.profiles.trained_model_registry import user_model_root

    clear_profile_cache()
    profiles, _errors = discover_available_profiles(role, include_annotation_assist=True)
    for profile in profiles:
        if profile.profile_id == profile_id or profile_id in profile.aliases:
            return f"a {role} model with id {profile_id!r} is already installed"
        if profile.display_name.strip().casefold() == model_name.strip().casefold():
            return f"a {role} model named {model_name!r} is already installed; choose another name"
    if (user_model_root() / role / profile_id).exists():
        return f"{user_model_root() / role / profile_id} already exists"
    return None


def live_code_provenance() -> tuple[CodeProvenance | None, str | None]:
    """The running CiliaSCOPE's code identity, or why it could not be resolved."""

    from ciliascope.code_identity import resolve_live_code_provenance

    try:
        return resolve_live_code_provenance(), None
    except (ValueError, ImportError) as error:
        return None, str(error)


def run_code_provenance(run: RunDirectory, *, continue_training: bool) -> tuple[CodeProvenance | None, str | None]:
    """Record or verify the CiliaSCOPE code identity fixed at run start. A fresh start
    writes ``code.yaml`` (including any resolution failure). A resume raises
    ``TrainingRefused`` if the live ``code_fingerprint`` differs from the recorded
    one or only one side resolved.
    """

    code, problem = live_code_provenance()
    if not continue_training:
        write_yaml(run.code_path, {"code": None if code is None else code.to_dict(), "unresolved": problem})
        return code, problem
    recorded = read_yaml_document(run.code_path)
    started = None if recorded.get("code") is None else CodeProvenance.from_dict(dict(recorded["code"]))
    if started is None or code is None:
        if started != code:
            raise TrainingRefused("the run's code identity cannot be compared with the code now running; "
                                  "start a new run")
        return None, recorded.get("unresolved")
    if started.code_fingerprint != code.code_fingerprint:
        raise TrainingRefused(
            f"the run started under code {started.code_fingerprint[:12]} and the code now running is "
            f"{code.code_fingerprint[:12]}; a run resumes only under the code it started with"
        )
    return started, None


def remaining_seconds(job: TrainingJob, run: RunDirectory) -> float | None:
    """Return seconds remaining in ``job.max_hours`` after prior ``training_seconds``,
    or ``None`` if unbounded. Raises ``TrainingRefused`` once exhausted.
    """

    if job.max_hours is None:
        return None
    used = float(read_state(run).get("training_seconds") or 0.0) if run.state_path.is_file() else 0.0
    left = float(job.max_hours) * 3600.0 - used
    if left <= 0:
        raise TrainingRefused(f"the run has used its {job.max_hours:g}-hour limit")
    return left


def supervise_child(
    command: Sequence[str],
    *,
    run: RunDirectory,
    job: TrainingJob,
    env: dict[str, str],
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
    log_root: Path,
    log_pattern: str,
    log_parser,
    cumulative_log_seconds: bool,
    run_name: str,
    resumable_epoch: Callable[[], int | None],
) -> None:
    """Run the child within the remaining time budget. Cancellation or timeout records a
    stop. Prolonged filesystem silence or a nonzero exit records failure. A
    successful child leaves the overall job running.
    """

    activity = WorkTreeActivity([run.work_dir])
    reporter = (
        None
        if progress is None
        else ProgressReporter(
            phase_reader=lambda: read_phase(run),
            log_root=log_root,
            log_pattern=log_pattern,
            parser=log_parser,
            total_epochs=job.epochs,
            emit=progress,
            cumulative_seconds=cumulative_log_seconds,
        )
    )

    def probe() -> float | None:
        seen = activity()
        if reporter is not None:
            reporter.poll()
        return seen

    max_total = remaining_seconds(job, run)
    used_before = float(read_state(run).get("training_seconds") or 0.0)

    def resumable() -> tuple[int | None, str | None]:
        """The epoch the run resumes from, and why it cannot when its checkpoint was refused."""
        try:
            return resumable_epoch(), None
        except UntrustedCheckpointRefused as refusal:
            # Not damage: the checkpoint holds an object the weights-only
            # unpickler refuses, which the person must be told, since a resume
            # would refuse it again.
            return None, str(refusal)
        except Exception:  # a checkpoint cut off mid-write cannot be resumed from
            return None, None

    try:
        result = run_supervised_process(
            list(command),
            timeout_seconds=SILENCE_BUDGET_SECONDS,
            log_root=run.supervision_dir,
            run_name=run_name,
            env=child_env_with_current_source_root(env),
            cancel_event=cancel,
            activity_probe=probe,
            # The child's own watchdog runs to this ceiling; without a time limit it is the longest a
            # training child accepts, and the silence budget alone stops a run that goes quiet.
            max_total_seconds=child_seconds(max_total),
        )
    except SupervisedInferenceError as error:
        result = error.result
        phase = read_phase(run)
        used = used_before + float(result.elapsed_seconds)
        epoch, refused = resumable()
        # A run resumes from its last saved checkpoint, written at the end of an
        # epoch; the epoch under way when it stopped is not kept.
        resumable_text = (f"Resume continues from the end of epoch {epoch}" if epoch is not None
                          else f"it cannot be resumed: {refused}" if refused is not None
                          else "it cannot be resumed")
        if result.status == "cancelled":
            write_state(run, status="stopped", phase=phase,
                        detail=None if refused is None else resumable_text,
                        resumable_from_epoch=epoch, training_seconds=used)
            message = (f"{resumable_text}; the epoch under way is not kept"
                       if phase == "train" and epoch is not None
                       else f"during {phase or 'setup'}; {resumable_text}")
            raise TrainingStopped(message, run_dir=run.root, resumable_from_epoch=epoch) from error
        if result.status == "timeout" and max_total is not None and result.elapsed_seconds >= max_total - 1.0:
            # The job's own time limit ends the run the way a Stop does.
            detail = f"reached the {job.max_hours:g}-hour limit"
            write_state(run, status="stopped", phase=phase,
                        detail=detail if refused is None else f"{detail}; {resumable_text}",
                        resumable_from_epoch=epoch, training_seconds=used)
            raise TrainingStopped(f"it {detail}; {resumable_text}", run_dir=run.root,
                                  resumable_from_epoch=epoch) from error
        if result.status == "timeout":
            detail = (f"no file was written under the run's working tree for "
                      f"{SILENCE_BUDGET_SECONDS / 60:.0f} minutes ({result.elapsed_seconds / 3600.0:.1f} h in)")
            said = detail
        else:
            detail = f"exited with code {result.exit_code}: " + _stderr_tail(result.stderr_log_path)
            # The exit code and the error output stay in the message and the
            # log; the person is told what happened in words.
            said = "the training process stopped unexpectedly"
        write_state(run, status="failed", phase=phase, detail=f"{said}; {resumable_text}",
                    error=detail, resumable_from_epoch=epoch, training_seconds=used)
        refusal = "" if refused is None else f"; {resumable_text}"
        raise TrainingFailed(
            f"training failed during {phase or 'setup'}: {detail} (log: {result.stderr_log_path}){refusal}",
            run_dir=run.root, reason=f"{said} during {phase or 'setup'}") from error
    write_state(run, status="running", phase=read_phase(run),
                training_seconds=used_before + float(result.elapsed_seconds))


def _stderr_tail(path: Path) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no stderr log)"
    return "\n".join(lines[-_STDERR_TAIL_LINES:])


def child_command(module: str, args: Sequence[str]) -> list[str]:
    return [sys.executable, "-m", module, *[str(arg) for arg in args]]


def base_environment(extra: Mapping[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.update({key: str(value) for key, value in extra.items()})
    return env


__all__ = [
    "CheckedPackages",
    "UNBOUNDED_CHILD_SECONDS",
    "base_environment",
    "check_packages",
    "child_seconds",
    "child_command",
    "group_value",
    "installed_name_conflict",
    "role_planes",
    "live_code_provenance",
    "refuse_installed_name",
    "refuse_unready",
    "remaining_seconds",
    "run_code_provenance",
    "supervise_child",
]
