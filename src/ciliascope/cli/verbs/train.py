"""``ciliascope train``: check packages, write and run a training job, build benchmark datasets.

* ``ciliascope train run JOB.yaml`` trains the job and installs its model;
  stdout is one YAML document naming the run folder, the installed profile
  and its model folder, the run record and, when the job held images out, the
  held-out comparison. Progress goes to stderr, one line per change of stage or
  epoch, and the run ends with the comparison in one sentence ("found 41 of 52
  annotated objects before, 47 after, on 6 held-out images; better (+0.06 F1,
  95% interval +0.02 to +0.10)"). A run on an Apple GPU, where no training run
  has been checked, says so on stderr before it starts.
* ``ciliascope train resume RUN_DIR`` continues a stopped run, with the same
  note on an Apple GPU.
* ``ciliascope train readiness --kind KIND --package DIR ... --role ROLE=MARKER ...
  [--recipe RECIPE]`` reports, for each package, whether it can train by the
  recipe (``supervised`` unless named) and every reason it cannot.
* ``ciliascope train write-job PACKAGES_FOLDER --out JOB.yaml --kind KIND
  --start scratch|fine-tune [--base PROFILE] --epochs N|PRESET
  --evaluation held-out|train-on-all [--held-out-by source_lab] [--recipe RECIPE]
  [--with-control] ...`` writes a job over every package in the folder, with each package's
  fingerprint and the marker playing each channel role, for this or another
  computer to run. Its paths are relative to the job file, so the job and its
  packages move together; it names no device and no nnU-Net installation,
  which the computer that runs it supplies, and that computer refuses a model
  name already installed there before it trains. A folder with any package that
  cannot train is refused, each package and reason printed, and nothing is
  written.
* ``create-dataset-manifest``, ``create-group-split-manifest``,
  ``generate-metadata-template`` and ``report-metadata-coverage`` build a
  benchmark dataset by hand: the dataset and split manifests a benchmark recipe
  names, and the batch-metadata catalogue a grouped split reads.
  ``ciliascope.cli.verbs.train_datasets`` describes each; the help lists them
  apart from the everyday path above.

An interrupt (Ctrl-C) stops the run the way the Train tab's Stop does, leaving a
run that can resume when its trainer saved a checkpoint. A refused job, a stopped
run and a failed run each end with their own error code.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.cli.verbs import train_datasets
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.contracts.training_job import (
    BASAL_BODY_STUDENT_RECIPE,
    CILIUM_NNUNET,
    SUPERVISED_RECIPE,
    TRAINING_RECIPES,
)
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode
from ciliascope.training.jobs.grouping import CHOSEN_GROUPING_KEYS
from ciliascope.training.jobs.job_builder import DEFAULT_HELD_OUT_FRACTION, LENGTH_PRESETS


def _build_parser() -> argparse.ArgumentParser:
    # The everyday path (readiness, write-job, run, resume) is the sub-verb
    # list; the by-hand dataset tools parse the same way but are listed apart
    # in the epilog, so the list reads as the order a lab follows.
    parser = YamlArgumentParser(prog="ciliascope train",
                                description="Check sample packages, write a training job, and train it.",
                                epilog=train_datasets.help_epilog(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="subcommand", required=True, title="subcommands",
                                       metavar="SUBCOMMAND", parser_class=YamlArgumentParser)
    readiness = subparsers.add_parser("readiness", help="Report whether each package can train.")
    readiness.add_argument("--kind", required=True, choices=("cilium-nnunet", "nucleus-cpsam"))
    readiness.add_argument("--package", required=True, action="append", type=Path, dest="packages")
    readiness.add_argument("--role", required=True, action="append", metavar="ROLE=MARKER", dest="roles",
                           help="the marker playing a channel role in every package, e.g. cilium=arl13b")
    readiness.add_argument("--recipe", default=SUPERVISED_RECIPE, choices=TRAINING_RECIPES,
                           help="the training recipe the packages are checked for")
    write = subparsers.add_parser("write-job", help="Write a training job over a folder of sample packages.")
    write.add_argument("packages_root", type=Path, help="the folder holding the sample packages, at any depth")
    write.add_argument("--out", required=True, type=Path, help="the job file to write; refused if it exists")
    write.add_argument("--kind", required=True, choices=("cilium-nnunet", "nucleus-cpsam"))
    write.add_argument("--start", required=True, choices=("scratch", "fine-tune"),
                       help="train a new model, or fine-tune the installed model --base names")
    write.add_argument("--base", default=None, metavar="PROFILE_ID", help="the installed model a fine-tune starts from")
    write.add_argument("--heads", default="transfer", choices=("transfer", "reinitialize"),
                       help="a cilium fine-tune keeps the base's output layer unless reinitialize asks otherwise")
    write.add_argument("--epochs", required=True, metavar="N|PRESET",
                       help=f"epochs to train, or one of {list(LENGTH_PRESETS)}")
    write.add_argument("--evaluation", required=True, choices=("held-out", "train-on-all"),
                       help="hold whole groups of images out to score the model on, or train on every image")
    write.add_argument("--held-out-fraction", type=float, default=DEFAULT_HELD_OUT_FRACTION,
                       help="the share of image groups held out (not measured on cilia data)")
    write.add_argument("--held-out-by", default=None, choices=CHOSEN_GROUPING_KEYS,
                       help="hold out whole groups of this kind: source_lab holds out the labs that sent "
                            "the packages, so the score is on labs the model never trained on; without it, "
                            "the finest grouping every image records (slide, well, or image)")
    write.add_argument("--recipe", default=SUPERVISED_RECIPE, choices=TRAINING_RECIPES,
                       help="the training recipe the job follows")
    write.add_argument("--with-control", action="store_true",
                       help="with the basal_body_student recipe, also train and score its matched control")
    write.add_argument("--role", action="append", default=[], metavar="ROLE=MARKER", dest="roles",
                       help="the marker playing a channel role, where it is not the role's default")
    write.add_argument("--model-name", default=None, help="the name the trained model is installed under")
    write.add_argument("--seed", type=int, default=None, help="drawn and recorded in the job when not given")
    write.add_argument("--max-hours", type=float, default=None, help="stop the run after this many hours")
    write.add_argument("--runs-root", type=Path, default=None,
                       help="where the run folder is made; by default runs/ beside the job file")
    run = subparsers.add_parser("run", help="Train a job and install the model it produces.")
    run.add_argument("job", type=Path, help="the training job YAML")
    resume = subparsers.add_parser("resume", help="Continue a stopped run from its last checkpoint.")
    resume.add_argument("run_dir", type=Path, help="the stopped run's folder")
    train_datasets.add_parsers(subparsers)
    return parser


def _progress_line(report) -> None:
    if report.epoch is None:
        text = report.phase
    else:
        text = f"{report.phase} epoch {report.epoch + 1}/{report.total_epochs}"
        if report.train_loss is not None:
            text += f" loss {report.train_loss:.4f}"
        if report.seconds_remaining is not None:
            text += f" about {report.seconds_remaining / 60:.0f} min left"
    print(text, file=sys.stderr, flush=True)


def _train(action) -> int:
    """Run ``action`` and report its result, or end with the code for how it stopped."""

    from ciliascope.training.jobs.errors import TrainingFailed, TrainingRefused, TrainingStopped

    try:
        result = action()
    except TrainingRefused as refusal:
        raise CiliaScopeError(code=CiliaScopeErrorCode.TRAINING_JOB_REFUSED, message=str(refusal),
                              context={}) from refusal
    except TrainingStopped as stop:
        raise CiliaScopeError(code=CiliaScopeErrorCode.TRAINING_STOPPED, message=str(stop),
                              context={"run_dir": str(stop.run_dir),
                                       "resumable_from_epoch": stop.resumable_from_epoch}) from stop
    except TrainingFailed as failure:
        raise CiliaScopeError(code=CiliaScopeErrorCode.TRAINING_FAILED, message=str(failure),
                              context={"run_dir": str(failure.run_dir)}) from failure
    line = result.comparison_line()
    if line is not None:
        print(line, file=sys.stderr, flush=True)
    emit_success(result.to_dict())
    return EXIT_SUCCESS


def _with_interrupt_as_stop(target):
    """Run ``target(cancel)`` in a worker thread so Ctrl-C in this thread becomes Stop."""

    cancel = threading.Event()
    outcome: dict[str, object] = {}

    def work() -> None:
        try:
            outcome["result"] = target(cancel)
        except BaseException as error:  # handed back to the main thread unchanged
            outcome["error"] = error

    thread = threading.Thread(target=work, name="training-run")
    thread.start()
    while thread.is_alive():
        try:
            thread.join(0.5)
        except KeyboardInterrupt:
            print("stopping...", file=sys.stderr, flush=True)
            cancel.set()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _say_if_untested(device: str) -> None:
    from ciliascope.training.jobs.preflight import untested_device_note

    note = untested_device_note(device)
    if note is not None:
        print(f"note: {note}", file=sys.stderr, flush=True)


def _run(args: argparse.Namespace) -> int:
    from ciliascope.contracts.training_job import TrainingJob, TrainingJobError
    from ciliascope.training.jobs.errors import TrainingRefused
    from ciliascope.training.jobs.preflight import training_device
    from ciliascope.training.jobs.runner import run_training_job

    def action():
        try:
            job = TrainingJob.read_yaml(args.job)
        except (OSError, TrainingJobError, ValueError, TypeError) as error:
            raise TrainingRefused(f"{args.job}: {error}") from error
        # A job that names no device trains on this computer's, as the runner resolves it.
        _say_if_untested(job.device or training_device())
        return _with_interrupt_as_stop(lambda cancel: run_training_job(job, progress=_progress_line, cancel=cancel))

    return _train(action)


def _resume(args: argparse.Namespace) -> int:
    from ciliascope.contracts.training_job import TrainingJob, TrainingJobError
    from ciliascope.training.jobs.run_directory import RunDirectory
    from ciliascope.training.jobs.runner import resume_training_job

    def action():
        # The run's own copy of its job names the device it trains on. A run
        # whose copy cannot be read is refused by the resume itself, with why.
        try:
            device = TrainingJob.read_yaml(RunDirectory.open_existing(args.run_dir).job_path).device
        except (OSError, TrainingJobError, ValueError, TypeError):
            device = None
        if device is not None:
            _say_if_untested(device)
        return _with_interrupt_as_stop(
            lambda cancel: resume_training_job(args.run_dir, progress=_progress_line, cancel=cancel))

    return _train(action)


def _role_markers(texts) -> dict[str, str]:
    roles = {}
    for text in texts:
        role, sep, marker = text.partition("=")
        if not sep or not role or not marker:
            raise CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                                  message=f"--role expects ROLE=MARKER, got {text!r}", context={"flag": "--role"})
        roles[role] = marker
    return roles


def _readiness(args: argparse.Namespace) -> int:
    from ciliascope.training.jobs.readiness import ROLES_BY_KIND, classify_packages

    roles = _role_markers(args.roles)
    if set(roles) != set(ROLES_BY_KIND[args.kind]):
        raise CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                              message=f"{args.kind} needs --role for exactly {list(ROLES_BY_KIND[args.kind])}",
                              context={"flag": "--role"})
    if args.recipe == BASAL_BODY_STUDENT_RECIPE and args.kind != CILIUM_NNUNET:
        raise CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                              message="the basal_body_student recipe trains a cilium model",
                              context={"flag": "--recipe"})
    results = classify_packages(args.kind, [(path, roles) for path in args.packages], recipe=args.recipe)
    emit_success({"kind": args.kind, "recipe": args.recipe, "ready": sum(r.ready for r in results),
                  "packages": [r.to_dict() for r in results]})
    return EXIT_SUCCESS


def _write_job(args: argparse.Namespace) -> int:
    from ciliascope.training.jobs.errors import TrainingRefused
    from ciliascope.training.jobs.job_builder import job_for_packages_folder

    if args.out.exists():
        raise CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                              message=f"{args.out} already exists; a job file is never written over",
                              context={"flag": "--out"})
    if (args.start == "fine-tune") != (args.base is not None):
        raise CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                              message="--base names the model a fine-tune starts from, and only a fine-tune",
                              context={"flag": "--base"})
    roles = _role_markers(args.roles)
    length = int(args.epochs) if args.epochs.isdigit() else args.epochs
    out = args.out.resolve()
    try:
        job = job_for_packages_folder(
            args.packages_root.resolve(), kind=args.kind, base_profile_id=args.base, length=length,
            held_out=args.evaluation == "held-out", runs_root=args.runs_root or out.parent / "runs",
            channel_markers=roles, held_out_fraction=args.held_out_fraction, recipe=args.recipe,
            with_control=args.with_control, model_name=args.model_name, seed=args.seed, heads=args.heads,
            max_hours=args.max_hours, held_out_by=args.held_out_by)
    except (TrainingRefused, ValueError) as refusal:
        raise CiliaScopeError(code=CiliaScopeErrorCode.TRAINING_JOB_REFUSED, message=str(refusal),
                              context={}) from refusal
    out.parent.mkdir(parents=True, exist_ok=True)
    job.write_yaml(out)
    emit_success({"job": str(args.out), "kind": job.kind, "recipe": job.recipe, "packages": len(job.packages),
                  "held_out_images": len(job.evaluation.held_out_image_keys), "epochs": job.epochs,
                  "seed": job.seed, "model_name": job.model_name})
    return EXIT_SUCCESS


def run(argv: list[str]) -> int:
    handlers = {"readiness": _readiness, "write-job": _write_job, "run": _run, "resume": _resume,
                **train_datasets.HANDLERS}
    try:
        return run_sub_verb("train", argv, build_parser=_build_parser, handlers=handlers,
                            message="ciliascope train requires a sub-verb (" + ", ".join(handlers) + ")")
    except CiliaScopeError as err:
        emit_error(err)
        return err.exit_code


__all__ = ["run"]
