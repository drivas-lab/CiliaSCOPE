"""Operator CLI for bridging annotated datasets into cohort analysis.

``ciliascope-analysis-bridge`` is an operator entry point separate from the
``ciliascope`` dispatcher. It wraps the headless real-data bridge so received
annotation packages can be measured into package copies and converted into a
cohort manifest without a scratch script. Results are YAML on stdout; a
refusal is the same ``code`` / ``message`` / ``context`` YAML envelope every
``ciliascope`` verb writes to stderr, so one parser reads both.
"""

from __future__ import annotations

import argparse
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml

from ciliascope.analysis.dataset_preparation.preparation_transaction import (
    PreparationCancellationToken,
    PreparationCancelledError,
)
from ciliascope.analysis.dataset_preparation.real_data_bridge import (
    DEFAULT_MEASUREMENT_TIMEOUT_SECONDS,
    MeasurementRunProgress,
    discard_cohort_preparation,
    prepare_cohort_from_reviewed_sidecar,
    scan_dataset_for_analysis,
    scan_measurement_results_for_analysis,
    write_cohort_manifest_from_measurement_results,
    write_cohort_sidecar_draft,
)
from ciliascope.cli._yaml_io import emit_error, emit_success
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import require_string_keyed_mapping
from ciliascope.errors import (
    EXIT_SUCCESS,
    CiliaScopeError,
    CiliaScopeErrorCode,
    code_for_exception,
)
from ciliascope.cli._yaml_io import protect_output_streams

EXIT_CANCELLED = 130


def main(argv: list[str] | None = None) -> int:
    protect_output_streams()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    try:
        if args.subcommand == "scan":
            return _scan(args)
        if args.subcommand == "draft-sidecar":
            return _draft_sidecar(args)
        if args.subcommand == "prepare-cohort":
            return _prepare_cohort(args)
        if args.subcommand == "assemble-cohort":
            return _assemble_cohort(args)
    except PreparationCancelledError as exc:
        _emit_cancelled(str(exc) or "cohort preparation was cancelled")
        return EXIT_CANCELLED
    except (FileExistsError, FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        # The bridge refuses inputs it cannot prepare a cohort from: a missing
        # or colliding path, a sidecar or manifest it cannot read. Those are
        # the operator's to fix, so they carry the argument-refusal code
        # unless the engine raised a typed error with a code of its own.
        err = CiliaScopeError(
            code=code_for_exception(exc) or CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=str(exc) or type(exc).__name__,
            context={
                "subcommand": args.subcommand,
                "exception_type": type(exc).__name__,
            },
        )
        emit_error(err)
        return err.exit_code

    available = ["scan", "draft-sidecar", "prepare-cohort", "assemble-cohort"]
    err = CiliaScopeError(
        code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
        message=(
            f"{args.subcommand} is not a sub-verb of ciliascope-analysis-bridge, whose "
            f"sub-verbs are {', '.join(available)}."
        ),
        context={
            "verb": "ciliascope-analysis-bridge",
            "requested": args.subcommand,
            "available_subcommands": available,
        },
    )
    emit_error(err)
    return err.exit_code


def _emit_cancelled(message: str) -> None:
    yaml.safe_dump(
        {"cancelled": True, "message": message},
        sys.stderr,
        sort_keys=False,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ciliascope-analysis-bridge",
        description="Bridge annotated dataset manifests into cohort analysis inputs.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
    )

    scan_parser = subparsers.add_parser(
        "scan",
        help="Report package and measurement readiness for dataset manifests.",
    )
    _add_dataset_arguments(scan_parser)
    scan_parser.add_argument(
        "--measurement-results",
        action="append",
        default=[],
        help=(
            "Directory tree of package-free measurement results to scan instead "
            "of dataset packages. Repeat to combine roots; mutually exclusive "
            "with --dataset/--dataset-root."
        ),
    )
    scan_parser.add_argument(
        "--sidecar",
        default=None,
        help="Reviewed cohort sidecar YAML to echo condition/replicate readiness.",
    )
    _add_sample_filter(scan_parser)

    draft_parser = subparsers.add_parser(
        "draft-sidecar",
        help="Write a reviewable cohort sidecar draft from dataset metadata.",
    )
    _add_dataset_arguments(draft_parser)
    draft_parser.add_argument(
        "--profile",
        required=True,
        help="Measurement profile YAML path to record in the sidecar.",
    )
    draft_parser.add_argument(
        "--analysis-families",
        required=True,
        help="YAML mapping of stable analysis-family ids to complete family contracts.",
    )
    draft_parser.add_argument(
        "--analysis-recipe",
        type=Path,
        help="Analysis recipe YAML. Required for confirmatory families.",
    )
    draft_parser.add_argument(
        "--validation-contract",
        type=Path,
        help="Optional real-data validation contract YAML to bind to the sidecar.",
    )
    draft_parser.add_argument(
        "--topology-disposition",
        required=True,
        help="Privacy-safe reviewed topology disposition YAML to freeze.",
    )
    draft_parser.add_argument(
        "--cohort-name",
        required=True,
        help="Cohort name to write into the sidecar draft.",
    )
    draft_parser.add_argument(
        "--output",
        required=True,
        help="Path for the cohort sidecar draft YAML.",
    )
    _add_sample_filter(draft_parser)

    prepare_parser = subparsers.add_parser(
        "prepare-cohort",
        help=(
            "Measure selected dataset packages into copies and write a cohort "
            "manifest from a reviewed sidecar."
        ),
    )
    _add_dataset_arguments(prepare_parser)
    prepare_parser.add_argument(
        "--sidecar",
        required=True,
        help=(
            "Reviewed cohort sidecar YAML. When --sample-id is omitted, its "
            "sample keys define the selected samples."
        ),
    )
    prepare_parser.add_argument(
        "--measured-root",
        required=True,
        help="Output root for measured package copies and measured dataset.yaml.",
    )
    prepare_parser.add_argument(
        "--cohort-manifest",
        required=True,
        help="Path for the written cohort manifest YAML.",
    )
    prepare_parser.add_argument(
        "--preparation-run-id",
        required=True,
        help="Stable run identity used for cancellation, resume, and explicit discard.",
    )
    action_group = prepare_parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume the exact fingerprint-matching incomplete preparation run.",
    )
    action_group.add_argument(
        "--discard-incomplete",
        action="store_true",
        help="Discard only the exact named incomplete preparation run.",
    )
    prepare_parser.add_argument(
        "--image-channel-index",
        type=int,
        default=None,
        help="Zero-based image channel index to measure; defaults to cilium marker binding.",
    )
    prepare_parser.add_argument(
        "--measurement-timeout-seconds",
        type=_positive_float,
        default=DEFAULT_MEASUREMENT_TIMEOUT_SECONDS,
        help=("Per-sample timeout for each measurement subprocess. Pass 0 to disable the timeout."),
    )
    _add_sample_filter(prepare_parser)

    assemble_parser = subparsers.add_parser(
        "assemble-cohort",
        help=(
            "Assemble a cohort manifest from already-measured package-free "
            "results and a reviewed sidecar, without running any measurement."
        ),
    )
    assemble_parser.add_argument(
        "--measurement-results",
        action="append",
        default=[],
        required=True,
        help="Directory tree of package-free measurement results. Repeat to combine roots.",
    )
    assemble_parser.add_argument(
        "--sidecar",
        required=True,
        help=(
            "Reviewed cohort sidecar YAML supplying the grouping and analysis "
            "configuration. When --sample-id is omitted, discovered samples "
            "must all have reviewed metadata in the sidecar."
        ),
    )
    assemble_parser.add_argument(
        "--cohort-manifest",
        required=True,
        help="Path for the written cohort manifest YAML.",
    )
    _add_sample_filter(assemble_parser)
    return parser


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset manifest YAML. Repeat to combine datasets.",
    )
    parser.add_argument(
        "--dataset-root",
        action="append",
        default=[],
        help="Directory containing a dataset.yaml. Repeat to combine dataset roots.",
    )


def _add_sample_filter(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sample-id",
        action="append",
        default=[],
        help="Sample id to include. Repeat for several samples.",
    )


def _scan(args: argparse.Namespace) -> int:
    sample_ids = _sample_ids_from_args(args)
    result_roots = _measurement_result_roots_from_args(args)
    if result_roots is not None:
        source_paths = result_roots
        report = scan_measurement_results_for_analysis(
            result_roots,
            sample_ids=sample_ids,
        )
    else:
        source_paths = _dataset_paths_from_args(args)
        report = scan_dataset_for_analysis(
            source_paths,
            sidecar_path=args.sidecar,
            sample_ids=sample_ids,
        )
    emit_success(
        {
            "mode": "scan",
            "dataset_paths": [str(path) for path in source_paths],
            "dataset_id": report.dataset_id,
            "sample_count": report.sample_count,
            "measurement_evidence_verified_sample_ids": list(
                report.measurement_evidence_verified_sample_ids
            ),
            "measurement_evidence_invalid_sample_ids": list(
                report.measurement_evidence_invalid_sample_ids
            ),
            "sample_manifest_missing_sample_ids": list(report.sample_manifest_missing_sample_ids),
            "payload_missing_sample_ids": list(report.payload_missing_sample_ids),
            "samples": [
                {
                    "sample_id": sample.sample_id,
                    "package_dir": None if sample.package_dir is None else str(sample.package_dir),
                    "measurement_evidence_verified": (sample.measurement_evidence_verified),
                    "measurement_availability": dict(sample.measurement_availability),
                    "measurement_readiness_detail": sample.measurement_readiness_detail,
                    "condition": sample.condition,
                    "biological_replicate_id": sample.biological_replicate_id,
                    "acquisition_timestamp_utc": sample.acquisition_timestamp_utc,
                }
                for sample in report.samples
            ],
        }
    )
    return EXIT_SUCCESS


def _draft_sidecar(args: argparse.Namespace) -> int:
    dataset_paths = _dataset_paths_from_args(args)
    sample_ids = _sample_ids_from_args(args)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = write_cohort_sidecar_draft(
        dataset_paths,
        output_path,
        cohort_name=args.cohort_name,
        measurement_profile_path=Path(args.profile),
        analysis_families_path=Path(args.analysis_families),
        analysis_recipe_path=args.analysis_recipe,
        validation_contract_path=args.validation_contract,
        topology_disposition_path=Path(args.topology_disposition),
        sample_ids=sample_ids,
    )
    draft = read_yaml(sidecar_path)
    samples = require_string_keyed_mapping(draft.get("samples"), "samples")
    emit_success(
        {
            "mode": "draft-sidecar",
            "dataset_paths": [str(path) for path in dataset_paths],
            "sidecar_path": str(sidecar_path),
            "sample_count": len(samples),
            "sample_ids": sorted(samples),
        }
    )
    return EXIT_SUCCESS


def _prepare_cohort(args: argparse.Namespace) -> int:
    dataset_paths = _dataset_paths_from_args(args)
    explicit_sample_ids = _sample_ids_from_args(args)
    sidecar_path = Path(args.sidecar)
    measured_root = Path(args.measured_root)
    if args.discard_incomplete:
        discard_cohort_preparation(
            preparation_run_id=args.preparation_run_id,
            measured_root=measured_root,
        )
        emit_success(
            {
                "mode": "discard-incomplete",
                "preparation_run_id": args.preparation_run_id,
            }
        )
        return EXIT_SUCCESS
    profile_path = _profile_path_from_reviewed_sidecar(sidecar_path)

    def emit_progress(event: MeasurementRunProgress) -> None:
        yaml.safe_dump(
            {
                "preparation_progress": {
                    "phase": event.phase,
                    "opaque_sample_id": event.sample_id,
                    "index": event.index,
                    "total": event.total,
                }
            },
            sys.stderr,
            sort_keys=False,
        )

    cancellation_token = PreparationCancellationToken()
    with _cancellation_signals(cancellation_token):
        result = prepare_cohort_from_reviewed_sidecar(
            dataset_paths=dataset_paths,
            profile_path=profile_path,
            sidecar_path=sidecar_path,
            measured_root=measured_root,
            cohort_manifest_path=Path(args.cohort_manifest),
            sample_ids=explicit_sample_ids,
            image_channel_index=args.image_channel_index,
            measurement_timeout_seconds=_timeout_or_none(args.measurement_timeout_seconds),
            preparation_run_id=args.preparation_run_id,
            resume=args.resume,
            progress_callback=emit_progress,
            cancellation_token=cancellation_token,
        )
    emit_success(
        {
            "mode": "prepare-cohort",
            "dataset_paths": [str(path) for path in dataset_paths],
            "measured_dataset_manifest": str(result.measured_dataset_manifest_path),
            "cohort_manifest": str(result.cohort_manifest_path),
            "sidecar_path": str(result.sidecar_path),
            "preparation_run_id": args.preparation_run_id,
            "sample_count": result.sample_count,
            "measurement_evidence_verified_sample_ids": list(
                result.measurement_evidence_verified_sample_ids
            ),
            "acquisition_timestamp_utc_present_count": (
                result.acquisition_timestamp_utc_present_count
            ),
        }
    )
    return EXIT_SUCCESS


def _assemble_cohort(args: argparse.Namespace) -> int:
    result_roots = [Path(root) for root in args.measurement_results]
    missing = [root for root in result_roots if not root.exists()]
    if missing:
        raise FileNotFoundError(
            "measurement-results root does not exist: "
            + ", ".join(str(root) for root in missing)
        )
    sample_ids = _sample_ids_from_args(args)
    cohort_manifest_path = Path(args.cohort_manifest)
    cohort_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cohort_manifest = write_cohort_manifest_from_measurement_results(
        result_roots,
        Path(args.sidecar),
        cohort_manifest_path,
        sample_ids=sample_ids,
    )
    emit_success(
        {
            "mode": "assemble-cohort",
            "measurement_results_roots": [str(root) for root in result_roots],
            "cohort_manifest": str(cohort_manifest_path),
            "cohort_name": cohort_manifest.cohort_name,
            "sample_count": len(cohort_manifest.samples),
            "sample_ids": [row.sample_id for row in cohort_manifest.samples],
        }
    )
    return EXIT_SUCCESS


def _profile_path_from_reviewed_sidecar(sidecar_path: Path) -> Path:
    sidecar = read_yaml(sidecar_path)
    raw_path = sidecar.get("measurement_profile_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("reviewed sidecar measurement_profile_path must be non-empty text")
    path = Path(raw_path)
    if path.is_absolute():
        return path
    sidecar_relative = sidecar_path.parent / path
    if sidecar_relative.exists():
        return sidecar_relative
    return Path.cwd() / path


@contextmanager
def _cancellation_signals(token: PreparationCancellationToken):
    previous: dict[signal.Signals, object] = {}

    def request_cancel(_signal_number, _frame) -> None:
        token.cancel()

    for signal_name in (signal.SIGINT, signal.SIGTERM):
        previous[signal_name] = signal.getsignal(signal_name)
        signal.signal(signal_name, request_cancel)
    try:
        yield
    finally:
        for signal_name, handler in previous.items():
            signal.signal(signal_name, handler)


def _dataset_paths_from_args(args: argparse.Namespace) -> tuple[Path, ...]:
    paths = [Path(path) for path in args.dataset]
    for root in args.dataset_root:
        paths.append(Path(root) / "dataset.yaml")
    if not paths:
        raise ValueError("pass at least one --dataset or --dataset-root")
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "dataset manifest does not exist: " + ", ".join(str(path) for path in missing)
        )
    return tuple(paths)


def _measurement_result_roots_from_args(
    args: argparse.Namespace,
) -> tuple[Path, ...] | None:
    roots = [Path(root) for root in getattr(args, "measurement_results", [])]
    if not roots:
        return None
    if args.dataset or args.dataset_root:
        raise ValueError(
            "--measurement-results scans package-free results and cannot be "
            "combined with --dataset or --dataset-root"
        )
    if getattr(args, "sidecar", None):
        raise ValueError(
            "--sidecar echoes reviewed metadata for a dataset scan and has no "
            "effect with --measurement-results; the reviewed sidecar is consumed "
            "by assemble-cohort, not scan"
        )
    missing = [root for root in roots if not root.exists()]
    if missing:
        raise FileNotFoundError(
            "measurement-results root does not exist: "
            + ", ".join(str(root) for root in missing)
        )
    return tuple(roots)


def _sample_ids_from_args(args: argparse.Namespace) -> tuple[str, ...] | None:
    return tuple(args.sample_id) if args.sample_id else None


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _timeout_or_none(value: float) -> float | None:
    return None if value == 0 else value


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
