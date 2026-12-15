"""Validate and run comparison projects from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from ciliascope.analysis.compare.engine import run_project
from ciliascope.analysis.compare.export import export_all
from ciliascope.analysis.compare.project import AnalysisProject, read_project
from ciliascope.analysis.compare.run_folder import read_run_folder
from ciliascope.analysis.compare.validation import ValidationReport, validate_project
from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.errors import (
    EXIT_SUCCESS,
    CiliaScopeError,
    CiliaScopeErrorCode,
)



def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope compare",
        description="Validate or run a comparison project.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand", required=True, parser_class=YamlArgumentParser
    )
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--project", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--project", required=True)
    run_parser.add_argument("--output", required=True)
    return parser


def _load_existing_runs(project: AnalysisProject):
    return {
        item.run_id: read_run_folder(item.path)
        for item in project.runs
        if (item.path / "measurement_run.yaml").is_file()
    }


def _messages(report: ValidationReport) -> list[dict[str, object]]:
    return [
        {
            "severity": message.severity,
            "code": message.code,
            "text": message.text,
            "images": [list(key) for key in message.image_keys],
            "runs": list(message.run_ids),
        }
        for message in report.messages
    ]


def _validation(project_path: str) -> tuple[AnalysisProject, dict, ValidationReport]:
    project = read_project(project_path)
    runs = _load_existing_runs(project)
    return project, runs, validate_project(project, runs)


def _validate(project_path: str) -> int:
    _, _, report = _validation(project_path)
    emit_success(
        {
            "project": str(Path(project_path)),
            "blocking": report.blocking,
            "messages": _messages(report),
        }
    )
    return EXIT_SUCCESS


def _run(project_path: str, output_path: str) -> int:
    project, runs, report = _validation(project_path)
    if report.blocking:
        error = CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message="comparison project has blocking validation errors",
            context={
                "project": str(Path(project_path)),
                "blocking": True,
                "messages": _messages(report),
            },
        )
        emit_error(error)
        return error.exit_code

    comparison = run_project(project, runs=runs)
    receipt = export_all(comparison, Path(output_path))
    emit_success(
        {
            "project": str(Path(project_path)),
            "output": str(receipt.directory),
            "panel": None if receipt.panel_png is None else str(receipt.panel_png),
            "figures": [str(path) for path in receipt.figures],
            "tables": [str(path) for path in receipt.tables],
            "outcomes": [
                {
                    "endpoint_id": outcome.family.endpoint_id,
                    "status": outcome.status,
                    "reason": outcome.reason,
                    "method": outcome.method,
                }
                for outcome in comparison.outcomes
            ],
        }
    )
    return EXIT_SUCCESS


def _refusing_unusable_project(handler):
    """Report a project file that cannot be read or used as a coded refusal."""

    def run_handler(args: argparse.Namespace) -> int:
        try:
            return handler(args)
        except (ValueError, OSError) as error:
            failure = CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--project {args.project} could not be used: {error}",
                context={"flag": "--project", "project": str(Path(args.project))},
            )
            emit_error(failure)
            return failure.exit_code

    return run_handler


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "compare",
        argv,
        build_parser=_build_parser,
        handlers={
            "validate": _refusing_unusable_project(lambda args: _validate(args.project)),
            "run": _refusing_unusable_project(lambda args: _run(args.project, args.output)),
        },
        message="ciliascope compare requires a sub-verb (validate or run)",
    )


__all__ = ["run"]
