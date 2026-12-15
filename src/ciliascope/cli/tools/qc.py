"""Command-line entry point for incoming-package integrity QC.

``ciliascope-qc`` validates a batch of returned annotation packages before
they enter the training corpus and writes a machine-readable triage
table. It is a curation tool rather than a step in the measurement
path, so it is a standalone hyphenated entry point rather than a verb
under the ``ciliascope`` dispatcher: it owns its own output mode.

The numerical work lives in the headless core
(:mod:`ciliascope.finalization.received_package_qc`); this module only parses argv,
discovers package directories, and renders the result. It is equally
callable from a notebook by importing the core directly.

Each package's verdict is the one annotator-export intake applies: it is
structurally valid or not, finalized or not, and eligible for training or
not; it is accepted, and intake admits it, when it is structurally valid
and finalized.

Output: a structured YAML summary on stdout (overall verdict, counts,
and per package the three parts of the verdict, acceptance, the reasons
for each failure, and any warnings) and, when ``--csv`` is given, a
per-package CSV triage table. The process exits non-zero when any package
fails any check, so the gate is usable in a script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from ciliascope.errors import EXIT_SUCCESS, EXIT_VALIDATION
from ciliascope.io.package.discovery import find_package_dirs
from ciliascope.finalization.received_package_qc import (
    validate_received_packages,
    write_validation_report_csv,
)
from ciliascope.cli._yaml_io import protect_output_streams


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ciliascope-qc",
        description=(
            "Validate returned annotation packages before corpus intake."
        ),
    )
    parser.add_argument(
        "--package",
        action="append",
        default=[],
        help="A returned package directory. Repeat for several packages.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help=(
            "A workspace or transport root to discover packages under. "
            "Combined with any --package directories."
        ),
    )
    parser.add_argument(
        "--layout",
        default="nested",
        choices=("nested", "direct", "direct_or_nested"),
        help=(
            "How packages sit under --root: nested "
            "(<root>/<slide>/<sample>), direct (<root>/<sample>), or either."
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Write the per-package triage table to this CSV path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    protect_output_streams()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(raw_argv)

    package_dirs: list[Path] = [Path(path) for path in args.package]
    if args.root is not None:
        package_dirs.extend(find_package_dirs(Path(args.root), layout=args.layout))
    if not package_dirs:
        yaml.safe_dump(
            {
                "error": (
                    "no packages to validate; pass --package or a --root that "
                    "contains packages"
                ),
                "root": args.root,
                "layout": args.layout,
            },
            sys.stderr,
            default_flow_style=False,
            sort_keys=False,
        )
        return EXIT_VALIDATION

    reports = validate_received_packages(package_dirs)

    csv_path = None
    if args.csv is not None:
        csv_path = write_validation_report_csv(reports, args.csv)

    failed = [report for report in reports if not report.passed]
    yaml.safe_dump(
        {
            "all_passed": not failed,
            "package_count": len(reports),
            "failed_count": len(failed),
            "csv_path": None if csv_path is None else str(csv_path),
            "packages": [
                {
                    "package_dir": str(report.package_dir),
                    "sample_id": report.sample_id,
                    "image_key": report.image_key,
                    "structurally_valid": report.structurally_valid,
                    "finalized": report.finalized,
                    "training_eligible": report.training_eligible,
                    "accepted": report.accepted,
                    "passed": report.passed,
                    "reasons": list(report.failing_reasons()),
                    "warnings": list(report.warnings()),
                }
                for report in reports
            ],
        },
        sys.stdout,
        default_flow_style=False,
        sort_keys=False,
    )
    return EXIT_SUCCESS if not failed else EXIT_VALIDATION


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
