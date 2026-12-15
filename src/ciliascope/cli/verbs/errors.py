"""``ciliascope errors list``: emit the stable error-code enum and exit codes.

A script that drives the engine reads this verb's stdout YAML to build
its error handling. The output is the single source of truth for which
codes a caller can expect to see; callers switch on the ``code`` string
rather than matching against error messages, which are free prose.
"""

from __future__ import annotations

import argparse

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.errors import EXIT_SUCCESS, list_error_codes


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope errors",
        description=(
            "Inspect the stable error-code enum the dispatcher emits."
        ),
    )
    parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    ).add_parser(
        "list",
        help="Emit the full error-code list as YAML.",
    )
    return parser


def _list_error_codes(_args: argparse.Namespace) -> int:
    emit_success({"error_codes": list_error_codes()})
    return EXIT_SUCCESS


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "errors",
        argv,
        build_parser=_build_parser,
        handlers={"list": _list_error_codes},
        message="ciliascope errors requires a sub-verb (list)",
    )


__all__ = ["run"]
