"""``ciliascope annotation list-roles``: enumerate annotation taxonomies.

A script that writes annotation records reads the three taxonomies
(basal-body status, parent-link assignment source, parent-link scope)
from this verb rather than carrying its own copy. Drift between the
values a writer uses and the enums the engine enforces is the failure
mode this verb prevents.
"""

from __future__ import annotations

import argparse

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.contracts.sample_package import (
    _ALLOWED_BASAL_BODY_STATUSES,
    _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES,
    BASAL_BODY_STATUSES_WITH_COORDINATES,
    LINK_VERB_SCOPES,
)
from ciliascope.errors import EXIT_SUCCESS


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope annotation",
        description=(
            "Enumerate annotation taxonomies that the engine enforces."
        ),
    )
    parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    ).add_parser(
        "list-roles",
        help=(
            "Emit basal-body statuses and parent-link source / scope "
            "enums as YAML."
        ),
    )
    return parser


def _list_roles(_args: argparse.Namespace) -> int:
    emit_success(
        {
            "basal_body_statuses": {
                "all": sorted(_ALLOWED_BASAL_BODY_STATUSES),
                "with_coordinates": sorted(BASAL_BODY_STATUSES_WITH_COORDINATES),
            },
            "parent_link_assignment_sources": sorted(
                _ALLOWED_PARENT_LINK_ASSIGNMENT_SOURCES
            ),
            "parent_link_scopes": sorted(LINK_VERB_SCOPES),
        }
    )
    return EXIT_SUCCESS


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "annotation",
        argv,
        build_parser=_build_parser,
        handlers={"list-roles": _list_roles},
        message="ciliascope annotation requires a sub-verb (list-roles)",
    )


__all__ = ["run"]
