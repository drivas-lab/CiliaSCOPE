"""Shared sub-verb dispatch and sample-package refusals for the verb modules.

A missing or unknown sub-verb is answered with ``subcommand_required`` and the
verb's menu, so a caller switching on the exit code and the stable code treats
both as the user-fixable input mistakes they are.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

from ciliascope.cli._yaml_io import emit_error
from ciliascope.contracts.sample_package_refusal import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode


def sample_yaml_path(sample_arg: str) -> Path | None:
    """The manifest ``--sample`` names, or ``None`` when it names neither form.

    ``--sample`` is a package directory, whose manifest is its
    ``sample.yaml``, or that manifest itself. Any other path, such as an
    image handed over by mistake, is not a package the loader can open,
    and is reported as not found rather than passed to a loader that
    would append ``sample.yaml`` to it.
    """
    path = Path(sample_arg)
    if path.is_dir():
        return path / "sample.yaml"
    if path.name == "sample.yaml":
        return path
    return None


def screen_sub_verb(
    verb: str,
    argv: list[str],
    available_subcommands: list[str],
    message: str,
) -> int | None:
    """Answer a missing or unknown sub-verb before the parser runs.

    Returns the exit code to hand back when argv names no sub-verb or
    one the verb does not have, so every verb answers those two cases
    with ``subcommand_required`` and the same menu. Returns ``None``
    when argv starts with a real sub-verb or with a flag, which the
    parser then handles: help, or a coded refusal naming its usage.
    """

    if not argv:
        return missing_subcommand(verb, available_subcommands, message)
    if argv[0].startswith("-") or argv[0] in available_subcommands:
        # A help flag, or a flag typed where the sub-verb goes: the
        # parser answers both, with help or with its own usage line.
        return None
    return unknown_subcommand(verb, argv[0], available_subcommands)


def run_sub_verb(
    verb: str,
    argv: list[str],
    *,
    build_parser: Callable[[], argparse.ArgumentParser],
    handlers: Mapping[str, Callable[[argparse.Namespace], int]],
    message: str,
) -> int:
    """Screen argv, parse it, and run the handler of the chosen sub-verb.

    ``handlers`` is keyed by sub-verb in menu order; its keys are the
    ``available_subcommands`` a refusal reports. The parser's sub-verb
    destination must be ``subcommand``.
    """

    refused = screen_sub_verb(verb, argv, list(handlers), message)
    if refused is not None:
        return refused
    args = build_parser().parse_args(argv)
    return handlers[args.subcommand](args)


def missing_subcommand(
    verb: str,
    available_subcommands: list[str],
    message: str,
) -> int:
    """Emit ``subcommand_required`` for a verb invoked with no sub-verb.

    The ``message`` carries the verb-specific human phrasing of the
    available sub-verbs; ``available_subcommands`` is the machine-readable
    list a consumer's switch reads to surface the right menu.
    """

    err = CiliaScopeError(
        code=CiliaScopeErrorCode.SUBCOMMAND_REQUIRED,
        message=message if message.endswith(".") else f"{message}.",
        context={
            "verb": verb,
            "available_subcommands": available_subcommands,
        },
    )
    emit_error(err)
    return err.exit_code


def unknown_subcommand(
    verb: str,
    requested: str,
    available_subcommands: list[str],
) -> int:
    """Emit ``invalid_cli_argument`` for an unrecognized sub-verb.

    The verbs that screen argv call this before their parser runs, so an
    unknown sub-verb is reported with the menu a missing one gets, rather
    than as the parser's invalid-choice refusal. The code is the one for
    argv a verb cannot act on; ``subcommand_required`` is kept for a verb
    given no sub-verb at all.
    """

    err = CiliaScopeError(
        code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
        message=(
            f"{requested} is not a sub-verb of ciliascope {verb}, whose sub-verbs are "
            f"{', '.join(available_subcommands)}."
        ),
        context={
            "verb": verb,
            "requested": requested,
            "available_subcommands": available_subcommands,
        },
    )
    emit_error(err)
    return err.exit_code


__all__ = [
    "SAMPLE_PACKAGE_LOAD_ERRORS",
    "missing_subcommand",
    "run_sub_verb",
    "sample_package_error",
    "sample_yaml_path",
    "screen_sub_verb",
    "unknown_subcommand",
]
