"""YAML emit helpers for the ciliascope dispatcher.

The dispatcher's verbs write structured success payloads to stdout
and structured error payloads to stderr. Free-text human-readable
messages from the same commands also go to stderr; a caller parsing
the output reads stdout for success and stderr for errors. Both
surfaces use the same YAML serializer the rest of the engine uses
(``yaml.safe_dump`` with ``default_flow_style=False`` and
``sort_keys=False``) so on-disk and emitted representations agree.

Text is written as it is, so a folder name in Korean or with an accent reads
as the folder is named. Only when the stream cannot encode a character (a
console in a code page without it) is the document written with such
characters as ``\\uXXXX`` escapes, which YAML reads back to the same text.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from typing import IO, Any, NoReturn

import yaml

from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode


def _document(payload: Mapping[str, Any], target: IO[str]) -> str:
    """``payload`` as a YAML document that ``target`` can encode."""
    text = yaml.safe_dump(payload, default_flow_style=False, sort_keys=False, allow_unicode=True)
    encoding = getattr(target, "encoding", None)
    if encoding:
        try:
            text.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            return yaml.safe_dump(payload, default_flow_style=False, sort_keys=False)
    return text


class YamlArgumentParser(argparse.ArgumentParser):
    """An argparse parser whose refusals are coded YAML, not prose.

    Every ``ciliascope`` verb builds its parser from this class, and passes
    it as ``parser_class`` to ``add_subparsers`` so sub-verb parsers
    inherit it. A missing required option, an unrecognized flag, or an
    invalid choice then reaches the dispatcher as ``invalid_cli_argument``
    with the surface's one-line usage in ``context.usage``, and a caller
    parses stderr the same way for every verb. ``--help`` is unaffected:
    argparse prints it to stdout and exits 0 on its own.
    """

    def error(self, message: str) -> NoReturn:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=message,
            context={"usage": self.format_usage().strip()},
        )

    def parse_args(self, args=None, namespace=None):  # type: ignore[override]
        """Parse argv, refusing leftovers with the usage of the sub-verb chosen.

        argparse reports an unrecognized flag from the root parser, so a
        caller who typed ``ciliascope sample scaffold --frobnicate`` would be
        shown the ``ciliascope sample`` menu rather than the scaffold usage
        they need to correct the flag. The refusal is raised from the
        deepest sub-verb parser the argv selected.
        """
        parsed, leftovers = self.parse_known_args(args, namespace)
        if leftovers:
            self._selected_surface(parsed).error(
                f"unrecognized arguments: {' '.join(leftovers)}"
            )
        return parsed

    def _selected_surface(self, namespace: argparse.Namespace) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = self
        while True:
            sub_verbs = next(
                (
                    action
                    for action in parser._actions
                    if isinstance(action, argparse._SubParsersAction)
                ),
                None,
            )
            if sub_verbs is None or sub_verbs.dest == argparse.SUPPRESS:
                return parser
            chosen = getattr(namespace, sub_verbs.dest, None)
            deeper = sub_verbs.choices.get(chosen) if chosen is not None else None
            if deeper is None:
                return parser
            parser = deeper


def protect_output_streams() -> None:
    """Let stdout write any character, escaping one its encoding lacks.

    A console script's stdout, when piped or redirected on Windows, encodes
    in the ANSI code page, and a character that page lacks (the µ of µm/px
    in code page 949, a Korean folder name in 1252) would otherwise stop
    the command with ``UnicodeEncodeError`` in argparse's help or a printed
    report. Python already writes stderr this way; stdout is given the same
    ``backslashreplace`` handling, so such a character is printed as its
    escape (``\\xb5``). YAML documents are unaffected: :func:`emit_success`
    and :func:`emit_error` write a document the stream can encode whole.
    Every console entry point calls this first.
    """

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (ValueError, OSError):
            continue


def emit_success(payload: Mapping[str, Any], *, stream: IO[str] | None = None) -> None:
    """Write a structured success payload as YAML to stdout.

    The payload is the whole output of one verb; a caller parses it as
    YAML and switches on its fields. Callers must avoid printing
    free-text human prose to the same stream; that prose belongs on
    stderr.
    """

    target = stream if stream is not None else sys.stdout
    target.write(_document(dict(payload), target))


def emit_error(error: CiliaScopeError, *, stream: IO[str] | None = None) -> None:
    """Write a structured ``CiliaScopeError`` as YAML to stderr.

    The error payload always carries ``code``, ``message``, and
    ``context``; consumers switch on ``code`` (the stable enum value
    from :mod:`ciliascope.errors`) and never on free-text matching of
    ``message``.
    """

    target = stream if stream is not None else sys.stderr
    target.write(_document(error.to_dict(), target))


__all__ = ["YamlArgumentParser", "emit_error", "emit_success", "protect_output_streams"]
