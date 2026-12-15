"""Top-level ``ciliascope`` dispatcher.

``ciliascope <verb> [args]`` routes to one verb module under
``ciliascope.cli.verbs``. Every failure the dispatcher recognizes leaves
a ``code``/``message``/``context`` YAML document on stderr, and a verb
whose result is data rather than files writes that result as one YAML
document on stdout, so batch scripts, cluster jobs, and notebooks
parse the output rather than matching prose. A verb whose result is
written files (``measure run``) reports through the files and its exit
code. The napari shell does not go through this dispatcher; it imports
the headless core directly.

The dispatcher forwards the argv after the verb to that verb's ``run``
callable and translates an uncaught exception into a public
``CiliaScopeError`` via :func:`~ciliascope.errors.code_for_exception`, or
:func:`~ciliascope.errors.internal_error_for_uncaught` when no code fits.

The hyphenated console scripts are separate commands with their own parsers
and output formats, not verbs of this dispatcher: some print YAML on stdout,
others report in prose.

``ciliascope measure run`` shares its arguments with
:mod:`ciliascope.cli.tools.measure`, a module with no console script that
the cohort-preparation bridge runs as ``python -m`` in a child process. Both
build a :class:`~ciliascope.measurement.run.MeasurementRunRequest` and call
:func:`~ciliascope.measurement.run.run_measurement`. The module prints a
refusal as prose on stderr and exits 2; the verb lets the coded error reach
this dispatcher.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable

from ciliascope.cli._yaml_io import emit_error
from ciliascope.errors import (
    EXIT_INTERNAL,
    EXIT_SUCCESS,
    CiliaScopeError,
    CiliaScopeErrorCode,
    code_for_exception,
    internal_error_for_uncaught,
)
from ciliascope.cli._yaml_io import protect_output_streams

VerbHandler = Callable[[list[str]], int]
"""A verb's ``run``: takes the argv after the verb name, returns the exit code."""

# Verb name to the module exposing its ``run``. Modules are imported on
# dispatch so a cheap verb (capabilities, errors list) does not pay the
# import cost of an expensive one (infer, measure run).
_VERB_MODULES: dict[str, str] = {
    "capabilities": "ciliascope.cli.verbs.capabilities",
    "errors": "ciliascope.cli.verbs.errors",
    "annotation": "ciliascope.cli.verbs.annotation",
    "measure": "ciliascope.cli.verbs.measure",
    "analyze": "ciliascope.cli.verbs.analyze",
    "compare": "ciliascope.cli.verbs.compare",
    "io": "ciliascope.cli.verbs.io",
    "link": "ciliascope.cli.verbs.link",
    "infer": "ciliascope.cli.verbs.infer",
    "batch": "ciliascope.cli.verbs.batch",
    "sample": "ciliascope.cli.verbs.sample",
    "export-annotated-data": "ciliascope.cli.verbs.export_annotated_data",
    "train": "ciliascope.cli.verbs.train",
}


def _load_handler(verb_name: str) -> VerbHandler | None:
    module_path = _VERB_MODULES.get(verb_name)
    if module_path is None:
        return None
    module = importlib.import_module(module_path)
    handler = getattr(module, "run", None)
    if handler is None:
        raise RuntimeError(
            f"verb module {module_path!r} does not expose a run() callable"
        )
    return handler


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``ciliascope`` script registered in pyproject."""

    protect_output_streams()
    forwarded: list[str] = list(sys.argv[1:] if argv is None else argv)

    if not forwarded:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.SUBCOMMAND_REQUIRED,
            message="ciliascope requires a subcommand verb",
            context={
                "verb": "ciliascope",
                "available_subcommands": sorted(_VERB_MODULES.keys()),
            },
        )
        emit_error(err)
        return err.exit_code

    verb_name = forwarded[0]
    verb_argv = forwarded[1:]
    if verb_name in ("-h", "--help"):
        # Prose on stdout and exit 0, the shape argparse gives each verb's
        # own --help.
        verbs = "\n".join(f"  {name}" for name in sorted(_VERB_MODULES))
        sys.stdout.write(
            "usage: ciliascope <verb> [options]\n\n"
            "A verb that answers a question writes one YAML document on "
            "stdout; a verb that produces files reports through the files "
            "and its exit code; a coded YAML document on stderr refuses "
            "either.\n\nverbs:\n"
            f"{verbs}\n\nRun ciliascope <verb> --help for a verb's options.\n"
        )
        return EXIT_SUCCESS
    handler = _load_handler(verb_name)
    if handler is None:
        # An unknown verb is a user-fixable input error, answered like an
        # unknown sub-verb: invalid_cli_argument with the menu, exit 2.
        # subcommand_required is for no verb at all.
        available = sorted(_VERB_MODULES.keys())
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"{verb_name} is not a ciliascope verb; the verbs are "
                f"{', '.join(available)}."
            ),
            context={
                "verb": "ciliascope",
                "requested": verb_name,
                "available_subcommands": available,
            },
        )
        emit_error(err)
        return err.exit_code

    try:
        return handler(verb_argv)
    except CiliaScopeError as err:
        emit_error(err)
        return err.exit_code
    except SystemExit as err:
        # argparse exits on its own for --help (and for invalid argv in a
        # parser that is not a YamlArgumentParser); keep the code it chose.
        if err.code is None:
            return EXIT_SUCCESS
        if isinstance(err.code, int):
            return err.code
        return EXIT_INTERNAL
    except BaseException as exc:
        recognized = code_for_exception(exc)
        if recognized is not None:
            wrapped = CiliaScopeError(
                code=recognized,
                message=str(exc) or type(exc).__name__,
                context={"exception_type": type(exc).__name__},
            )
        else:
            wrapped = internal_error_for_uncaught(exc)
        emit_error(wrapped)
        return wrapped.exit_code


__all__ = ["main", "VerbHandler"]


if __name__ == "__main__":
    raise SystemExit(main())
