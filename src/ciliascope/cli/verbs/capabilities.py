"""``ciliascope capabilities``: emit the engine capabilities snapshot.

A script that drives the engine reads this verb's stdout YAML once at
startup to decide what it can offer. The verb has no flags; the output
is the full snapshot.
"""

from __future__ import annotations

import argparse

from ciliascope.cli.capabilities import build_capabilities
from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.errors import EXIT_SUCCESS


def _build_parser() -> argparse.ArgumentParser:
    return YamlArgumentParser(
        prog="ciliascope capabilities",
        description=(
            "Emit the engine's capabilities snapshot as YAML on stdout."
        ),
    )


def run(argv: list[str]) -> int:
    """Dispatcher entry point. ``ciliascope capabilities`` takes no flags."""
    _build_parser().parse_args(argv)
    emit_success(build_capabilities())
    return EXIT_SUCCESS


__all__ = ["run"]
