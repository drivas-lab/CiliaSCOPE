"""``ciliascope measure``: list and run measurement profiles.

* ``list-profiles`` names every measurement-profile preset in the knowledge
  pack's built-in, user, and lab layers, with its path, fingerprint, and the
  caveat on its numbers. An empty list means no preset is registered.
* ``run`` writes measurement CSVs from sample packages through
  :func:`ciliascope.measurement.run.run_measurement`; a refusal reaches the
  dispatcher as a coded error.
"""

from __future__ import annotations

import argparse

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.cli.tools.measure import add_measure_run_arguments, measure_run_request
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.errors import (
    EXIT_SUCCESS,
    CiliaScopeError,
    CiliaScopeErrorCode,
)
from ciliascope.knowledge import KnowledgePackError
from ciliascope.knowledge.registry import (
    read_measurement_profile_presets,
    report_unreadable_measurement_profile_presets,
)
from ciliascope.measurement.run import run_measurement


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope measure",
        description="Inspect and run measurement export.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    )
    subparsers.add_parser(
        "list-profiles",
        help="Enumerate available measurement profiles.",
    )
    add_measure_run_arguments(
        subparsers.add_parser(
            "run",
            help="Run measurement export over one or more sample packages.",
        )
    )
    return parser


def _list_profiles() -> int:
    # Each entry carries what a picker needs without opening the YAML. A
    # user or lab preset file this version cannot read is left out of the
    # list and named on stderr, so the presets that do read are still
    # listed. A packaged preset that does not read is a defect in the
    # install and is reported as a coded refusal rather than a traceback.
    try:
        reading = read_measurement_profile_presets()
    except KnowledgePackError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
            message=(
                "a measurement-profile preset in the knowledge pack could "
                f"not be read: {err}"
            ),
            context={"kind": "measurement_profile_preset"},
        ) from err
    report_unreadable_measurement_profile_presets(reading.unreadable)
    presets = reading.presets
    emit_success(
        {
            "profiles": [
                {
                    "name": preset.name,
                    "title": preset.title,
                    "summary": " ".join(preset.summary.split()),
                    "status": preset.status,
                    "caveat": " ".join(preset.caveat.split()),
                    "path": str(preset.source_path),
                    "fingerprint": preset.profile.fingerprint(),
                }
                for preset in presets
            ],
            "note": (
                "Presets are installed with the package and may be extended per user "
                "from ~/.ciliascope/knowledge/measurement_profiles/. Pass "
                "--profile with a path to ciliascope measure run to use a "
                "profile that is not a registered preset."
            ),
        }
    )
    return EXIT_SUCCESS


def _run_measurement(args: argparse.Namespace) -> int:
    # A nucleus-only run takes no profile; run_measurement refuses one by
    # name, so the profile is read here only when it will be used.
    if args.profile is not None and not args.nucleus_only:
        _require_measurement_profile(
            args.profile,
            minimum_nucleus_diameter_um=args.minimum_nucleus_diameter_um,
            confluence_area=args.confluence_area,
            excluded_edges=tuple(args.excluded_edges) if args.excluded_edges else None,
            minimum_cilium_length_um=args.minimum_cilium_length_um,
        )
    request = measure_run_request(args)
    result = run_measurement(request)
    # Notices travel in the success document, not on stderr, so a script that
    # parses the error stream is not handed prose and a person reading the
    # output still sees them.
    emit_success(
        {
            "output": str(request.output),
            "sample_count": len(request.sample_dirs),
            "notices": list(result.notices),
        }
    )
    return EXIT_SUCCESS


def _require_measurement_profile(
    path: str,
    *,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
) -> None:
    """Refuse a flag's file as argv when it is not a measurement profile.

    The profile is the file argv named; a path that does not exist, a
    document that is not YAML, or a document the profile contract
    refuses is the caller's to fix, not an engine failure to report. So is
    a minimum nucleus diameter given on the command line to a profile that
    already states one: the clash is between two arguments, and it is
    refused here as one, as ``batch run`` and ``batch measure`` refuse it.
    So is a confluence area that contradicts the one the profile states.
    """
    from ciliascope.measurement.effective_profile import stated_profile_for_run
    from ciliascope.measurement.profile_reading import MeasurementProfileUnusable

    try:
        stated_profile_for_run(
            path,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            confluence_area=confluence_area,
            excluded_edges=excluded_edges,
            minimum_cilium_length_um=minimum_cilium_length_um,
        )
    except MeasurementProfileUnusable as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=err.sentence,
            context={"flag": "--profile", "path": str(path)},
        ) from err


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "measure",
        argv,
        build_parser=_build_parser,
        handlers={
            "list-profiles": lambda _args: _list_profiles(),
            "run": _run_measurement,
        },
        message="ciliascope measure requires a sub-verb (list-profiles or run)",
    )


__all__ = ["run"]
