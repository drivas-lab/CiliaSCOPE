"""``ciliascope analyze``: run a cohort analysis from a written manifest.

The measurement verbs stop at per-sample CSVs. This verb carries them
through to a cohort comparison without writing Python: a researcher writes
one cohort manifest and runs

    ciliascope analyze run \\
        --manifest cohort.yaml --output analysis/

to get the run directory of tables, figures, and captions.

Sub-verbs:

* ``run``: execute every analysis family the manifest declares.

The manifest is the schema-checked cohort format already read by
:func:`ciliascope.analysis.manifest_run.cohort_manifest.load_cohort_manifest`; this verb
adds no second format.

Step derivation
---------------

The manifest declares what to analyse (``analyses_by_family``) rather
than which step objects to build, so this verb derives one two-condition
comparison per declared family. Each step covers that family's complete
property set, which is what the comparison step itself requires, and
takes the manifest's ``reference_condition`` as the reference arm.

The other arm is the remaining condition. A cohort carrying more than
two conditions is refused rather than guessed at: choosing which
contrast to run is a scientific decision, and picking one silently would
put an unstated choice behind a published figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode


_DEFAULT_ANALYSIS_RUN_ID = "analysis_run"


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope analyze",
        description="Run a cohort analysis from a written cohort manifest.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    )
    run_parser = subparsers.add_parser(
        "run",
        help="Execute every analysis family the cohort manifest declares.",
    )
    run_parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the cohort manifest YAML.",
    )
    run_parser.add_argument(
        "--output",
        required=True,
        help="Directory to write the analysis run directory into.",
    )
    run_parser.add_argument(
        "--analysis-run-id",
        default=_DEFAULT_ANALYSIS_RUN_ID,
        help=(
            "Name of the run directory created under --output. "
            f"Defaults to {_DEFAULT_ANALYSIS_RUN_ID!r}."
        ),
    )
    run_parser.add_argument(
        "--pre-registration",
        default=None,
        help=(
            "Path to the pre-registration document. Required by the runner "
            "for a confirmatory cohort."
        ),
    )
    run_parser.add_argument(
        "--analysis-plan",
        default=None,
        help="Path to an analysis plan the derived steps are checked against.",
    )
    run_parser.add_argument(
        "--annotator-id",
        action="append",
        default=None,
        dest="annotator_ids",
        help=(
            "Annotator whose work the cohort contains. Repeat once per "
            "annotator. Required alongside --pre-registration and "
            "--analysis-plan for a confirmatory cohort."
        ),
    )
    run_parser.add_argument(
        "--project-lead-email",
        default=None,
        help="Approval identity, when the manifest requires project-lead approval.",
    )
    return parser


def _comparison_condition(manifest: CohortManifest) -> tuple[str, str]:
    """Return the (reference, comparison) condition pair for the cohort.

    Refuses rather than guesses whenever the pair is not determined: a
    missing reference arm, a single condition with nothing to compare it
    against, or more than two conditions where several contrasts are
    possible and the manifest does not say which one is wanted.
    """

    conditions = sorted({sample.condition for sample in manifest.samples})
    reference = manifest.reference_condition
    if reference is None:
        raise ValueError(
            "cohort manifest must declare reference_condition to run a "
            "comparison; it names the arm every other condition is "
            "compared against"
        )
    others = [condition for condition in conditions if condition != reference]
    if not others:
        raise ValueError(
            f"cohort manifest declares only the reference condition "
            f"{reference!r}; a comparison needs a second condition"
        )
    if len(others) > 1:
        raise ValueError(
            f"cohort manifest carries conditions {conditions} against "
            f"reference {reference!r}; this verb runs one two-condition "
            "comparison per analysis family and will not choose among "
            f"{others} on your behalf"
        )
    return reference, others[0]


def _steps_for_manifest(manifest: CohortManifest):
    """Derive one comparison step per declared analysis family."""

    from ciliascope.analysis.manifest_run.comparison_step import ComparisonStep

    reference, condition = _comparison_condition(manifest)
    if not manifest.analyses_by_family:
        raise ValueError(
            "cohort manifest declares no analysis family; there is nothing "
            "to analyse"
        )
    return tuple(
        ComparisonStep(
            step_id=f"{family_id}_comparison",
            analysis_family_id=family_id,
            property_names=tuple(family.properties),
            reference_condition=reference,
            condition=condition,
        )
        for family_id, family in sorted(manifest.analyses_by_family.items())
    )


def _run_analysis(args: argparse.Namespace) -> int:
    from ciliascope.analysis.manifest_run import runner
    from ciliascope.analysis.manifest_run.cohort_manifest import load_cohort_manifest

    # A manifest that is missing, unparseable, or that does not
    # determine one two-condition comparison is the caller's input;
    # it is refused as invalid_cli_argument naming the manifest rather
    # than reaching the dispatcher as an uncaught reader exception.
    try:
        manifest = load_cohort_manifest(
            args.manifest,
            project_lead_email=args.project_lead_email,
        )
        steps = _steps_for_manifest(manifest)
    except (OSError, yaml.YAMLError, ValueError, TypeError) as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"--manifest {args.manifest}: {err}",
            context={"flag": "--manifest", "manifest": str(args.manifest)},
        ) from err
    result = runner.run(
        manifest,
        steps,
        output_dir=args.output,
        analysis_run_id=args.analysis_run_id,
        pre_registration_path=args.pre_registration,
        analysis_plan_path=args.analysis_plan,
        annotator_ids=args.annotator_ids,
    )
    reference, condition = _comparison_condition(manifest)
    emit_success(
        {
            "analysis_run_id": result.analysis_run_id,
            "run_dir": str(result.run_dir),
            "ciliascope_version": result.ciliascope_version,
            "cohort_name": manifest.cohort_name,
            "reference_condition": reference,
            "condition": condition,
            "steps": [
                {
                    "step_id": step.step_id,
                    "analysis_family_id": step.analysis_family_id,
                    "property_names": list(step.property_names),
                }
                for step in steps
            ],
            "artifacts": [dict(step_result) for step_result in result.step_results],
            "analysis_run_manifest": str(
                Path(result.run_dir) / "analysis_run.yaml"
            ),
        }
    )
    return EXIT_SUCCESS


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "analyze",
        argv,
        build_parser=_build_parser,
        handlers={"run": _run_analysis},
        message="ciliascope analyze requires a sub-verb (run)",
    )


__all__ = ["run"]
