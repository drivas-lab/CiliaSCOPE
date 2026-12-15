"""One measurement run with prose output, run as ``python -m ciliascope.cli.tools.measure``.

The cohort-preparation bridge runs this module as a child process and reads
its streams: progress notes and a refusal go to stderr, and a refusal exits 2.
The dispatcher's ``ciliascope measure run`` takes the same arguments (added here
by :func:`add_measure_run_arguments`) and reports a refusal as the coded YAML
document a script parses. Both run
:func:`ciliascope.measurement.run.run_measurement`, which makes every check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ciliascope.contracts.measurement_profile import CONFLUENCE_AREA_MODES
from ciliascope.errors import CiliaScopeError
from ciliascope.contracts.sample_package_errors import SamplePackageIntegrityError
from ciliascope.measurement.run import MeasurementRunRequest, run_measurement
from ciliascope.measurement.estimator_execution import MeasurementRuntimeError
from ciliascope.cli._yaml_io import protect_output_streams


def main(argv: list[str] | None = None) -> int:
    """Write the measurement CSV bundle, or say on stderr why not."""

    protect_output_streams()
    request = measure_run_request(_build_parser().parse_args(argv))
    try:
        run_measurement(request, report=lambda note: print(note, file=sys.stderr))
    except (CiliaScopeError, SamplePackageIntegrityError, MeasurementRuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def add_measure_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the measurement-run arguments shared by both entry points."""

    parser.add_argument(
        "--profile",
        default=None,
        help="Path to the measurement profile YAML. Required unless --nucleus-only.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Output directory for the measurement CSV files. With several "
            "sample packages each gets a subdirectory named by its sample_id."
        ),
    )
    parser.add_argument(
        "--path-provider-fixture",
        default=None,
        help=(
            "CSV of cilium paths with columns cilium_id, point_index, row, "
            "col, plus sample_id when measuring several packages. Required "
            "when the profile's skeleton_path estimator is 'not_measured'; "
            "refused for 'medial_axis' and 'skeletonize', which derive "
            "centerlines from the cilium mask. Paths read from this file are "
            "measured with and reported in the tables; they are not stored on "
            "the package as its centerlines."
        ),
    )
    parser.add_argument(
        "--minimum-nucleus-diameter-um",
        type=float,
        default=None,
        help=(
            "Smallest equivalent diameter, in micrometres, a nucleus instance "
            "may have and still count as a cell. The packaged presets state "
            "none, because no diameter suits every cell line, and refuse a "
            "field carrying nucleus instances until one is given. Stating it "
            "changes the profile fingerprint, so runs under different minima "
            "stay distinguishable."
        ),
    )
    add_confluence_area_argument(parser)
    add_excluded_edges_argument(parser)
    add_minimum_cilium_length_argument(parser)
    parser.add_argument(
        "--image-channel-index",
        type=int,
        default=None,
        help=(
            "Zero-based image channel index to measure. Defaults to the "
            "channel bound to the cilium marker."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing measurement CSV outputs.",
    )
    parser.add_argument(
        "--nucleus-only",
        action="store_true",
        help=(
            "Measure a primary nucleus-instance sample package and write "
            "per_nucleus.csv without cilium outputs."
        ),
    )
    parser.add_argument(
        "--measurement-graph",
        action="store_true",
        help=(
            "Also write the measurement graph tables (objects, relationships, "
            "long-form rows, run record, quality control) beside the "
            "per-object CSVs, for cross-channel and multi-object analysis."
        ),
    )
    parser.add_argument(
        "sample_dirs",
        nargs="+",
        help="One or more sample-package directories.",
    )


def add_confluence_area_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--confluence-area``, shared by every verb that measures fields."""

    parser.add_argument(
        "--confluence-area",
        choices=CONFLUENCE_AREA_MODES,
        default=None,
        help=(
            "Which nucleus pixels confluence_nuclei_area_fraction counts. "
            "all_nucleus_foreground counts every pixel of the nucleus mask, "
            "including debris smaller than a nucleus. "
            "nuclei_meeting_minimum_diameter counts only the objects at least "
            "as large as --minimum-nucleus-diameter-um (or the profile's stated "
            "minimum): the nuclei total_nuclei counts, or for a nucleus mask "
            "without instance ids its connected blobs, where touching nuclei "
            "are judged as one blob. Without any minimum it has nothing to "
            "apply, counts every pixel, and the run says so. Defaults to what "
            "the profile states, which for the packaged presets is "
            "all_nucleus_foreground. Choosing nuclei_meeting_minimum_diameter "
            "changes the profile fingerprint."
        ),
    )


def add_excluded_edges_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--exclude-edge``, shared by every verb that measures fields."""

    parser.add_argument(
        "--exclude-edge",
        choices=("top", "bottom", "left", "right"),
        action="append",
        dest="excluded_edges",
        default=None,
        help=(
            "Leave out cilia and nuclei touching this image edge from every "
            "statistic; repeat for more edges. They stay in the tables, named "
            "in the excluded_by column. Leaving them out does not correct edge "
            "bias in nucleus density or nearest-neighbour distance."
        ),
    )


def add_minimum_cilium_length_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--exclude-cilia-shorter-than-um``, shared by every verb that measures fields.

    It sets the profile's ``minimum_cilium_length_um``. The flag is named for
    what it does to the measured tables so that it cannot be read as the
    detection bound ``--min-cilium-length-um``, which removes objects before
    they are measured.
    """

    parser.add_argument(
        "--exclude-cilia-shorter-than-um",
        dest="minimum_cilium_length_um",
        type=float,
        default=None,
        help=(
            "Leave out of every count and statistic each cilium whose measured "
            "length_um, in micrometres, is shorter than this; zero or more, and "
            "without the flag what the profile states (the packaged presets "
            "state none, so every cilium counts). A shorter cilium, or one whose "
            "length could not be measured, stays in per_cilium.csv with its "
            "measurements and is named in excluded_by, but enters no statistic "
            "and ciliates no nucleus. This acts on the measured tables; it is "
            "not the detection bound --min-cilium-length-um, which removes "
            "objects before they are measured. A positive value is recorded as "
            "the profile's minimum_cilium_length_um and changes its fingerprint."
        ),
    )


def measure_run_request(args: argparse.Namespace) -> MeasurementRunRequest:
    """The run request that parsed measurement-run arguments describe."""

    return MeasurementRunRequest(
        sample_dirs=tuple(Path(sample) for sample in args.sample_dirs),
        output=Path(args.output),
        profile_path=None if args.profile is None else Path(args.profile),
        path_provider_fixture=(
            None if args.path_provider_fixture is None else Path(args.path_provider_fixture)
        ),
        minimum_nucleus_diameter_um=args.minimum_nucleus_diameter_um,
        confluence_area=args.confluence_area,
        excluded_edges=tuple(args.excluded_edges) if args.excluded_edges else None,
        minimum_cilium_length_um=args.minimum_cilium_length_um,
        image_channel_index=args.image_channel_index,
        channel_index_option="--image-channel-index",
        force=args.force,
        nucleus_only=args.nucleus_only,
        measurement_graph=args.measurement_graph,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ciliascope.cli.tools.measure",
        description="Write measurement CSV files from sample packages.",
    )
    add_measure_run_arguments(parser)
    return parser


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
