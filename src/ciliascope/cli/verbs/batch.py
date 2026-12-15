"""``ciliascope batch``: measure every field in delivered folders.

Sub-verbs:

* ``plan``: resolve folders into fields and report what would run,
  without loading a model. Every refusal a run can earn is raised here,
  so an operator can find out that a folder is unreadable in seconds
  rather than after an hour of inference.
* ``predict``: run the conditioned cascade over every field and build
  a sample package from what it produced, without measuring. The first
  of two passes for an operator who wants to edit the predicted masks
  before anything is measured.
* ``measure``: read a ``predict`` pass's packages, measure each one
  (edited or not), and concatenate the per-cilium, per-nucleus and
  per-field tables. The second of the two passes.
* ``run``: run the conditioned cascade over every field, build a
  sample package from what it produced, measure each package, and
  concatenate the per-cilium, per-nucleus and per-field tables. Resumable:
  re-running against the same output directory reuses fields already
  measured under the same models and profile.

``predict`` and ``run`` take ``--min-cilium-length-um`` and
``--max-cilium-length-um``, the length span a found cilium must fall inside
to be kept. See ``ciliascope batch predict --help`` for both defaults.
Changing the span requires a new prediction for that field.

The measurement profile is named either by preset or by path. A preset
name is resolved through the knowledge pack, so the common case does
not require the operator to know where the packaged YAML lives.
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.batch.field_plan import FolderPlan
from ciliascope.io.folder_run_layout import RUN_RECORD_NAME
from ciliascope.cli._cilium_length_flags import (
    add_cilium_length_arguments,
    cilium_length_bounds_from_args,
)
from ciliascope.cli._yaml_io import YamlArgumentParser, emit_success
from ciliascope.cli.tools.measure import (
    add_confluence_area_argument,
    add_excluded_edges_argument,
    add_minimum_cilium_length_argument,
)
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.io.yaml_files import read_yaml, read_yaml_mapping_or_none
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.batch.run_stop import RunStopped
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode
from ciliascope.knowledge import KnowledgePackError
from ciliascope.knowledge.registry import (
    read_measurement_profile_presets,
    report_unreadable_measurement_profile_presets,
)

if TYPE_CHECKING:
    from ciliascope.cohort.folder_measurement import FolderMeasurement


def _add_output_argument(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--output",
        required=True,
        help="Directory for the packages, per-field CSVs, and run record.",
    )


def _add_profile_argument(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--profile",
        required=True,
        help=(
            "Measurement profile: a preset name from "
            "'ciliascope measure list-profiles', or a path to a profile YAML."
        ),
    )
    sub.add_argument(
        "--minimum-nucleus-diameter-um",
        type=float,
        default=None,
        help=(
            "Smallest equivalent diameter, in micrometres, a nucleus "
            "instance may have and still count as a cell. The packaged "
            "presets state none and refuse a field carrying nucleus "
            "instances until one is stated; this supplies it, and the "
            "stated profile is written beside the run record."
        ),
    )
    add_confluence_area_argument(sub)
    add_excluded_edges_argument(sub)
    add_minimum_cilium_length_argument(sub)


def _add_model_pairing_arguments(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--model-root",
        default=None,
        help=(
            "Optional user model root holding models as "
            "<root>/<role>/<profile_id>/. Without it the model packs of the "
            "release install and the per-user root (~/.ciliascope/models) are "
            "searched, the same way the plugin's model pickers find them."
        ),
    )
    sub.add_argument(
        "--cilium-profile-id",
        required=True,
        help="Installed cilium profile id to run.",
    )
    sub.add_argument(
        "--nucleus-profile-id",
        required=True,
        help="Installed nucleus profile id to pair with it.",
    )
    sub.add_argument(
        "--multiple-cilia-per-nucleus",
        action="store_true",
        help=(
            "Declare a multiciliated object type: a nucleus may parent "
            "several cilia and no parent link is withdrawn. Without it "
            "the solitary primary-cilium rule keeps the nearest claimant, "
            "the same rule the plugin's link tool applies."
        ),
    )


def _add_annotator_and_cohort_arguments(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--annotator",
        required=True,
        help=(
            "Identity accountable for this run, stamped on every "
            "measured row. The masks are model output and nothing here "
            "claims otherwise; this records who ran the models, which "
            "is what makes the rows traceable to a person."
        ),
    )
    sub.add_argument(
        "--cohort-name",
        required=True,
        help=(
            "Name for this measured cohort, recorded in the run record "
            "so a later comparison can identify the group."
        ),
    )


def _add_stain_arguments(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--channel-stain",
        action="append",
        default=[],
        metavar="CHANNEL=MARKER",
        help=(
            "Repeatable. Correct the stain the files of one channel carry, for "
            "fields delivered as one TIFF per channel whose stains a built-in "
            "filename convention reads from the channel number: CHANNEL is "
            "the channel as the file names label it (C02 of 'Pos001--C02.tif'), "
            "MARKER a marker id of the marker library, as in "
            "--packed-channel-map. The correction holds for every folder of "
            "the run: every field whose file names read that channel's stain "
            "takes the stain named, and that channel's stain is recorded as "
            "the person's (user_confirmed). Channels not named keep the "
            "stains read (inferred). A stain named here stands over the one "
            "the run folder's channel record gives that channel, and a stain "
            "recorded for one image alone stands over both. Example for Leica "
            "MICA fields imaged DAPI, "
            "ARL13B, Smoothened: --channel-stain C02=smo."
        ),
    )
    sub.add_argument(
        "--packed-channel-map",
        default=None,
        help=(
            "YAML file naming the biological marker on each zero-based TIFF "
            "source plane, for example 'channels: {0: arl13b, 2: dapi}'. "
            "Needed only when each field is one packed multi-channel TIFF. When "
            "the planes carry several cilium stains and none is ARL13B, "
            "'cilium_model_channel: N' names the plane the cilium model reads."
        ),
    )


def _add_confirm_pixel_size_argument(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--confirm-pixel-size",
        action="append",
        default=[],
        metavar="IMAGE=UM_PER_PX",
        help=(
            "Repeatable. State which pixel size one image is run at, choosing "
            "a value the image itself states, as the plugin's Load images tab "
            "does: IMAGE is the field's first channel file and UM_PER_PX the "
            "value, in micrometres per pixel, as a refusal names them. The "
            "image is read and the value must be one it states to six "
            "significant digits. A value its OME block, resolution tags, "
            "ImageJ block, Keyence block or Leica sidecar "
            "states settles a conflict among its sources in that source's "
            "favour (a sample_metadata.yaml or annotation.yaml that "
            "contradicts it, for one) and is recorded with that source. A "
            "value only a record beside the image states is refused. No "
            "other image is affected."
        ),
    )


def _pixel_size_decisions(entries: list[str]) -> dict[str, object]:
    """The decisions ``--confirm-pixel-size`` gives, by image.

    Each entry is checked against its image here, before any field is
    planned
    (:func:`ciliascope.io.calibration.pixel_size_probes.image_stated_pixel_size_decision`),
    so a mistyped value or a path to the wrong file is refused at once
    rather than leaving its field out of the run.
    """

    from ciliascope.io.calibration.pixel_size_calibration import (
        pixel_size_outside_accepted_range,
    )
    from ciliascope.io.calibration.pixel_size_probes import (
        PixelSizeStatementRefused,
        image_stated_pixel_size_decision,
        pixel_size_decision_key,
    )

    decisions: dict[str, object] = {}
    for entry in entries:
        image_text, separator, value_text = str(entry).rpartition("=")

        def refuse(reason: str) -> CiliaScopeError:
            return CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--confirm-pixel-size {entry}: {reason.rstrip('.')}.",
                context={"flag": "--confirm-pixel-size", "value": str(entry)},
            )

        try:
            stated = float(value_text)
        except ValueError:
            stated = float("nan")
        if not separator or not image_text or not math.isfinite(stated) or stated <= 0:
            raise refuse(
                "write it as IMAGE=UM_PER_PX, the image's first channel file "
                "and a positive pixel size in µm/px"
            )
        out_of_range = pixel_size_outside_accepted_range(stated)
        if out_of_range is not None:
            raise refuse(out_of_range)
        image = Path(image_text)
        if not image.is_file():
            raise refuse(f"{image} is not a file")
        try:
            decisions[pixel_size_decision_key(image)] = image_stated_pixel_size_decision(
                (image,), stated
            )
        except PixelSizeStatementRefused as err:
            if err.unreadable is not None:
                # The entry already names the file.
                raise refuse(f"the file {err.unreadable.reason}") from err
            raise refuse(
                f"{err}; only a value the image itself states is taken here"
            ) from err
    return decisions


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope batch",
        description="Measure every field of view in one or more folders.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand", required=True, title="subcommands",
        parser_class=YamlArgumentParser,
    )

    plan = subparsers.add_parser(
        "plan", help="Report the fields a run would measure, without running."
    )
    plan.add_argument(
        "folders",
        nargs="+",
        help=(
            "One or more source folders, each holding one TIFF per "
            "channel per field of view."
        ),
    )
    _add_stain_arguments(plan)
    _add_confirm_pixel_size_argument(plan)
    plan.add_argument(
        "--convention",
        default=None,
        help=(
            "Channel convention name. Detected from the filenames when "
            "omitted; naming one refuses a folder it does not read "
            "rather than falling back to detection."
        ),
    )

    predict = subparsers.add_parser(
        "predict",
        help=(
            "Run and package every field, without measuring, so the "
            "packages can be opened and edited before 'batch measure'."
        ),
    )
    predict.add_argument(
        "folders",
        nargs="+",
        help=(
            "One or more source folders, each holding one TIFF per "
            "channel per field of view."
        ),
    )
    _add_stain_arguments(predict)
    _add_confirm_pixel_size_argument(predict)
    predict.add_argument(
        "--convention",
        default=None,
        help=(
            "Channel convention name. Detected from the filenames when "
            "omitted; naming one refuses a folder it does not read "
            "rather than falling back to detection."
        ),
    )
    _add_output_argument(predict)
    _add_model_pairing_arguments(predict)
    _add_annotator_and_cohort_arguments(predict)
    add_cilium_length_arguments(predict)

    measure = subparsers.add_parser(
        "measure",
        help=(
            "Measure the packages a 'batch predict' pass wrote and join "
            "their tables."
        ),
    )
    _add_output_argument(measure)
    _add_profile_argument(measure)

    run = subparsers.add_parser("run", help="Run, package, and measure every field.")
    run.add_argument(
        "folders",
        nargs="+",
        help=(
            "One or more source folders, each holding one TIFF per "
            "channel per field of view."
        ),
    )
    _add_stain_arguments(run)
    _add_confirm_pixel_size_argument(run)
    run.add_argument(
        "--convention",
        default=None,
        help=(
            "Channel convention name. Detected from the filenames when "
            "omitted; naming one refuses a folder it does not read "
            "rather than falling back to detection."
        ),
    )
    _add_output_argument(run)
    _add_profile_argument(run)
    _add_model_pairing_arguments(run)
    _add_annotator_and_cohort_arguments(run)
    add_cilium_length_arguments(run)

    return parser


def _resolve_profile_path(profile: str) -> Path:
    """Resolve a preset name or a path to a profile YAML.

    A name is tried against the registered presets first and a path
    second, so the documented preset names keep working even in a
    directory that happens to hold a file of the same name.
    """

    try:
        reading = read_measurement_profile_presets()
    except KnowledgePackError as err:
        # A packaged preset that does not read, or a lab pack directory
        # that is not one. Left unhandled it would reach the operator as
        # an engine-internal fault rather than naming the file.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
            message=(
                "a measurement-profile preset in the knowledge pack could "
                f"not be read: {err}"
            ),
            context={"kind": "measurement_profile_preset"},
        ) from err
    presets = {preset.name: preset for preset in reading.presets}
    candidate = Path(profile)
    unreadable = reading.unreadable_named(profile)
    if profile not in presets and not candidate.is_file() and unreadable is not None:
        # The person named a preset that exists on disk but cannot be read.
        # "Not a registered preset" would send them looking for a typo.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
            message=(
                f"--profile {profile!r} names the {unreadable.layer} preset in "
                f"{unreadable.path}, which this version of CiliaSCOPE cannot "
                f"read: {unreadable.reason}"
            ),
            context={
                "kind": "measurement_profile",
                "value": profile,
                "unreadable_path": str(unreadable.path),
                "reason": unreadable.reason,
            },
        )
    # Any other user or lab preset file this version cannot read is left out
    # of the presets rather than stopping the run; it is named on stderr so
    # the person knows it is not on offer.
    report_unreadable_measurement_profile_presets(reading.unreadable)
    if profile in presets:
        return Path(presets[profile].source_path)
    if candidate.is_file():
        return candidate
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
        message=(
            f"--profile {profile!r} is neither a registered preset nor an "
            f"existing file. Registered presets: {sorted(presets)}"
        ),
        context={
            "kind": "measurement_profile",
            "value": profile,
            "registered_presets": sorted(presets),
        },
    )


def _resolve_packed_channel_map(path: str | None) -> tuple[dict[int, str] | None, int | None]:
    """Read a headless packed-TIFF source-plane map from YAML.

    ``channels`` maps each zero-based source plane to its marker, and the
    optional ``cilium_model_channel`` names the plane the cilium model
    reads, for images whose stains do not settle it (several cilium stains,
    none of them ARL13B). Returns the plane map and the named plane,
    ``None`` when none is named; both ``None`` without a map.
    """

    if path is None:
        return None, None
    source = Path(path)
    if not source.is_file():
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"--packed-channel-map does not name a file: {source}",
            context={"packed_channel_map": str(source)},
        )
    try:
        payload = read_yaml(source)
    except Exception as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"could not read --packed-channel-map {source}: {err}",
            context={"packed_channel_map": str(source)},
        ) from err
    if not isinstance(payload, Mapping) or not isinstance(payload.get("channels"), Mapping):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--packed-channel-map {source} must contain a 'channels' mapping "
                "from zero-based TIFF source planes to marker ids"
            ),
            context={"packed_channel_map": str(source)},
        )
    bindings: dict[int, str] = {}
    for raw_plane, raw_marker in payload["channels"].items():
        if isinstance(raw_plane, bool):
            plane = -1
        elif isinstance(raw_plane, int):
            plane = raw_plane
        elif isinstance(raw_plane, str) and raw_plane.strip().isdigit():
            plane = int(raw_plane.strip())
        else:
            plane = -1
        marker_id = raw_marker.strip() if isinstance(raw_marker, str) else ""
        if plane < 0 or not marker_id or plane in bindings:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=(
                    f"--packed-channel-map {source} has an invalid channel entry "
                    f"{raw_plane!r}: {raw_marker!r}"
                ),
                context={"packed_channel_map": str(source)},
            )
        bindings[plane] = marker_id
    named = payload.get("cilium_model_channel")
    if named is not None and (
        isinstance(named, bool) or not isinstance(named, int) or named not in bindings
    ):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--packed-channel-map {source} names cilium_model_channel {named!r}, "
                "which is not one of the source planes its 'channels' mapping names"
            ),
            context={"packed_channel_map": str(source)},
        )
    return bindings, named


def _named_channel_stains(entries: list[str]) -> tuple[tuple[str, str], ...]:
    """The stains ``--channel-stain`` names, as ``(channel, marker id)`` in the order given.

    Kept as pairs, not a mapping, so a channel given twice reaches the check
    that refuses it rather than silently keeping its last stain.
    """

    named: list[tuple[str, str]] = []
    for entry in entries:
        channel, separator, marker_id = entry.partition("=")
        channel, marker_id = channel.strip(), marker_id.strip()
        if not separator or not channel or not marker_id:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=(
                    f"--channel-stain {entry!r} is not CHANNEL=MARKER, for example "
                    "--channel-stain C02=smo"
                ),
                context={"channel_stain": entry},
            )
        named.append((channel, marker_id))
    return tuple(named)


def _stain_corrections(args: argparse.Namespace) -> dict[str, str]:
    """The run's stain corrections, from ``--channel-stain``."""

    from ciliascope.batch.channel_stain_naming import (
        ChannelStainNamingRefusal,
        named_channel_stain_corrections,
    )

    named = _named_channel_stains(args.channel_stain)
    try:
        return named_channel_stain_corrections(
            list(args.folders), named, convention_name=args.convention
        )
    except ChannelStainNamingRefusal as err:
        raise CiliaScopeError(
            code=err.code, message=f"--channel-stain: {err.message}", context=dict(err.context)
        ) from err


def _planned_folders(args: argparse.Namespace) -> tuple[FolderPlan, ...]:
    """Resolve every folder as a run of the command would plan it."""
    from ciliascope.batch.field_plan import plan_folders

    packed_channel_bindings, packed_cilium_model_channel = _resolve_packed_channel_map(
        args.packed_channel_map
    )
    return plan_folders(
        args.folders,
        convention_name=args.convention,
        packed_channel_bindings=packed_channel_bindings,
        packed_cilium_model_channel=packed_cilium_model_channel,
        pixel_size_decisions=_pixel_size_decisions(args.confirm_pixel_size),
        stain_corrections=_stain_corrections(args),
    )


def _plan(args: argparse.Namespace) -> int:
    from ciliascope.batch.field_plan import channel_convention_record

    plans = _planned_folders(args)
    emit_success(
        {
            "sources": [
                {
                    "folder": str(plan.folder),
                    **channel_convention_record(plan.convention),
                    "field_count": len(plan.jobs),
                    "unclassified_files": [str(p) for p in plan.skipped],
                    "fields_missing_a_channel": list(plan.incomplete),
                    "fields_missing_a_channel_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.incomplete_reasons
                    ],
                    "fields_unreadable": [prefix for prefix, _ in plan.unreadable],
                    "fields_unreadable_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.unreadable
                    ],
                    "fields_uncalibrated": list(plan.uncalibrated),
                    "pixel_size_reports": list(plan.pixel_size_reports),
                    "fields_calibration_conflict": [
                        conflict.field_prefix
                        for conflict in plan.calibration_conflicts
                    ],
                    "calibration_conflicts": [
                        conflict.as_record()
                        for conflict in plan.calibration_conflicts
                    ],
                    "fields_on_another_cilium_stain": [
                        image.as_record() for image in plan.on_another_cilium_stain
                    ],
                    "fields": [
                        {
                            "sample_id": job.sample_id,
                            "nucleus_image": str(job.nucleus_image_path),
                            "nucleus_image_plane": job.nucleus_image_source.plane_index,
                            "nucleus_marker_id": job.nucleus_marker_id,
                            "cilium_image": str(job.cilium_image_path),
                            "cilium_image_plane": job.cilium_image_source.plane_index,
                            "cilium_marker_id": job.cilium_marker_id,
                            "signal_channels": [
                                {
                                    "marker_id": marker_id,
                                    "marker_id_source": marker_id_source,
                                    "image": str(source.path),
                                    "image_plane": source.plane_index,
                                }
                                for (marker_id, source), marker_id_source in zip(
                                    job.signal_image_sources,
                                    job.signal_marker_id_sources,
                                    strict=True,
                                )
                            ],
                            "nucleus_marker_id_source": job.nucleus_marker_id_source,
                            "marker_id_source": job.cilium_marker_id_source,
                            "pixel_size_um": job.pixel_size_um,
                            "pixel_size_um_source": job.pixel_size_source,
                        }
                        for job in plan.jobs
                    ],
                }
                for plan in plans
            ],
            "total_fields": sum(len(plan.jobs) for plan in plans),
        }
    )
    return EXIT_SUCCESS


def _measurement_workspace_root() -> Path:
    """The workspace whose measured-cohort ledger a completed run records into.

    Defaults to this installation's mutable workspace, the same root the
    plugin and the annotation ledger use. ``CILIASCOPE_WORKSPACE_ROOT`` overrides
    it, mirroring the annotator-identity override the sibling verbs already
    honor, so a run can be pointed at a scratch workspace without disturbing
    the operator's real one.
    """

    override = os.environ.get("CILIASCOPE_WORKSPACE_ROOT", "").strip()
    if override:
        return Path(override)
    from ciliascope.preferences.workspace_layout import preferred_workspace_root

    return preferred_workspace_root(None, Path.home())


def _ledger_document(measurement: FolderMeasurement) -> dict[str, object]:
    """What the result document says of the run's place in the list Compare reads.

    A complete or partial run is registered there; one that did not settle
    so, or whose registration failed, still has its tables and record on
    disk, and the reason it is not listed is given rather than dropped.
    """

    if measurement.ledger_path is not None:
        return {"registered": True, "ledger": str(measurement.ledger_path)}
    return {"registered": False, "reason": measurement.not_registered_reason}


_STOPPED_RUN_NOT_REGISTERED = {
    "registered": False,
    "reason": "The run stopped before it finished, so Compare does not list it.",
}
"""What a stopped run's result document says of the ledger. A stopped run is
failed whether or not its record could be written, and when it could not, the
record on disk is an earlier run's, which must not be registered over this
run's tables; so a stopped run is never registered."""


def _settled_run_record(
    output_dir: Path, stopped: RunStopped | None
) -> Mapping[str, object] | None:
    """The run record the command just wrote, for its result document.

    A run that stopped may not have been able to write it, or may have
    written it where the cause of the stop makes it unreadable; the
    document then repeats nothing from a record rather than an earlier
    run's.
    """

    path = Path(output_dir) / RUN_RECORD_NAME
    if stopped is None:
        return read_yaml(path)
    if not stopped.record_written:
        return None
    return read_yaml_mapping_or_none(path)


def _recorded_pixel_size_reports(record: Mapping[str, object] | None) -> list[str]:
    """What the run record says about each field's pixel size, per folder.

    The run record keeps the planner's per-field sentences: why a field
    was left out for want of a pixel size, a sidecar that was not used,
    sources that differ. They are
    repeated in the verb's output, each prefixed with its folder's name,
    so a field named under ``uncalibrated_fields`` comes with its reason.
    """

    sources = record.get("sources") if isinstance(record, Mapping) else None
    reports: list[str] = []
    for source in sources or ():
        if not isinstance(source, Mapping):
            continue
        folder = Path(str(source.get("folder", ""))).name
        for report in source.get("pixel_size_reports") or ():
            reports.append(f"{folder}: {report}")
    return reports


def _recorded_unreadable_fields(record: Mapping[str, object] | None) -> list[str]:
    """Each field left out for a file that cannot be read, with the reader's sentence.

    As ``"<folder>: <field>: <sentence>"``, from the run record's sources,
    so the verb's output says which file of the field and why.
    """

    sources = record.get("sources") if isinstance(record, Mapping) else None
    fields: list[str] = []
    for source in sources or ():
        if not isinstance(source, Mapping):
            continue
        folder = Path(str(source.get("folder", ""))).name
        for entry in source.get("fields_unreadable_reasons") or ():
            if isinstance(entry, Mapping):
                fields.append(f"{folder}: {entry.get('field')}: {entry.get('reason')}")
    return fields


def _recorded_review_status(record: Mapping[str, object] | None) -> object:
    """The run record's statement of who produced and who edited the masks.

    The success document of ``batch run`` and of ``batch measure`` repeats
    the record's own sentence, so the command and the record beside the
    tables never describe one run in two ways.
    """

    return record.get("review_status") if isinstance(record, Mapping) else None


def _notice_documents(summary) -> list[dict[str, object]]:
    """The run's notices for the success document, each once.

    Like ``ciliascope measure run``, notices travel under ``notices`` in the
    success document rather than on stderr. A folder reports each distinct
    notice once with ``fields``, how many of the ``of_fields`` measured fields
    carried it.
    """

    return [notice.to_record() for notice in summary.notices]


# The error a run whose record says ``failed`` ends with, by sub-verb.
# Prediction: ``backend_not_runnable`` covers "a supervised inference run
# failed". Measurement, alone or after prediction in one pass:
# ``measurement_execution_failure``, a failure at execution on the inputs
# given. Each failed image keeps its own code under ``failed_fields``.
# ``failure_kind`` says what failed as a whole (no runner kind fits a run
# in which every image failed for its own reason).
_NOTHING_PRODUCED = {
    "predict": (CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE, "predicted", "no_image_predicted"),
    "measure": (
        CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE,
        "measured",
        "no_image_measured",
    ),
    "run": (CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE, "measured", "no_image_measured"),
}


def _refuse_a_run_that_stopped_or_produced_nothing(
    summary, stopped: RunStopped | None, *, verb: str
) -> None:
    """End a run whose record says ``failed`` with a non-zero exit.

    The result document is already on stdout, with ``terminal_status``,
    ``run_error`` and ``failed_fields`` as the run record holds them; this
    adds the error on stderr. A run that stopped part way is refused with
    the code and sentence of its stop (how many images were done, and why
    it stopped). One that ran to the end without predicting or measuring
    any image is refused with the code for that. A partial run, which did
    produce something, and a cancelled one are not refused.
    """

    failed_fields = [
        {
            "sample_id": outcome.sample_id,
            "error_code": outcome.error_code,
            "error_message": outcome.error_message,
        }
        for outcome in summary.failed
    ]
    if stopped is not None:
        raise CiliaScopeError(
            code=stopped.code,
            message=f"batch {verb}: {stopped.message}",
            context={**stopped.context, "failed_fields": failed_fields},
        )
    if summary.terminal_status != "failed":
        return
    code, participle, failure_kind = _NOTHING_PRODUCED[verb]
    # When every image failed for the same coded reason (each model result
    # unusable, say), the run ends with that code; the run kind's own code is
    # for images that failed for different reasons.
    image_codes = {outcome.error_code for outcome in summary.failed}
    if len(image_codes) == 1:
        (only,) = image_codes
        if only in CiliaScopeErrorCode._value2member_map_:
            code = CiliaScopeErrorCode(only)
    message = (
        f"batch {verb}: no image was {participle}; failed_fields in the result "
        "document on stdout gives each image's reason."
    )
    if not summary.outcomes:
        # Nothing was attempted: planning left every image out, or there was
        # none. The runner code would name a missing runtime and the failed
        # list is empty, so the refusal says what kept the images out.
        code, message, failure_kind = _nothing_planned(summary, verb=verb, participle=participle)
    raise CiliaScopeError(
        code=code,
        message=message,
        context={
            "failure_kind": failure_kind,
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "run_record": str(summary.output_dir / RUN_RECORD_NAME),
            "failed_fields": failed_fields,
        },
    )


def _nothing_planned(
    summary, *, verb: str, participle: str
) -> tuple[CiliaScopeErrorCode, str, str]:
    """The code, sentence and failure kind of a run in which no image was attempted.

    An image is left out at planning for a file that cannot be read, for
    want of a pixel size, for pixel sizes that disagree, or for a missing
    channel; the run record names each one under its folder. The code is
    ``missing_measurement_input`` when an image lacked a channel or had a
    file that cannot be read, otherwise the pixel-size code for what kept
    every image out, and the run's own failure code when there was no image
    at all.
    """

    unreadable = len(summary.unreadable_fields)
    uncalibrated = len(summary.uncalibrated_fields)
    conflicting = len(summary.calibration_conflict_fields)
    incomplete = len(summary.incomplete_fields)
    if not (unreadable or uncalibrated or conflicting or incomplete):
        return (
            _NOTHING_PRODUCED[verb][0],
            f"batch {verb}: no image was {participle}, because the run found no "
            "image to work on.",
            "no_image_planned",
        )

    def count(number: int, what: str) -> str:
        return f"{number} {'image' if number == 1 else 'images'} {what}"

    reasons = ", ".join(
        count(number, what)
        for number, what in (
            (unreadable, "with a file that cannot be read"),
            (uncalibrated, "without a usable pixel size"),
            (conflicting, "whose pixel-size sources disagree"),
            (incomplete, "missing a channel"),
        )
        if number
    )
    if incomplete or unreadable:
        code = CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT
    elif uncalibrated:
        code = CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE
    else:
        code = CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT
    return (
        code,
        f"batch {verb}: no image was {participle}, because every image was left "
        f"out before the run ({reasons}); the run record names each one and why.",
        "no_image_planned",
    )


def _run(args: argparse.Namespace) -> int:
    if is_unacceptable_annotator_identity(args.annotator):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
            message=(
                f"--annotator {args.annotator!r} is a forbidden placeholder "
                "or single-character stand-in; provide a real identity "
                "(two-letter initials accepted)"
            ),
            context={"annotator": args.annotator},
        )

    from ciliascope import provenance_version
    from ciliascope.batch.straight_through import refuse_a_folder_batch_predict_wrote
    from ciliascope.batch.model_pairing import cilium_runner_kwargs_for, resolve_model_pairing
    from ciliascope.cohort.folder_measurement import run_folders
    from ciliascope.io.workspace.ciliaml_workspace import (
        refuse_writing_into_ciliaml_measurement,
        refuse_writing_into_ciliaml_workspace,
    )

    workspace_root = _measurement_workspace_root()
    refuse_writing_into_ciliaml_workspace(workspace_root)
    # Both said before the models are looked for, in the order the run
    # itself says them. A folder CiliaML measured is named as that even when
    # its run record is a prediction pass; a folder that holds a prediction
    # pass is not this sub-verb's to run, whatever is installed.
    refuse_writing_into_ciliaml_measurement(args.output)
    refuse_a_folder_batch_predict_wrote(args.output)
    profile_path = _resolve_profile_path(args.profile)
    cilium_length_bounds = cilium_length_bounds_from_args(args)
    packed_channel_map = _resolve_packed_channel_map(args.packed_channel_map)
    stain_corrections = _stain_corrections(args)
    pairing = resolve_model_pairing(
        model_root=args.model_root,
        cilium_profile_id=args.cilium_profile_id,
        nucleus_profile_id=args.nucleus_profile_id,
    )
    try:
        measurement = run_folders(
            list(args.folders),
            workspace_root=workspace_root,
            output_dir=args.output,
            pairing=pairing,
            profile_path=profile_path,
            annotator=args.annotator,
            plugin_version=provenance_version,
            cohort_name=args.cohort_name,
            convention_name=args.convention,
            packed_channel_bindings=packed_channel_map[0],
            packed_cilium_model_channel=packed_channel_map[1],
            stain_corrections=stain_corrections,
            allow_multiple_cilia_per_nucleus=bool(args.multiple_cilia_per_nucleus),
            minimum_nucleus_diameter_um=args.minimum_nucleus_diameter_um,
            confluence_area=args.confluence_area,
            excluded_edges=(
                tuple(args.excluded_edges) if args.excluded_edges else None
            ),
            minimum_cilium_length_um=args.minimum_cilium_length_um,
            cilium_runner_kwargs=cilium_runner_kwargs_for(pairing.cilium_runner_id),
            pixel_size_decisions=_pixel_size_decisions(args.confirm_pixel_size),
            cilium_length_bounds=cilium_length_bounds,
        )
        summary, stopped = measurement.summary, None
        ledger = _ledger_document(measurement)
    except RunStopped as error:
        summary, stopped = error.summary, error
        ledger = dict(_STOPPED_RUN_NOT_REGISTERED)
    record = _settled_run_record(summary.output_dir, stopped)
    emit_success(
        {
            "output_dir": str(summary.output_dir),
            "measurement_run_ledger": ledger,
            "run_record": (
                None if record is None else str(summary.output_dir / RUN_RECORD_NAME)
            ),
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "measurement_profile": {
                "path": None if summary.profile_path is None else str(summary.profile_path),
                "fingerprint": summary.profile_fingerprint,
            },
            "field_counts": {
                "measured": len(summary.measured),
                "reused": len(summary.reused),
                "failed": len(summary.failed),
                "unreadable": len(summary.unreadable_fields),
                "uncalibrated": len(summary.uncalibrated_fields),
                "calibration_conflict": len(summary.calibration_conflict_fields),
            },
            "unreadable_fields": _recorded_unreadable_fields(record),
            "uncalibrated_fields": list(summary.uncalibrated_fields),
            "pixel_size_reports": _recorded_pixel_size_reports(record),
            "calibration_conflict_fields": list(summary.calibration_conflict_fields),
            "notices": _notice_documents(summary),
            "failed_fields": [
                {
                    "sample_id": outcome.sample_id,
                    "error_code": outcome.error_code,
                    "error_message": outcome.error_message,
                }
                for outcome in summary.failed
            ],
            "edited_fields": list(summary.edited_fields),
            "review_status": _recorded_review_status(record),
        }
    )
    _refuse_a_run_that_stopped_or_produced_nothing(summary, stopped, verb="run")
    return EXIT_SUCCESS


def _predict(args: argparse.Namespace) -> int:
    if is_unacceptable_annotator_identity(args.annotator):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
            message=(
                f"--annotator {args.annotator!r} is a forbidden placeholder "
                "or single-character stand-in; provide a real identity "
                "(two-letter initials accepted)"
            ),
            context={"annotator": args.annotator},
        )

    from ciliascope import provenance_version
    from ciliascope.batch.predict import predict_batch
    from ciliascope.batch.model_pairing import cilium_runner_kwargs_for, resolve_model_pairing

    cilium_length_bounds = cilium_length_bounds_from_args(args)
    packed_channel_map = _resolve_packed_channel_map(args.packed_channel_map)
    stain_corrections = _stain_corrections(args)
    pairing = resolve_model_pairing(
        model_root=args.model_root,
        cilium_profile_id=args.cilium_profile_id,
        nucleus_profile_id=args.nucleus_profile_id,
    )
    try:
        summary = predict_batch(
            list(args.folders),
            output_dir=args.output,
            pairing=pairing,
            annotator=args.annotator,
            plugin_version=provenance_version,
            cohort_name=args.cohort_name,
            convention_name=args.convention,
            packed_channel_bindings=packed_channel_map[0],
            packed_cilium_model_channel=packed_channel_map[1],
            stain_corrections=stain_corrections,
            allow_multiple_cilia_per_nucleus=bool(args.multiple_cilia_per_nucleus),
            cilium_runner_kwargs=cilium_runner_kwargs_for(pairing.cilium_runner_id),
            pixel_size_decisions=_pixel_size_decisions(args.confirm_pixel_size),
            cilium_length_bounds=cilium_length_bounds,
        )
        stopped = None
    except RunStopped as error:
        summary, stopped = error.summary, error
    record = _settled_run_record(summary.output_dir, stopped)
    emit_success(
        {
            "output_dir": str(summary.output_dir),
            "run_record": (
                None if record is None else str(summary.output_dir / RUN_RECORD_NAME)
            ),
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "field_counts": {
                "predicted": len(summary.predicted),
                "reused": len(summary.reused),
                "failed": len(summary.failed),
                "unreadable": len(summary.unreadable_fields),
                "uncalibrated": len(summary.uncalibrated_fields),
                "calibration_conflict": len(summary.calibration_conflict_fields),
            },
            "unreadable_fields": _recorded_unreadable_fields(record),
            "uncalibrated_fields": list(summary.uncalibrated_fields),
            "pixel_size_reports": _recorded_pixel_size_reports(record),
            "calibration_conflict_fields": list(summary.calibration_conflict_fields),
            "failed_fields": [
                {
                    "sample_id": outcome.sample_id,
                    "error_code": outcome.error_code,
                    "error_message": outcome.error_message,
                }
                for outcome in summary.failed
            ],
            "review_status": (
                "awaiting review: packages are open for editing before "
                "'batch measure' runs"
            ),
        }
    )
    _refuse_a_run_that_stopped_or_produced_nothing(summary, stopped, verb="predict")
    return EXIT_SUCCESS


def _measure(args: argparse.Namespace) -> int:
    from ciliascope.cohort.folder_measurement import measure_folder

    profile_path = _resolve_profile_path(args.profile)
    try:
        measurement = measure_folder(
            args.output,
            workspace_root=_measurement_workspace_root(),
            profile_path=profile_path,
            minimum_nucleus_diameter_um=args.minimum_nucleus_diameter_um,
            confluence_area=args.confluence_area,
            excluded_edges=tuple(args.excluded_edges) if args.excluded_edges else None,
            minimum_cilium_length_um=args.minimum_cilium_length_um,
        )
        summary, stopped = measurement.summary, None
        ledger = _ledger_document(measurement)
    except RunStopped as error:
        summary, stopped = error.summary, error
        ledger = dict(_STOPPED_RUN_NOT_REGISTERED)
    record = _settled_run_record(summary.output_dir, stopped)
    emit_success(
        {
            "output_dir": str(summary.output_dir),
            "measurement_run_ledger": ledger,
            "run_record": (
                None if record is None else str(summary.output_dir / RUN_RECORD_NAME)
            ),
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "measurement_profile": {
                "path": None if summary.profile_path is None else str(summary.profile_path),
                "fingerprint": summary.profile_fingerprint,
            },
            "field_counts": {
                "measured": len(summary.measured),
                "reused": len(summary.reused),
                "failed": len(summary.failed),
            },
            "failed_fields": [
                {
                    "sample_id": outcome.sample_id,
                    "error_code": outcome.error_code,
                    "error_message": outcome.error_message,
                }
                for outcome in summary.failed
            ],
            "notices": _notice_documents(summary),
            "edited_fields": list(summary.edited_fields),
            "review_status": _recorded_review_status(record),
        }
    )
    _refuse_a_run_that_stopped_or_produced_nothing(summary, stopped, verb="measure")
    return EXIT_SUCCESS


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "batch",
        argv,
        build_parser=_build_parser,
        handlers={"plan": _plan, "predict": _predict, "measure": _measure, "run": _run},
        message="ciliascope batch requires a sub-verb (plan, predict, measure, or run)",
    )


__all__ = ["run"]
