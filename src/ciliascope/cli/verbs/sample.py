"""``ciliascope sample``: build, import, and validate sample packages.

Four sub-verbs:

* ``scaffold``: build a canonical sample package from explicit
  image, mask, calibration, role, and provenance inputs. A script
  gathers the inputs and calls this verb rather than writing a
  package layout itself.
* ``import-annotations``: turn delivered annotation folders into
  finalized sample packages under a corpus root.
* ``validate``: re-load a package and report any violation of the
  package rules as structured YAML.
* ``intake-annotator-exports``: unpack returned annotator export
  archives into a training corpus folder.
"""

from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np
import tifffile
import yaml as _yaml

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.cli.verbs._guards import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
    run_sub_verb,
    sample_yaml_path,
)
from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.contracts.companion_roles import (
    list_companion_roles,
    validate_mask_role,
)
from ciliascope.contracts.mask_schemas import get_mask_schema
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    CURRENT_PACKAGE_SCHEMA_VERSION,
    BasalBodyAnnotation,
    ParentLink,
)
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    UnreadableImageFile,
    open_tiff_for_metadata,
    pixel_size_is_plausible,
    pixel_size_outside_accepted_range,
    recorded_pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.image_pixel_size import image_pixel_size
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    FolderPixelSize,
    PixelSizeStatementRefused,
    out_of_range_pixel_size_note,
    pixel_size_stated_by,
    resolve_file_pixel_size,
)
from ciliascope.io.calibration.pixel_size_resolution import (
    reconcile_supplied_pixel_size_with_image,
)
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_source_states
from ciliascope.errors import (
    EXIT_SUCCESS,
    CiliaScopeError,
    CiliaScopeErrorCode,
    InputRefusal,
    os_error_in_words,
)
from ciliascope.finalization.annotator_export_intake import (
    AnnotatorExportIntakeResult,
    intake_annotator_export_zips,
)
from ciliascope.io.package.finalization_records import FinalizedPackagePixelSizeOutOfRange
from ciliascope.io.package.reader import load_sample_payload
from ciliascope.io.package.writer import write_sample_package
from ciliascope.io.package.source_fingerprints import source_fingerprint_for_paths
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import resolve_marker_id
from ciliascope.io.yaml_files import read_yaml_document


def _cli_plugin_version() -> str | None:
    """Return the ciliascope build version stamped onto written packages.

    This verb, the batch verb, and the napari shell all stamp the
    installed ``ciliascope`` build version; the legacy-v2 importer takes the
    string from its caller and falls back to the same value. A
    package's plugin_version therefore identifies the build that
    wrote it, and is ``None`` when an unbuilt source checkout wrote it.
    """

    from ciliascope import provenance_version

    return provenance_version


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope sample",
        description="Build, import into, and validate sample packages.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    )

    scaffold = subparsers.add_parser(
        "scaffold",
        help="Build a canonical sample package from explicit inputs.",
    )
    scaffold.add_argument("--package-dir", required=True)
    scaffold.add_argument("--sample-id", required=True)
    scaffold.add_argument("--image", required=True, help="Input image TIFF.")
    scaffold.add_argument("--mask", required=True, help="Primary mask TIFF.")
    scaffold.add_argument(
        "--mask-schema",
        required=True,
        help="Registered mask schema id for the primary mask.",
    )
    scaffold.add_argument("--annotator", required=True)
    scaffold.add_argument(
        "--slide-id",
        default=None,
        help=(
            "Physical slide or well this image came from (e.g. A1). Optional; "
            "omit it when there is no slide and the package lands in a "
            "source-fingerprint bucket."
        ),
    )
    pixel_group = scaffold.add_mutually_exclusive_group(required=True)
    pixel_group.add_argument("--pixel-size-um", type=str)
    pixel_group.add_argument("--pixel-size-from-image", action="store_true")
    scaffold.add_argument(
        "--pixel-size-source",
        default=None,
        choices=(
            "tiff_metadata_ome",
            "tiff_metadata_ome_pitch_corrected",
            "tiff_metadata_baseline",
            "leica_xml",
            "keyence_xml",
            "imagej_metadata",
            "annotation_yaml",
            "sample_metadata_yaml",
            "user_supplied",
            "user_supplied_folder",
        ),
    )
    scaffold.add_argument(
        "--channels",
        nargs="+",
        required=True,
        help=(
            "Ordered list of marker library entries (marker_id or alias) "
            "naming the marker in each image channel, one per channel."
        ),
    )
    scaffold.add_argument(
        "--companion-mask",
        action="append",
        default=[],
        help=(
            "Repeatable. Format role:path:schema_id. Companion masks "
            "are validated against the registry before any I/O."
        ),
    )
    scaffold.add_argument(
        "--parent-links-yaml",
        default=None,
        help="Path to a YAML file holding a list of ParentLink dicts.",
    )
    scaffold.add_argument(
        "--basal-bodies-yaml",
        default=None,
        help=(
            "Path to a YAML file holding a list of BasalBodyAnnotation "
            "dicts."
        ),
    )

    import_annotations = subparsers.add_parser(
        "import-annotations",
        help=(
            "Import delivered annotation folders into finalized sample "
            "packages."
        ),
    )
    import_annotations.add_argument(
        "--corpus-root",
        required=True,
        help=(
            "Directory the imported packages are written under, nested as "
            "<corpus-root>/<slide_id>/<sample_id>/."
        ),
    )
    import_annotations.add_argument(
        "--sample-folder",
        action="append",
        required=True,
        dest="sample_folders",
        help=(
            "Repeatable. A delivered annotation sample folder holding the "
            "channel TIFFs and an annotations/ subdirectory."
        ),
    )

    validate = subparsers.add_parser(
        "validate",
        help="Re-load a sample package and report contract violations.",
    )
    validate.add_argument("--sample", required=True)

    intake = subparsers.add_parser(
        "intake-annotator-exports",
        help="Import annotator export ZIPs into a training corpus folder.",
    )
    intake.add_argument("--output-root", required=True)
    intake.add_argument(
        "--zip",
        action="append",
        default=[],
        help="Annotator export ZIP path. Repeat for multiple annotators.",
    )
    intake.add_argument(
        "--zip-dir",
        default=None,
        help="Folder containing annotator export ZIPs, discovered non-recursively.",
    )
    intake.add_argument("--created-by", default=None)
    intake.add_argument(
        "--source-lab",
        default=None,
        help=(
            "The lab that sent the ZIPs, recorded in each received package that does "
            "not name its lab. Required when any package names none."
        ),
    )

    return parser


def _parse_companion_mask_arg(value: str) -> tuple[str, Path, str]:
    try:
        role, rest = value.split(":", 1)
        path, schema_id = rest.rsplit(":", 1)
    except ValueError:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_COMPANION_MASK_SPEC,
            message=(
                f"--companion-mask takes role:path:schema_id, and {value} is not in "
                "that form."
            ),
            context={"raw": value},
        ) from None
    return role, Path(path), schema_id


def _reject_unwritable_image_shape(
    image: np.ndarray,
    *,
    image_path: str,
    channel_marker_ids: tuple[str, ...],
) -> None:
    """Refuse an image the package writer cannot accept, as an argv error.

    The writer requires a ``(C, Y, X)`` array whose channel count equals
    the number of markers named by ``--channels``. Both mismatches come
    from what the user pointed the verb at, so they are reported as
    ``invalid_cli_argument`` naming the shape read and the count
    expected. Letting them reach the writer's ``ValueError`` would
    surface an ordinary single-plane TIFF as ``internal_error``, which
    tells the user to report an engine bug for their own input.
    """

    if image.ndim != 3:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--image {image_path} holds a {image.ndim}-dimensional "
                f"array of shape {tuple(image.shape)}, but a sample package "
                "image is (channel, y, x), one field at one time point; "
                "stack the channel planes of one field into one TIFF with "
                "the channel axis kept (an OME-TIFF with axes CYX, where a "
                "single channel is a one-plane stack), and split any time or "
                "z axis into one file per field."
            ),
            context={
                "image": str(image_path),
                "shape": [int(size) for size in image.shape],
            },
        )
    channel_count = int(image.shape[0])
    if len(channel_marker_ids) != channel_count:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--channels names {len(channel_marker_ids)} marker(s) but "
                f"--image {image_path} has {channel_count} channel(s); name "
                "one marker per channel, in channel order."
            ),
            context={
                "image": str(image_path),
                "image_channel_count": channel_count,
                "channels_named": list(channel_marker_ids),
            },
        )


def _read_tiff_argument(flag: str, path: str) -> np.ndarray:
    """Read the TIFF a flag points at, refusing an unreadable one as argv.

    A path that does not exist, cannot be opened, or is not a TIFF is
    the user's input, not an engine fault, so it is reported as
    ``invalid_cli_argument`` naming the flag and the path once, with the
    reason in plain words (``--image <path> is not a TIFF file``), instead
    of reaching the dispatcher as an uncaught reader exception or quoting
    the reader's own account of the file's bytes.
    """

    try:
        with open_tiff_for_metadata(path) as tif:
            return np.asarray(tif.asarray())
    except UnreadableImageFile as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{flag} {err}.",
            context={"flag": flag, "path": str(path)},
        ) from err
    except (OSError, ValueError, tifffile.TiffFileError) as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{flag} {path} cannot be read as an image.",
            context={"flag": flag, "path": str(path), "detail": str(err)},
        ) from err


def _reject_unusable_mask(
    mask: np.ndarray,
    *,
    flag: str,
    mask_path: str,
    image_path: str,
    image_frame: tuple[int, int],
) -> None:
    """Refuse a mask that is not an integer plane over the image's (y, x) frame.

    Every mask in a package, the primary one and each companion, is a
    2-D integer label plane the same height and width as the image,
    zero for background and one integer per object. A mask from
    another field, a stack where a plane was expected, or the float
    image many segmentation tools write by default, is the user's file
    choice, so it is reported as ``invalid_cli_argument`` naming what
    was read rather than as the writer's bare ``ValueError``.
    """

    if mask.ndim != 2 or tuple(int(size) for size in mask.shape) != image_frame:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"{flag} {mask_path} has shape {tuple(mask.shape)} but "
                f"--image {image_path} is {image_frame[0]} by "
                f"{image_frame[1]} pixels; a mask is one (y, x) plane "
                "over the same frame as its image."
            ),
            context={
                "flag": flag,
                "mask": str(mask_path),
                "mask_shape": [int(size) for size in mask.shape],
                "image": str(image_path),
                "image_frame": list(image_frame),
            },
        )
    if not np.issubdtype(mask.dtype, np.integer):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"{flag} {mask_path} has dtype {mask.dtype}, but a mask is an "
                "integer label image, zero for background and one integer "
                "per object; save the labels as an integer TIFF."
            ),
            context={
                "flag": flag,
                "mask": str(mask_path),
                "mask_dtype": str(mask.dtype),
            },
        )
    lowest_label = int(mask.min()) if mask.size else 0
    if lowest_label < 0:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"{flag} {mask_path} holds the label {lowest_label}; object "
                "labels are positive integers with zero for background."
            ),
            context={
                "flag": flag,
                "mask": str(mask_path),
                "lowest_label": lowest_label,
            },
        )


def _read_yaml_list_argument(flag: str, path: str, factory, *, noun: str) -> tuple:
    """Read a YAML list of mappings a flag points at, refusing bad input as argv.

    A path that cannot be read, a document that is not YAML, a document
    that is not a list of mappings, or an entry the contract refuses are
    all the user's file, so each is reported as ``invalid_cli_argument``
    naming the flag and the path rather than reaching the dispatcher as
    an uncaught exception.
    """

    def refuse(reason: str, err: BaseException | None = None) -> CiliaScopeError:
        context: dict[str, object] = {"flag": flag, "path": str(path)}
        if err is not None:
            context["detail"] = str(err)
        return CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{flag} {path} {reason}.",
            context=context,
        )

    try:
        raw = read_yaml_document(path)
    except OSError as err:
        raise refuse("could not be read", err) from err
    except _yaml.YAMLError as err:
        mark = getattr(err, "problem_mark", None)
        where = "" if mark is None else f" (see line {mark.line + 1})"
        raise refuse(f"is not valid YAML{where}", err) from err
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(entry, dict) for entry in raw):
        raise refuse(f"does not hold a YAML list of {noun} entries")
    try:
        return tuple(factory(entry) for entry in raw)
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        raise refuse(
            f"holds a {noun} entry this version of CiliaSCOPE does not accept", err
        ) from err


def _resolve_channel_markers(channels: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve each --channels entry to a marker library marker_id.

    The argv accepts either a canonical marker_id or any alias the
    marker library knows about; both shapes resolve to the same
    canonical marker_id. The library is this machine's: the built-in
    markers and those declared in the user marker library. An entry
    that does not resolve is bounced with the registered-entry error
    code so the caller can correct the input before any I/O happens.
    """

    declared = local_declared_markers()
    library = declared.library
    resolved: list[str] = []
    for name in channels:
        marker_id = resolve_marker_id(name, library)
        if marker_id is None:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
                message=(
                    f"--channels entry {name} is not a marker CiliaSCOPE knows, by "
                    "its id or by an alias. Declare a marker of your own in the user "
                    f"marker library {declared.user_path}."
                ),
                context={"kind": "marker_id", "value": name},
            )
        resolved.append(marker_id)
    return tuple(resolved)


def _validate_role_registry(
    *,
    companion_mask_specs: list[tuple[str, Path, str]],
    mask_schema: str,
) -> None:
    """Validate the mask schemas and companion-mask roles before I/O.

    The registries are the engine's source of truth for what counts
    as a valid role or schema; bouncing the request before reading
    pixel data avoids partial side effects on disk.
    """
    try:
        get_mask_schema(mask_schema)
    except KeyError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
            message=f"--mask-schema {mask_schema} is not a kind of mask CiliaSCOPE knows.",
            context={"kind": "mask_schema", "value": mask_schema, "detail": str(err)},
        ) from err

    registered_companion_ids = {
        role.role_id for role in list_companion_roles()
    }
    for role, _path, schema_id in companion_mask_specs:
        try:
            validate_mask_role(role)
        except (KeyError, ValueError) as err:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
                message=(
                    f"--companion-mask role {role} is not a companion mask role "
                    "CiliaSCOPE knows."
                ),
                context={
                    "kind": "companion_role",
                    "value": role,
                    "registered_companion_roles": sorted(
                        registered_companion_ids
                    ),
                },
            ) from err
        try:
            get_mask_schema(schema_id)
        except KeyError as err:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
                message=(
                    f"--companion-mask {role} names the kind of mask {schema_id}, "
                    "which CiliaSCOPE does not know."
                ),
                context={
                    "kind": "mask_schema",
                    "value": schema_id,
                    "companion_role": role,
                    "detail": str(err),
                },
            ) from err


def _resolve_pixel_size(
    args: argparse.Namespace,
) -> tuple[float, str, tuple[str, ...], float | None, dict[str, float], tuple[str, ...]]:
    """The pixel size to record, its source, and what it was compared with.

    Returns the value, its source, the other sources that state a pixel
    size for the image (an agreeing ``sample_metadata.yaml`` beside an
    image whose own metadata prevails, or its ImageJ metadata), how far
    they lie from the value when that exceeds their rounding, the value
    each of those sources states, keyed by source, and what the image's
    files said beyond the value, one sentence each, as a folder run
    reports them for each field. The package records the third to fifth
    as a package saved from the plugin does. A value stated on the command
    line is compared with nothing, so it has none of them; with a file
    source it is checked against that source first.
    """

    if args.pixel_size_from_image:
        if args.pixel_size_source is not None:
            # The source is what the image's own metadata says it is;
            # a declared one would be dropped silently otherwise.
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=(
                    "--pixel-size-source cannot be combined with "
                    "--pixel-size-from-image, because the source is recorded from "
                    "the image metadata that supplied the value."
                ),
                context={
                    "flag": "--pixel-size-source",
                    "value": str(args.pixel_size_source),
                },
            )
        # The order of decisions every entry point shares, here with none
        # made: the image's own metadata, then an acquisition sidecar or
        # sample_metadata.yaml beside it. A conflict between them propagates
        # under its own code.
        try:
            settled = image_pixel_size((Path(args.image),))
            if settled.channels_disagreement is not None:
                raise settled.channels_disagreement
        except UnreadableImageFile as err:
            # Not a TIFF, or not there: the user's file choice, refused as
            # an unreadable --image is everywhere else in this verb.
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--image {err}.",
                context={"flag": "--image", "path": str(args.image)},
            ) from err
        except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
            # The image carries a resolution tag the reader cannot turn
            # into micrometres, such as a ResolutionUnit of 1 (no absolute
            # unit) with no length named in an ImageJ block, or a unit it
            # does not convert. That is the file's
            # calibration, not an engine fault: refuse it under the
            # pixel-size code and tell the user to supply the value.
            # A damaged vendor record is named in its reader's words. Any
            # other reader error is not quoted: its text is a parser's, and
            # the refusal keeps the shape it has for an image with no
            # calibration at all.
            why = (
                f" ({str(err).strip().rstrip('.')})"
                if isinstance(err, (LeicaSidecarMalformed, KeyenceSidecarMalformed))
                else ""
            )
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                message=(
                    f"Image {args.image} carries pixel-size metadata that cannot be "
                    f"read as micrometres{why}; pass --pixel-size-um with the "
                    "calibration instead."
                ),
                context={"image": str(args.image)},
            ) from err
        if settled.conflict is not None:
            raise settled.conflict
        resolution = settled.result
        calibration = None if settled.settled_by is None else resolution.resolved
        if (
            calibration is None
            and resolution is not None
            and resolution.out_of_range is not None
        ):
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                message=(
                    f"Image {args.image} carries no usable pixel size, because "
                    f"{out_of_range_pixel_size_note(resolution)}; state the "
                    "pixel size with --pixel-size-um in place of "
                    "--pixel-size-from-image."
                ),
                context={
                    "image": str(args.image),
                    "out_of_range_pixel_size_um": float(
                        resolution.out_of_range.pixel_size_um
                    ),
                    "out_of_range_pixel_size_source": resolution.out_of_range.source,
                },
            )
        if calibration is None:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                message=(
                    f"Image {args.image} carries no recognizable "
                    "pixel-size metadata, and no value is assumed for it; "
                    "state the pixel size with --pixel-size-um in place of "
                    "--pixel-size-from-image."
                ),
                context={"image": str(args.image)},
            )
        return (
            float(calibration.pixel_size_um),
            calibration.source,
            settled.cross_checked_sources,
            settled.drift_um_per_px,
            settled.cross_checked_stated_um_per_px,
            settled.reports,
        )
    raw_pixel_size_text = str(args.pixel_size_um)
    try:
        pixel_size_um = float(raw_pixel_size_text)
    except ValueError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--pixel-size-um {raw_pixel_size_text} is not a pixel size; give a "
                "positive number of µm/px."
            ),
            context={"flag": "--pixel-size-um", "value": raw_pixel_size_text},
        ) from err
    if not math.isfinite(pixel_size_um) or pixel_size_um <= 0.0:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--pixel-size-um {pixel_size_um} is not a pixel size; give a "
                "positive number of µm/px."
            ),
            context={"flag": "--pixel-size-um", "value": pixel_size_um},
        )
    if not pixel_size_is_plausible(pixel_size_um):
        # One rule for a pixel size stated on the command line, whichever
        # verb takes it and whatever source it is declared to have.
        low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                "--pixel-size-um is not used because "
                f"{pixel_size_outside_accepted_range(pixel_size_um)}; give the "
                "image's pixel size in micrometres per pixel."
            ),
            context={
                "flag": "--pixel-size-um",
                "value": pixel_size_um,
                "accepted_range_um_per_px": [low, high],
            },
        )
    source = str(args.pixel_size_source or "user_supplied")
    if source == "user_supplied":
        try:
            reconciled = reconcile_supplied_pixel_size_with_image(
                image_path=Path(args.image),
                supplied_value=pixel_size_um,
                supplied_text=raw_pixel_size_text,
                explicit_source=args.pixel_size_source,
                resolve_file=resolve_file_pixel_size,
                use_image_hint="or pass --pixel-size-from-image to use the image's pixel size",
            )
        except UnreadableImageFile as err:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--image {err}.",
                context={"flag": "--image", "path": str(args.image)},
            ) from err
        return (
            reconciled.value,
            str(reconciled.source),
            reconciled.cross_checked_sources,
            (
                reconciled.drift_absolute_um_per_px
                if reconciled.cross_checked_sources
                and reconciled.drift_absolute_um_per_px > 0.0
                else None
            ),
            dict(reconciled.cross_checked_stated_um_per_px),
            (),
        )
    if source == FOLDER_PIXEL_SIZE_SOURCE:
        return _pixel_size_under_the_folders(
            Path(args.image), FolderPixelSize(pixel_size_um, text=raw_pixel_size_text)
        )
    return (
        _pixel_size_the_file_states(Path(args.image), pixel_size_um, source),
        source,
        (),
        None,
        {},
        (),
    )


def _pixel_size_under_the_folders(
    image: Path, folder: FolderPixelSize
) -> tuple[float, str, tuple[str, ...], float | None, dict[str, float], tuple[str, ...]]:
    """The pixel size an image is recorded at when ``folder`` was entered for its folder.

    ``--pixel-size-source user_supplied_folder`` records that the number was
    entered once for every image of the image's folder. The image takes it as a folder run and the plugin give
    it to an image of that folder
    (:func:`ciliascope.io.calibration.image_pixel_size.image_pixel_size`):
    over what its files state, which is recorded beside it, unless the
    files state a value that agrees with it within the files' rounding and
    a ten-thousandth either side of the folder's, in which case the image is recorded at its files' value and
    source. Files whose pixel-size metadata cannot be read are refused, as
    the folder run leaves such an image out.

    Returns the value, its source, the sources it was compared with, the
    largest gap to them, what each of them states, and what the files said
    beyond the value, one sentence each, as the folder run reports them.
    """

    try:
        settled = image_pixel_size((image,), folder_pixel_size=folder)
    except UnreadableImageFile as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"--image {err}.",
            context={"flag": "--image", "path": str(image)},
        ) from err
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed, CiliaScopeError) as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--pixel-size-source {FOLDER_PIXEL_SIZE_SOURCE} records a value entered "
                "for every image of a folder, and the image carries pixel-size "
                "metadata of its own that cannot be read; to record the number as "
                "your own for this image, pass --pixel-size-um without "
                "--pixel-size-source."
            ),
            context={
                "flag": "--pixel-size-source",
                "image": str(image),
                "value": float(folder.pixel_size_um),
                "pixel_size_um_source": FOLDER_PIXEL_SIZE_SOURCE,
            },
        ) from err
    # The folder's value, or the files' own where they state one that
    # agrees with it.
    assert settled.pixel_size_um is not None and settled.source is not None
    return (
        float(settled.pixel_size_um),
        settled.source,
        settled.cross_checked_sources,
        settled.drift_um_per_px,
        settled.cross_checked_stated_um_per_px,
        settled.reports,
    )


def _pixel_size_the_file_states(image: Path, stated_um: float, source: str) -> float:
    """The value ``source`` states for the image, checked against the stated number.

    ``--pixel-size-source`` with a file source says the image's metadata or
    a record beside it states the number. That is checked by reading it
    (:func:`ciliascope.io.calibration.pixel_size_probes.pixel_size_stated_by`):
    the source must state a pixel size for the image, equal to the stated
    number to the six significant digits in which a value is shown. The
    value recorded is the one read from the source, so a
    package made here carries the same number as one made in the plugin.
    Anything else is refused, because the package would claim the source
    said something it did not.
    """

    try:
        return pixel_size_stated_by((image,), stated_um, source)
    except PixelSizeStatementRefused as err:
        if err.unreadable is not None:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--image {err.unreadable}.",
                context={"flag": "--image", "path": str(image)},
            ) from err
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--pixel-size-source {source} records that "
                f"{pixel_size_source_states(source)} the pixel size, "
                f"and {str(err).strip().rstrip('.')}; to record the number as your "
                "own, pass --pixel-size-um without --pixel-size-source."
            ),
            context={
                "flag": "--pixel-size-source",
                "image": str(image),
                "value": stated_um,
                "pixel_size_um_source": source,
            },
        ) from err


def _scaffold(args: argparse.Namespace) -> int:
    if is_unacceptable_annotator_identity(args.annotator):
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
            message=(
                f"--annotator {args.annotator} looks like a placeholder or a "
                "single-character stand-in; give the annotator's real name "
                "(two-letter initials are accepted)."
            ),
            context={"annotator": args.annotator},
        )
        emit_error(err)
        return err.exit_code

    channel_marker_ids = _resolve_channel_markers(tuple(args.channels))
    companion_specs = [
        _parse_companion_mask_arg(spec) for spec in args.companion_mask
    ]
    _validate_role_registry(
        companion_mask_specs=companion_specs,
        mask_schema=args.mask_schema,
    )

    (
        pixel_size_um,
        pixel_size_source,
        pixel_size_cross_checked_sources,
        pixel_size_cross_check_drift_um,
        pixel_size_cross_checked_stated_um_per_px,
        pixel_size_reports,
    ) = _resolve_pixel_size(args)

    parent_links: tuple[ParentLink, ...] = ()
    if args.parent_links_yaml is not None:
        parent_links = _read_yaml_list_argument(
            "--parent-links-yaml",
            args.parent_links_yaml,
            ParentLink.from_dict,
            noun="parent link",
        )
    basal_bodies: tuple[BasalBodyAnnotation, ...] = ()
    if args.basal_bodies_yaml is not None:
        basal_bodies = _read_yaml_list_argument(
            "--basal-bodies-yaml",
            args.basal_bodies_yaml,
            BasalBodyAnnotation.from_dict,
            noun="basal body",
        )

    image = _read_tiff_argument("--image", args.image)
    _reject_unwritable_image_shape(
        image, image_path=args.image, channel_marker_ids=channel_marker_ids
    )
    image_frame = (int(image.shape[1]), int(image.shape[2]))
    mask = _read_tiff_argument("--mask", args.mask)
    _reject_unusable_mask(
        mask,
        flag="--mask",
        mask_path=args.mask,
        image_path=args.image,
        image_frame=image_frame,
    )
    companion_masks: dict[str, tuple[np.ndarray, str]] = {}
    for role, path, schema_id in companion_specs:
        companion = _read_tiff_argument("--companion-mask", str(path))
        _reject_unusable_mask(
            companion,
            flag="--companion-mask",
            mask_path=str(path),
            image_path=args.image,
            image_frame=image_frame,
        )
        companion_masks[role] = (companion, schema_id)

    fingerprint_paths: dict[str, Path] = {
        "image": Path(args.image),
        "mask": Path(args.mask),
    }
    for role, path, _schema_id in companion_specs:
        fingerprint_paths[f"companion_{role}"] = Path(path)
    source_fingerprint = source_fingerprint_for_paths(
        fingerprint_paths,
        fov_identity=args.sample_id,
    )

    # Treat an omitted, empty, or whitespace-only slide as absent so a
    # blank --slide-id reads as "no slide" rather than crashing on the
    # contract's half-filled-record guard.
    slide_id = args.slide_id.strip() if args.slide_id is not None else None
    slide_id = slide_id or None
    slide_id_source = "user_supplied" if slide_id is not None else None

    try:
        package = write_sample_package(
            package_dir=args.package_dir,
            sample_id=args.sample_id,
            image=np.asarray(image),
            mask=np.asarray(mask),
            pixel_size_um=pixel_size_um,
            pixel_size_um_source=pixel_size_source,
            pixel_size_um_cross_checked_sources=pixel_size_cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                pixel_size_cross_check_drift_um
            ),
            pixel_size_um_cross_checked_stated_um_per_px=(
                pixel_size_cross_checked_stated_um_per_px
            ),
            annotator=args.annotator,
            slide_id=slide_id,
            sample_id_source="user_supplied",
            annotator_source="user_supplied",
            slide_id_source=slide_id_source,
            metadata_slots={
                "sample_id": MetadataSlot(args.sample_id, "user_supplied"),
                "pixel_size_um": MetadataSlot(pixel_size_um, pixel_size_source),
                "annotator": MetadataSlot(args.annotator, "user_supplied"),
                "slide_id": MetadataSlot(slide_id, slide_id_source),
            },
            source_fingerprint=source_fingerprint,
            plugin_version=_cli_plugin_version(),
            mask_schema=args.mask_schema,
            companion_masks=companion_masks or None,
            parent_links=parent_links,
            basal_body_annotations=basal_bodies,
            channels=SampleChannels(
                assignments=tuple(
                    ChannelAssignment(
                        index=i,
                        marker_id=marker_id,
                        marker_id_source="user_confirmed",
                        display_name=marker_id.upper(),
                    )
                    for i, marker_id in enumerate(channel_marker_ids)
                )
            ),
        )
    except (FileExistsError, NotADirectoryError) as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                f"--package-dir {args.package_dir} cannot be written because "
                f"{_in_the_way(err)}; give a new or empty folder."
            ),
            context={
                "flag": "--package-dir",
                "package_dir": str(args.package_dir),
                "detail": str(err),
            },
        ) from err
    emit_success(
        {
            "sample_id": package.sample_id,
            "package_dir": str(package.root_dir),
            "manifest_path": str(package.root_dir / "sample.yaml"),
            "package_schema_version": CURRENT_PACKAGE_SCHEMA_VERSION,
            "image_sha256": package.image_sha256,
            "mask_sha256": package.mask_sha256,
            "payload_fingerprint": package.payload_fingerprint,
            "pixel_size_reports": list(pixel_size_reports),
        }
    )
    return EXIT_SUCCESS


def _authored_cause(error: BaseException) -> BaseException | None:
    """The first refusal written for the person in ``error``'s chain of causes, if any.

    An unreadable channel file is said in plain words by its reader; a
    step that wraps it keeps it as the cause.
    """

    seen: set[int] = set()
    link: BaseException | None = error
    while link is not None and id(link) not in seen:
        if isinstance(link, (InputRefusal, UnreadableImageFile)):
            return link
        seen.add(id(link))
        link = link.__cause__ or link.__context__
    return None


def _not_imported_because(sample_folder: Path, refusal: str) -> str:
    """That ``sample_folder`` was not imported, then the importer's own refusal.

    The importer's refusal is a sentence (or more) of its own, so it follows
    as written, with a capital and a closing stop, rather than being folded
    into a clause.
    """

    text = refusal.strip()
    text = text[:1].upper() + text[1:]
    if not text.endswith((".", "?", "!")):
        text = f"{text}."
    return f"Folder {sample_folder} was not imported. {text}"


def _in_the_way(err: OSError) -> str:
    """What stood in the way of writing a new package folder, in plain words."""

    if isinstance(err, NotADirectoryError):
        return "a file stands where the folder or one above it would go"
    return "a folder or file of that name is already there and is not empty"


def _import_refused(
    code: CiliaScopeErrorCode,
    sentence: str,
    context: dict[str, object],
    *,
    imported: list[dict[str, object]],
    corpus_root: Path,
    whole: bool = False,
) -> int:
    """Emit the refusal of one annotation folder, saying what was imported before it.

    ``sentence`` is the refusal without its full stop, or with ``whole`` a
    refusal another step wrote, as it stands. Folders named before the
    refused one were imported and stay imported, so a person who runs the
    command again for the rest is told how many: in the same sentence, or
    in a sentence of its own after a whole refusal.
    """

    count = len(imported)
    folders = f"{count} folder{'s' if count != 1 else ''}"
    were = "were" if count != 1 else "was"
    if whole:
        text = sentence.strip()
        message = text if text.endswith((".", "?", "!")) else f"{text}."
        if imported:
            message = (
                f"{message} The {folders} named before it {were} imported into "
                f"{corpus_root}."
            )
    else:
        message = (
            f"{sentence}; the {folders} named before it {were} imported into {corpus_root}."
            if imported
            else f"{sentence}."
        )
    err = CiliaScopeError(
        code=code,
        message=message,
        context={**context, "imported": list(imported)},
    )
    emit_error(err)
    return err.exit_code


def _validate(args: argparse.Namespace) -> int:
    sample_yaml = sample_yaml_path(args.sample)
    if sample_yaml is None or not sample_yaml.is_file():
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND,
            message=(
                f"--sample {args.sample} is not a sample package folder or its "
                "sample.yaml; give the folder that holds sample.yaml."
                if sample_yaml is None
                else f"No sample.yaml was found at {sample_yaml}; give a sample package "
                "folder that holds one."
            ),
            context={"sample": str(args.sample)},
        )
        emit_error(err)
        return err.exit_code
    try:
        payload = load_sample_payload(sample_yaml)
    except (*SAMPLE_PACKAGE_LOAD_ERRORS, _yaml.YAMLError) as exc:
        err = sample_package_error(exc, context={"sample": str(args.sample)})
        emit_error(err)
        return err.exit_code
    package = payload.package
    out_of_range = recorded_pixel_size_outside_accepted_range(
        package.pixel_size_um, package.pixel_size_um_source
    )
    if out_of_range is not None:
        # The package reads and its digests match, and nothing can be
        # measured from it: every length would be this pixel size times a
        # pixel count.
        low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
            message=(
                f"Sample {package.sample_id} is not valid: {out_of_range}; open the "
                "image in the plugin, state its pixel size in Load images and save it."
            ),
            context={
                "sample": str(sample_yaml),
                "kind": "pixel_size_outside_accepted_range",
                "pixel_size_um": float(package.pixel_size_um),
                "pixel_size_um_source": str(package.pixel_size_um_source),
                "accepted_range_um_per_px": [low, high],
            },
        )
        emit_error(err)
        return err.exit_code
    emit_success(
        {
            "sample_id": package.sample_id,
            "package_schema_version": package.package_schema_version,
            "image_sha256": package.image_sha256,
            "mask_sha256": package.mask_sha256,
            "payload_fingerprint": package.payload_fingerprint,
            "valid": True,
        }
    )
    return EXIT_SUCCESS


def _import_annotations(args: argparse.Namespace) -> int:
    from ciliascope.finalization import import_annotation_sample
    from ciliascope.io.formats.annotation_import.slide_id import derive_slide_id
    from ciliascope.io.formats.annotation_yaml import (
        AnnotationYamlMalformed,
        read_annotation_manifest,
    )
    from ciliascope.io.package.naming import safe_sample_dir_name

    corpus_root = Path(args.corpus_root)
    imported: list[dict[str, object]] = []
    for raw_folder in args.sample_folders:
        sample_folder = Path(raw_folder)
        if not sample_folder.is_dir():
            return _import_refused(
                CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND,
                f"The annotation folder {sample_folder} does not exist",
                {"sample_folder": str(sample_folder)},
                imported=imported,
                corpus_root=corpus_root,
            )
        try:
            manifest = read_annotation_manifest(sample_folder)
        except (AnnotationYamlMalformed, _yaml.YAMLError, OSError) as exc:
            return _import_refused(
                CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
                f"{sample_folder} was not imported because its annotation.yaml could "
                "not be read as an annotation record",
                {"sample_folder": str(sample_folder), "detail": str(exc)},
                imported=imported,
                corpus_root=corpus_root,
            )
        if manifest is None:
            return _import_refused(
                CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND,
                f"{sample_folder} was not imported because it holds no annotation.yaml",
                {"sample_folder": str(sample_folder)},
                imported=imported,
                corpus_root=corpus_root,
            )
        slide_id = derive_slide_id(sample_folder.name)
        package_dir = (
            corpus_root
            / safe_sample_dir_name(slide_id)
            / safe_sample_dir_name(manifest.sample_id)
        )
        context = {
            "flag": "--sample-folder",
            "sample_folder": str(sample_folder),
            "package_dir": str(package_dir),
        }
        if (package_dir / "sample.yaml").exists():
            # The sample is already in the corpus. An import writes a new
            # package and never writes into one that is there, so the
            # package that is there stays exactly as it is.
            return _import_refused(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"{sample_folder} was not imported because a package for sample "
                f"{manifest.sample_id} is already at {package_dir}, which was left as "
                "it is; import into another --corpus-root, or move that package out of "
                "the way first",
                context,
                imported=imported,
                corpus_root=corpus_root,
            )
        try:
            result = import_annotation_sample(
                sample_folder,
                package_dir=package_dir,
                plugin_version=_cli_plugin_version(),
            )
        except (FileExistsError, NotADirectoryError) as exc:
            return _import_refused(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"{sample_folder} was not imported because its package folder "
                f"{package_dir} cannot be written, as {_in_the_way(exc)}",
                {**context, "detail": str(exc)},
                imported=imported,
                corpus_root=corpus_root,
            )
        except CiliaScopeError as exc:
            # A refusal the importer words itself (a pixel-size conflict,
            # say) keeps its own code and sentence.
            return _import_refused(
                exc.code,
                _not_imported_because(sample_folder, exc.message),
                {**context, **exc.context},
                imported=imported,
                corpus_root=corpus_root,
                whole=True,
            )
        except (ValueError, TypeError) as exc:
            authored = _authored_cause(exc)
            if authored is not None:
                return _import_refused(
                    CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
                    _not_imported_because(sample_folder, str(authored)),
                    {**context, "detail": str(exc)},
                    imported=imported,
                    corpus_root=corpus_root,
                    whole=True,
                )
            return _import_refused(
                CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
                f"{sample_folder} was not imported because its annotations could not be "
                "made into a sample package",
                {**context, "detail": str(exc)},
                imported=imported,
                corpus_root=corpus_root,
            )
        imported.append(
            {
                "sample_id": result.package.sample_id,
                "slide_id": result.slide_id,
                "package_dir": str(result.package.root_dir),
                "payload_fingerprint": result.package.payload_fingerprint,
            }
        )

    emit_success(
        {
            "imported_count": len(imported),
            "corpus_root": str(corpus_root),
            "slide_ids": sorted({str(entry["slide_id"]) for entry in imported}),
            "imported": imported,
        }
    )
    return EXIT_SUCCESS


def _intake_annotator_exports(args: argparse.Namespace) -> int:
    zip_paths = [Path(path) for path in args.zip]
    if args.zip_dir is not None:
        zip_dir = Path(args.zip_dir)
        if not zip_dir.exists():
            err = CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"The annotator ZIP folder {zip_dir} does not exist.",
                context={"zip_dir": str(zip_dir)},
            )
            emit_error(err)
            return err.exit_code
        if not zip_dir.is_dir():
            err = CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"--zip-dir {zip_dir} is a file, not a folder of annotator ZIPs.",
                context={"zip_dir": str(zip_dir)},
            )
            emit_error(err)
            return err.exit_code
        discovered = sorted(zip_dir.glob("*.zip"))
        if not discovered and not zip_paths:
            err = CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=f"The annotator ZIP folder {zip_dir} holds no ZIP files.",
                context={"zip_dir": str(zip_dir)},
            )
            emit_error(err)
            return err.exit_code
        zip_paths.extend(discovered)
    try:
        result = intake_annotator_export_zips(
            zip_paths=tuple(zip_paths),
            output_root=Path(args.output_root),
            created_by=args.created_by,
            source_lab=args.source_lab,
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        if isinstance(exc, InputRefusal):
            text = str(exc).strip()
            message = text if text.endswith(".") else f"{text}."
        elif isinstance(exc, zipfile.BadZipFile):
            message = "One of the annotator ZIPs is not a ZIP file CiliaSCOPE can open."
        elif isinstance(exc, OSError):
            name = Path(exc.filename).name if exc.filename else "a file"
            message = (
                f"Nothing was imported because {name} could not be read or written "
                f"({os_error_in_words(exc)})."
            )
        else:
            message = "Nothing was imported because an annotator ZIP could not be read."
        err = CiliaScopeError(
            # A package whose recorded pixel size is outside the accepted
            # range is refused with the code every other verb gives it.
            code=(
                CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE
                if isinstance(exc.__cause__, FinalizedPackagePixelSizeOutOfRange)
                else CiliaScopeErrorCode.INVALID_CLI_ARGUMENT
            ),
            message=message,
            context={
                "zips": [str(path) for path in zip_paths],
                "output_root": str(args.output_root),
                "detail": str(exc),
            },
        )
        emit_error(err)
        return err.exit_code
    emit_success(_intake_result_payload(result))
    return EXIT_SUCCESS


def _intake_result_payload(
    result: AnnotatorExportIntakeResult,
) -> dict[str, object]:
    return {
        "package_count": result.package_count,
        "annotated_data_root": str(result.annotated_data_root),
        "dataset_manifest_path": str(result.dataset_manifest_path),
        "readiness_report_path": str(result.readiness_report_path),
        "source_archives": [
            {
                "path": str(source.path),
                "sha256": source.sha256,
                "package_count": source.package_count,
            }
            for source in result.source_archives
        ],
        "received_archives": [str(source.path) for source in result.received_archives],
    }


def run(argv: list[str]) -> int:
    # Listed in the parser's declaration order, which the refusal menu echoes.
    handlers = {
        "scaffold": _scaffold,
        "import-annotations": _import_annotations,
        "validate": _validate,
        "intake-annotator-exports": _intake_annotator_exports,
    }
    try:
        return run_sub_verb(
            "sample",
            argv,
            build_parser=_build_parser,
            handlers=handlers,
            message=(
                "ciliascope sample requires a sub-verb (scaffold, import-annotations, "
                "validate or intake-annotator-exports)"
            ),
        )
    except CiliaScopeError as err:
        emit_error(err)
        return err.exit_code


__all__ = ["run"]
