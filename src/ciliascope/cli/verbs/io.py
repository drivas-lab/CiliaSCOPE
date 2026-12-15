"""``ciliascope io probe``: report what a loader sees at a path.

A script that inspects a folder defers to this verb rather than
sniffing files itself. The verb walks the loader registry, finds a
loader that recognizes the path set, and emits the loader's
``metadata()`` output as YAML, without reading any pixel data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.cli.verbs._guards import run_sub_verb
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    UnreadableImageFile,
    open_tiff_for_metadata,
)
from ciliascope.io.calibration.pixel_size_probes import (
    pixel_size_stated_by_channel,
    resolve_file_pixel_size,
)
from ciliascope.io.source.loaders import PackedChannelTiffLoader, find_loader_for


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope io",
        description="Inspect on-disk image layouts.",
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        title="subcommands",
        parser_class=YamlArgumentParser,
    )
    probe_parser = subparsers.add_parser(
        "probe",
        help=(
            "Identify the loader for one or more paths and emit "
            "format / channel / calibration metadata as YAML."
        ),
    )
    probe_parser.add_argument(
        "paths",
        nargs="+",
        help="One or more file paths defining a sample (e.g. a channel-suffix TIFF stem).",
    )
    return parser


def _serialize_metadata(metadata) -> dict[str, object]:
    calibration = None
    if metadata.calibration is not None:
        calibration = {
            "pixel_size_um": float(metadata.calibration.pixel_size_um),
            "source": metadata.calibration.source,
        }
    out_of_range_calibration, calibration_conflict = _calibrations_not_in_use(
        tuple(metadata.source_paths), resolved=calibration is not None
    )
    payload: dict[str, object] = {
        "loader_id": metadata.loader_id,
        "container_format": metadata.container_format,
        "source_paths": [str(path) for path in metadata.source_paths],
        "sample_id_suggestion": metadata.sample_id_suggestion,
        "channels": [
            {
                "index": int(a.index),
                "marker_id": a.marker_id,
                "marker_id_source": a.marker_id_source,
                "display_name": a.display_name,
            }
            for a in metadata.channels.assignments
        ],
        "calibration": calibration,
        "out_of_range_calibration": out_of_range_calibration,
        "calibration_conflict": calibration_conflict,
        "image_shapes": [list(shape) for shape in metadata.image_shapes],
        "dtypes": list(metadata.dtypes),
    }
    stated_by_channel = _stated_by_channel(tuple(metadata.source_paths))
    if stated_by_channel:
        payload["pixel_size_um_stated_by_channel"] = stated_by_channel
    return payload


def _stated_by_channel(paths: tuple[Path, ...]) -> dict[int, dict[str, float]]:
    """What each channel file states, by its position, when the files do not state one pixel size.

    Under the name a sample package records it by. It explains a
    calibration the loader leaves empty because the channel files disagree,
    and is absent when they agree, for one file, and when the files'
    metadata cannot be read (the loader reports what it can read).
    """

    try:
        return pixel_size_stated_by_channel(paths)
    except (
        CiliaScopeError,
        UnreadableImageFile,
        ValueError,
        OSError,
        LeicaSidecarMalformed,
        KeyenceSidecarMalformed,
    ):
        return {}


def _calibrations_not_in_use(
    paths: tuple[Path, ...], *, resolved: bool
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """The pixel sizes the files state that are not in use.

    A loader reports only a resolved calibration. This reports beside it,
    under names that say they are not in use: first a value from any source
    that lies outside the accepted range, which is never used.
    ``resolved`` says whether the loader
    reported a calibration; the out-of-range status then says so instead
    of asking for the pixel size. Second, sources that contradict each other
    with nothing to rank one above the other: the loader reports no
    calibration for those, and this lists the values so that the empty
    calibration is explained. Each is ``None`` when the files state no
    such thing, or when their metadata cannot be resolved.
    """

    try:
        resolution = resolve_file_pixel_size(paths)
    except CiliaScopeError as err:
        if err.code is not CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
            return None, None
        return (
            None,
            {
                "calibrations": list(err.context.get("calibrations") or ()),
                "status": (
                    "the sources disagree and nothing ranks one above the "
                    "other, so no pixel size is used; state it with "
                    "--pixel-size-um where a command takes it, or correct the "
                    "source that is wrong."
                ),
            },
        )
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed):
        return None, None
    out_of_range = None
    if resolution.out_of_range is not None:
        low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
        out_of_range = {
            "pixel_size_um": float(resolution.out_of_range.pixel_size_um),
            "source": resolution.out_of_range.source,
            "status": (
                f"outside {low:g} to {high:g} µm/px, so it is not used; "
                + (
                    "another source supplies the pixel size (see calibration)."
                    if resolved
                    else "state the pixel size with --pixel-size-um where a "
                    "command takes it, or as pixel_size_um in a "
                    "sample_metadata.yaml beside the image."
                )
            ),
        }
    return out_of_range, None


def _loader_validation_error(
    *,
    err: Exception,
    loader_id: str,
    paths: tuple[Path, ...],
) -> CiliaScopeError:
    if isinstance(err, FileNotFoundError):
        missing = Path(err.filename).name if err.filename else "a file the image needs"
        message = f"{missing} does not exist."
    elif isinstance(err, (InputRefusal, LeicaSidecarMalformed, KeyenceSidecarMalformed)):
        # Written for the person: said as it stands, with one closing stop.
        text = str(err).strip()
        message = text if text.endswith((".", "?", "!")) else f"{text}."
    else:
        message = "The files given could not be read as an image."
    return CiliaScopeError(
        code=CiliaScopeErrorCode.LOADER_VALIDATION_FAILED,
        message=message,
        context={
            "loader_id": loader_id,
            "paths": [str(path) for path in paths],
            "detail": str(err),
        },
    )


def _probe(paths: tuple[Path, ...]) -> int:
    unusable = _unusable_named_file(paths)
    if unusable is not None:
        emit_error(unusable)
        return unusable.exit_code
    loader = find_loader_for(paths)
    if loader is None:
        message = "No CiliaSCOPE loader recognizes the files given."
        context: dict[str, object] = {"paths": [str(path) for path in paths]}
        ambiguity = PackedChannelTiffLoader().refusal_reason(paths)
        if ambiguity is not None:
            message = f"{message} {ambiguity}"
            context["ambiguous_plane_roles"] = True
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=message,
            context=context,
        )
        emit_error(err)
        return err.exit_code
    try:
        metadata = loader.metadata(paths)
    except CiliaScopeError as err:
        emit_error(err)
        return err.exit_code
    except (
        FileNotFoundError,
        ValueError,
        LeicaSidecarMalformed,
        KeyenceSidecarMalformed,
    ) as err:
        cli_error = _loader_validation_error(
            err=err,
            loader_id=loader.loader_id,
            paths=paths,
        )
        emit_error(cli_error)
        return cli_error.exit_code
    emit_success(_serialize_metadata(metadata))
    return EXIT_SUCCESS


def _unusable_named_file(paths: tuple[Path, ...]) -> CiliaScopeError | None:
    """The refusal for a named path that is missing, or a TIFF by name that is not one.

    Said as every verb that takes an image file says it: the path once,
    with the reason in plain words, under ``invalid_cli_argument``. A path
    of another kind that exists is left to the loaders, which say whether
    any of them recognizes it.
    """

    for path in paths:
        if not path.exists():
            reason = "does not exist"
        elif path.suffix.lower() in {".tif", ".tiff"}:
            try:
                open_tiff_for_metadata(path).close()
                continue
            except UnreadableImageFile as err:
                reason = err.reason
        else:
            continue
        return CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{path} {reason}.",
            context={"path": str(path)},
        )
    return None


def run(argv: list[str]) -> int:
    return run_sub_verb(
        "io",
        argv,
        build_parser=_build_parser,
        handlers={"probe": lambda args: _probe(tuple(Path(item) for item in args.paths))},
        message="ciliascope io requires a sub-verb (probe)",
    )


__all__ = ["run"]
