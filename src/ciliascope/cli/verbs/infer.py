"""``ciliascope infer``: segment cilia in one two-channel image with an installed model.

The verb runs whichever installed cilium model profile the caller names
(``--profile-id``) through the same runner registry and supervised
inference path the plugin's Find objects tab and ``ciliascope batch`` use. The
profile decides the runner: a packaged nnU-Net model or a native light-model
artifact runs on the runner its profile declares. With no profile named, the
model-profile store's single default rule picks one; when that rule
cannot (nothing installed, or several equally ranked), the verb refuses
and lists the installed profile ids.

The pixel size comes from the image: its own metadata, then an acquisition
sidecar or ``sample_metadata.yaml`` beside it. ``--pixel-size-um`` states it
instead, for an image that carries none or carries a wrong one; the stated
value is compared with the image's own, and where the two disagree
``--pixel-size-source user_supplied`` names the stated value as the one to use.
The result names the pixel size the run used and where it came from, and
under ``pixel_size_notices`` what the resolver said about a value read from
the image (one corrected from what its metadata writes, say).

``--base-points-out`` writes, beside the mask, each predicted cilium's base
point as a predicted basal-body record. Only a model pack whose manifest lists
its base head as supervised predicts base points; naming the flag with any
other model is refused before the model runs. The records are keyed by the
labels in the written mask (after the cilium length bounds renumber them),
carry ``status: predicted`` and the recipe id of the rule that chose them, and
the file names the image, mask and checkpoint they came from.

``--min-cilium-length-um`` and ``--max-cilium-length-um`` set the length span
a found cilium must fall inside to be kept, as the two controls in Find
objects do; without them the span is the documented 0 to 10 µm. The span the
run used is reported with what it removed.

A top-level ``--print-schema`` emits the verb's argv shape as YAML
*without importing torch*, so a caller assembles its argument list from
the engine's own answer rather than from a hand-maintained copy that
drifts.
"""

from __future__ import annotations

import argparse
import math
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ciliascope.cli._cilium_length_flags import (
    MAX_CILIUM_LENGTH_DESCRIPTION,
    MAX_CILIUM_LENGTH_FLAG,
    MIN_CILIUM_LENGTH_DESCRIPTION,
    MIN_CILIUM_LENGTH_FLAG,
    add_cilium_length_arguments,
    cilium_length_bounds_from_args,
)
from ciliascope.cli.capabilities import INFERENCE_OUTPUT_SINKS
from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.batch.model_pairing import cilium_runner_kwargs_for
from ciliascope.contracts.model_profiles import CONDITIONED_CILIUM_RUNNER_ID
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    UnreadableImageFile,
    open_tiff_for_metadata,
    pixel_size_is_plausible,
    pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_probes import (
    out_of_range_pixel_size_note,
    resolution_reports,
    resolve_file_pixel_size,
)
from ciliascope.io.calibration.pixel_size_resolution import (
    reconcile_supplied_pixel_size_with_image,
)
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode
from ciliascope.hashing import sha256_of_file
from ciliascope.inference.conditioned_cascade_result import CascadeResultInvalid
from ciliascope.io.source.image_planes import ImagePlaneSource, image_plane_facts
from ciliascope.runtime.child_env import (
    CILIUM_PROFILE_ID_ENV_VAR,
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
)

run_supervised_inference_from_paths = None

# --- argv schema ----------------------------------------------------
#
# The schema below is the single source of truth that ``--print-schema``
# emits. Each entry describes one flag: name, whether it is required,
# the value type, and a short description. Nothing derives one from the
# other, so a flag added to argparse needs its entry added here in the
# same change or the published schema silently lags the parser.

_INFER_SCHEMA: dict[str, Any] = {
    "purpose": (
        "Segment cilia in one two-channel image with an installed cilium "
        "model profile."
    ),
    "arguments": [
        {
            "name": "--image",
            "type": "path",
            "required": True,
            "description": (
                "Path to the input image (TIFF). Channel 0 is the nucleus "
                "stain and channel 1 is the cilium stain; for a three-slot "
                "model pack, an optional secondary cilium channel can also "
                "be named with --secondary-cilium-channel."
            ),
        },
        {
            "name": "--cilium-role",
            "type": "string",
            "required": False,
            "description": (
                "Marker role carried by channel 1 of --image when running a "
                "multi-stain cilium pack (for example 'arl13b' or "
                "'acetylated-tubulin'). Defaults to the pack's primary "
                "cilium role; passing a role the pack does not support is "
                "refused before running."
            ),
        },
        {
            "name": "--secondary-cilium-channel",
            "type": "integer",
            "required": False,
            "description": (
                "Optional 0-based channel index in --image carrying a "
                "three-slot pack's secondary cilium stain (such as "
                "acetylated tubulin beside ARL13B on channel 1) for "
                "dual-stain inference. Must be >= 2 and requires a three-slot "
                "pack with primary cilium stain on channel 1."
            ),
        },
        {
            "name": "--profile-id",
            "type": "string",
            "required": False,
            "description": (
                "Id of an installed cilium model profile. Without it the "
                "default installed profile is used; when there is no default "
                "the verb refuses and lists the installed profile ids."
            ),
        },
        {
            "name": "--pixel-size-um",
            "type": "number",
            "required": False,
            "description": (
                "Pixel size in micrometres per pixel. Without it the pixel "
                "size is read from the image's metadata or a sidecar beside "
                "it, and the verb refuses an image that carries none. "
                "When the image also states a pixel size, the two are compared "
                "by their stated precision (sum of encoding half-units); on "
                "disagreement the verb refuses unless --pixel-size-source "
                "user_supplied names the supplied value as the chosen source. "
                f"A value outside {PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX[0]:g} to "
                f"{PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX[1]:g} micrometres per "
                "pixel is refused."
            ),
        },
        {
            "name": "--pixel-size-source",
            "type": "string",
            "required": False,
            "description": (
                "With --pixel-size-um only. 'user_supplied' explicitly "
                "chooses --pixel-size-um when it disagrees with the image's "
                "metadata."
            ),
        },
        {
            "name": "--output-mask",
            "type": "path",
            "required": True,
            "description": (
                "Path to write the predicted cilium instance mask as a "
                "TIFF."
            ),
        },
        {
            "name": "--base-points-out",
            "type": "path",
            "required": False,
            "description": (
                "Path to write each predicted cilium's base point as a YAML "
                "list of predicted basal-body records keyed by the mask's "
                "labels. Only a model whose pack lists its base head as "
                "supervised predicts base points; with any other model the "
                "verb refuses before running."
            ),
        },
        {
            "name": "--nucleus-mask",
            "type": "path",
            "required": False,
            "description": (
                "Path to a precomputed 2-D nucleus instance mask TIFF (or .npy) "
                "for a 3-channel nucleus-prior cilium model."
            ),
        },
        {
            "name": "--nucleus-profile",
            "type": "string",
            "required": False,
            "description": (
                "Installed nucleus model profile id to run on demand when "
                "serving a 3-channel nucleus-prior cilium model without --nucleus-mask."
            ),
        },
        {
            "name": MIN_CILIUM_LENGTH_FLAG,
            "type": "number",
            "required": False,
            "description": MIN_CILIUM_LENGTH_DESCRIPTION,
        },
        {
            "name": MAX_CILIUM_LENGTH_FLAG,
            "type": "number",
            "required": False,
            "description": MAX_CILIUM_LENGTH_DESCRIPTION,
        },
    ],
    "outputs": [
        {
            "name": "output_mask_path",
            "type": "path",
            "description": "Filesystem path of the written mask TIFF.",
        },
        {
            "name": "output_mask_sha256",
            "type": "sha256",
            "description": (
                "Hex sha256 of the on-disk mask bytes, suitable for "
                "registering as a sample-package companion-mask hash."
            ),
        },
        {
            "name": "source_model_id",
            "type": "string",
            "description": (
                "Stable identifier of the model that produced the mask: "
                "the id of the profile that ran."
            ),
        },
        {
            "name": "pixel_size_um",
            "type": "number",
            "description": "Pixel size, in micrometres per pixel, the run used.",
        },
        {
            "name": "pixel_size_um_source",
            "type": "string",
            "description": (
                "Where that pixel size came from: 'user_supplied' for "
                "--pixel-size-um, otherwise the metadata source it was read "
                "from ('imagej_metadata' for the value a file saved from "
                "ImageJ or Fiji states)."
            ),
        },
        {
            "name": "pixel_size_notices",
            "type": "list of strings",
            "description": (
                "Sentences about the pixel size read from the image, one "
                "each: a value corrected from what its metadata writes (an "
                "OME block divided by the pixel count), a source found "
                "beside the image and not used, sources that differ by more "
                "than their rounding. Empty when there is nothing to say or "
                "the pixel size was given with --pixel-size-um."
            ),
        },
        {
            "name": "base_points_path",
            "type": "path",
            "description": (
                "Filesystem path of the written base-point YAML. Present only "
                "with --base-points-out."
            ),
        },
        {
            "name": "base_point_count",
            "type": "integer",
            "description": (
                "How many cilia in the written mask received a predicted base "
                "point. Present only with --base-points-out."
            ),
        },
        {
            "name": "cilia_rejected_below_length_floor",
            "type": "integer",
            "description": (
                "Detections the cilium length bound removed for being "
                "shorter than its floor. The written mask excludes them. "
                "Present only when the run applied the bound."
            ),
        },
        {
            "name": "cilia_rejected_above_length_ceiling",
            "type": "integer",
            "description": (
                "Detections the cilium length bound removed for being "
                "longer than its ceiling. The written mask excludes them. "
                "Present only when the run applied the bound."
            ),
        },
        {
            "name": "cilium_length_bounds_um",
            "type": "string",
            "description": (
                "The length span, in micrometres, a detection had to fall "
                "inside to be kept, written as 'minimum-maximum'. Present "
                "only when the run applied the bound."
            ),
        },
    ],
}


def _emit_schema() -> int:
    emit_success(
        {
            "verb": "infer",
            "schema": _INFER_SCHEMA,
            "output_sinks": list(INFERENCE_OUTPUT_SINKS),
        }
    )
    return EXIT_SUCCESS


def _tiff_series_shape(path: Path) -> tuple[int, ...]:
    with open_tiff_for_metadata(path) as tif:
        return tuple(int(dim) for dim in tif.series[0].shape)


def _paths_overlap(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except OSError:
        return False


def _supervised_inference_path_runner():
    if run_supervised_inference_from_paths is not None:
        return run_supervised_inference_from_paths
    from ciliascope.runtime.inference_dispatch import (
        run_supervised_inference_from_paths as runner,
    )

    return runner


def _runner_unavailable_reasons(runner_id: str) -> tuple[str, ...]:
    """Reasons the runner cannot start in this environment, without importing it."""

    from ciliascope.runtime import runner_contract

    try:
        spec = runner_contract.get_inference_runner(runner_id)
    except KeyError:
        return (f"runner {runner_id!r} is not registered",)
    return runner_contract.runner_unavailable_reasons(spec)


def _build_infer_parser() -> argparse.ArgumentParser:
    """Build the argparse parser the verb accepts.

    Exposed as a module-level helper so the contract test can walk the
    parser's actions and pair them against ``_INFER_SCHEMA``. A flag
    rename in either place that does not match the other is a
    contract-drift failure.
    """
    parser = YamlArgumentParser(prog="ciliascope infer")
    parser.add_argument("--image", required=True)
    parser.add_argument("--cilium-role")
    parser.add_argument("--secondary-cilium-channel", type=int)
    parser.add_argument("--profile-id")
    parser.add_argument("--pixel-size-um", type=str)
    parser.add_argument("--pixel-size-source", choices=("user_supplied",), default=None)
    parser.add_argument("--output-mask", required=True)
    parser.add_argument("--base-points-out")
    parser.add_argument("--nucleus-mask")
    parser.add_argument("--nucleus-profile")
    add_cilium_length_arguments(parser)
    parser.add_argument("--print-schema", action="store_true")
    return parser


@dataclass(frozen=True)
class _SelectedModel:
    """The runner and child-process settings one model selection resolves to."""

    runner_id: str
    extra_env: dict[str, str]
    source_model_id: str
    runner_kwargs: dict[str, object] | None = None
    context: dict[str, str] = field(default_factory=dict)
    # Whether the model's pack lists a supervised base head, so a run returns
    # each cilium's base point beside the mask.
    predicts_base_side: bool = False
    primary_cilium_role: str = "arl13b"
    secondary_cilium_role: str | None = None
    # Whether the model's pack expects a derived nucleus-prior third channel.
    requires_nucleus_prior: bool = False


def _refuse(
    code: CiliaScopeErrorCode, message: str, context: dict[str, Any]
) -> int:
    err = CiliaScopeError(code=code, message=message, context=context)
    emit_error(err)
    return err.exit_code


def _refuse_implausible_pixel_size(
    code: CiliaScopeErrorCode,
    what: str,
    pixel_size_um: float,
    context: dict[str, Any],
) -> int:
    """Refuse a pixel size outside the sample-plane admission envelope.

    The model input is resampled by the ratio of this pixel size to the
    one the model was trained at, so a value orders of magnitude off asks
    for an image of absurd size. The envelope is the one the calibration
    readers apply to TIFF resolution tags; it is stated in the message,
    with the unit the value must be given in and two other forms it must
    not be given in.
    """

    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    return _refuse(
        code,
        f"{what} is not used: {pixel_size_outside_accepted_range(pixel_size_um)}. "
        "Give the image's pixel size in micrometres per pixel, not in "
        "nanometres or as pixels per micrometre.",
        {
            **context,
            "value": pixel_size_um,
            "accepted_range_um_per_px": [low, high],
        },
    )


def _installed_cilium_profiles() -> tuple[list[str], list[str]]:
    """The ids of the installed cilium profiles, and why each unreadable pack was refused."""

    from ciliascope.inference.profiles.model_profile_store import (
        discover_available_profiles,
    )

    profiles, errors = discover_available_profiles(
        "cilium", include_annotation_assist=True
    )
    return [str(profile.profile_id) for profile in profiles], [str(e) for e in errors]


def _refuse_profile_selection(profile_id: str | None) -> int:
    """Refuse an unknown or missing profile id, listing what is installed.

    A pack that could not be read is not installed, so naming its id finds
    nothing; the refusal then also says which packs were refused and why,
    so a damaged pack is not mistaken for a missing one.
    """

    installed, unreadable = _installed_cilium_profiles()
    listing = ", ".join(installed) if installed else "none"
    if profile_id is not None:
        message = (
            f"No installed cilium profile has id {profile_id!r}; "
            f"installed profile ids: {listing}."
        )
        context: dict[str, Any] = {"profile_id": profile_id}
    elif installed:
        message = (
            "No default cilium profile is installed; name one with "
            f"--profile-id. Installed profile ids: {listing}."
        )
        context = {}
    else:
        message = "No cilium model profile is installed; install one."
        context = {}
    context["installed_profile_ids"] = installed
    if unreadable:
        message += " Model packs that could not be read: " + "; ".join(unreadable) + "."
        context["unreadable_model_packs"] = unreadable
    return _refuse(CiliaScopeErrorCode.INVALID_CLI_ARGUMENT, message, context)


def _runner_not_runnable(runner_id: str, reasons: tuple[str, ...]) -> int:
    reason = "; ".join(reasons)
    return _refuse(
        CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
        reason,
        {"runner_id": runner_id, "runnable_reason": reason},
    )


def _select_profile(profile_id: str | None) -> _SelectedModel | int:
    """Select an installed cilium profile, or the default when none is named."""

    from ciliascope.inference.profiles.model_profile_store import (
        ProfileUnknown,
        clear_profile_cache,
        default_profile_id,
        resolve_profile,
    )

    clear_profile_cache()
    requested_id = profile_id
    if requested_id is None:
        requested_id = default_profile_id("cilium")
        if requested_id is None:
            return _refuse_profile_selection(None)
    try:
        # Naming an annotation-assist model explicitly reaches it even
        # when a real model is installed; only the unnamed default and
        # the picker set it aside.
        profile = resolve_profile(
            "cilium", requested_id, include_annotation_assist=True
        )
    except ProfileUnknown:
        return _refuse_profile_selection(requested_id)

    context = {
        "profile_id": str(profile.profile_id),
        "runner_id": str(profile.runner_id),
    }
    if profile.runner_id == CONDITIONED_CILIUM_RUNNER_ID:
        return _refuse(
            CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
            f"Profile {profile.profile_id!r} runs the conditioned cascade, "
            "which needs a paired nucleus model; run it with ciliascope batch.",
            context,
        )
    runner_id = str(profile.runner_id)
    reasons = _runner_unavailable_reasons(runner_id)
    if reasons:
        return _runner_not_runnable(runner_id, reasons)
    if profile.model_dir is None:
        return _refuse(
            CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID,
            f"Profile {profile.profile_id!r} has no on-disk artifact.",
            context,
        )
    if profile.unavailable_reasons:
        return _refuse(
            CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID,
            "; ".join(profile.unavailable_reasons),
            context,
        )

    manifest = _pack_manifest(profile)
    raw_kwargs = cilium_runner_kwargs_for(runner_id)
    return _SelectedModel(
        runner_id=runner_id,
        extra_env={CILIUM_PROFILE_ID_ENV_VAR: str(profile.profile_id)},
        source_model_id=str(profile.profile_id),
        runner_kwargs=None if raw_kwargs is None else dict(raw_kwargs),
        context=context,
        predicts_base_side=False if manifest is None else manifest.predicts_base_side,
        primary_cilium_role="arl13b" if manifest is None else manifest.cilium_role,
        secondary_cilium_role=None if manifest is None else manifest.secondary_cilium_role,
        requires_nucleus_prior=False if manifest is None else manifest.requires_nucleus_prior,
    )


def _pack_manifest(profile):
    """Return the parsed nnU-Net cilium manifest for ``profile``, or ``None``."""

    from ciliascope.contracts.model_profiles import NNUNET_CILIUM_ARTIFACT_FORMAT
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumInferenceManifest,
    )

    if profile.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT or profile.model_dir is None:
        return None
    return NnUnetCiliumInferenceManifest.read_yaml(
        Path(profile.model_dir) / MODEL_MANIFEST_FILENAME
    )


def _write_base_points(
    path: Path,
    *,
    base_side,
    image_path: Path,
    mask_path: Path,
    mask_sha256: str,
    source_model_id: str,
    pixel_size_um: float,
) -> int:
    """Write the run's predicted base points as basal-body records; return how many."""

    from ciliascope.io.yaml_files import write_yaml

    records = base_side.basal_body_annotations(source_model_profile_id=source_model_id)
    provenance = base_side.provenance
    write_yaml(
        path,
        {
            "schema": "ciliascope-predicted-base-points-v1",
            "image_path": str(image_path),
            "image_sha256": sha256_of_file(image_path),
            "mask_path": str(mask_path),
            "mask_sha256": mask_sha256,
            "source_model_id": source_model_id,
            "pixel_size_um": float(pixel_size_um),
            "recipe_id": provenance.recipe_id,
            "base_target_representation": provenance.base_target_representation,
            "supervised_heads": list(provenance.supervised_heads),
            "checkpoint_sha256": provenance.checkpoint_sha256,
            "coordinate_frame": "mask pixels, (row_px, col_px)",
            "basal_body_annotations": [record.to_dict() for record in records],
        },
    )
    return len(records)


def run(argv: list[str]) -> int:
    parser = _build_infer_parser()
    if "--print-schema" in argv:
        return _emit_schema()
    args = parser.parse_args(argv)

    image_path = Path(args.image)
    output_path = Path(args.output_mask)
    output_parent = output_path.parent
    if output_parent != Path() and (
        not output_parent.exists() or not output_parent.is_dir()
    ):
        return _refuse(
            CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE,
            f"The --output-mask folder {output_parent} does not exist or is not a folder.",
            {"output_mask": str(output_path), "parent": str(output_parent)},
        )
    if not image_path.exists():
        # A named file that cannot be used is a refused argument, in the
        # words every verb that takes an image file uses.
        return _refuse(
            CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            f"--image {image_path} does not exist.",
            {"flag": "--image", "image": str(image_path)},
        )
    if _paths_overlap(image_path, output_path):
        return _refuse(
            CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE,
            "--output-mask must not point at the input image.",
            {"image": str(image_path), "output_mask": str(output_path)},
        )

    base_points_path = None if args.base_points_out is None else Path(args.base_points_out)
    if base_points_path is not None:
        points_parent = base_points_path.parent
        if points_parent != Path() and not points_parent.is_dir():
            return _refuse(
                CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE,
                f"The --base-points-out folder {points_parent} does not exist or is not a folder.",
                {"base_points_out": str(base_points_path), "parent": str(points_parent)},
            )
        if _paths_overlap(base_points_path, image_path) or _paths_overlap(
            base_points_path, output_path
        ):
            return _refuse(
                CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE,
                "--base-points-out must not point at the input image or the output mask.",
                {"base_points_out": str(base_points_path)},
            )

    try:
        cilium_length_bounds = cilium_length_bounds_from_args(args)
    except CiliaScopeError as err:
        emit_error(err)
        return err.exit_code

    selected = _select_profile(args.profile_id)
    if isinstance(selected, int):
        return selected
    if base_points_path is not None and not selected.predicts_base_side:
        return _refuse(
            CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
            "--base-points-out needs a model whose pack lists its base head as "
            "supervised; this model's pack does not, so it predicts no base points.",
            {**selected.context, "base_points_out": str(base_points_path)},
        )

    cilium_role: str | None = None
    if args.cilium_role is not None:
        cilium_role = str(args.cilium_role).strip()
        if not cilium_role:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--cilium-role must be a non-empty marker role id.",
                {"flag": "--cilium-role"},
            )
        supported_roles = (
            (selected.primary_cilium_role,)
            if selected.secondary_cilium_role is None
            else (selected.primary_cilium_role, selected.secondary_cilium_role)
        )
        if cilium_role not in supported_roles:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"--cilium-role {cilium_role!r} is not supported by this model; "
                f"supported cilium roles: {', '.join(supported_roles)}.",
                {
                    **selected.context,
                    "flag": "--cilium-role",
                    "cilium_role": cilium_role,
                    "supported_cilium_roles": list(supported_roles),
                },
            )

    secondary_channel: int | None = args.secondary_cilium_channel
    if secondary_channel is not None:
        if selected.secondary_cilium_role is None:
            return _refuse(
                CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
                "--secondary-cilium-channel requires a three-slot model pack that "
                "declares a secondary cilium role; this model does not.",
                {
                    **selected.context,
                    "flag": "--secondary-cilium-channel",
                    "secondary_cilium_channel": secondary_channel,
                },
            )
        if cilium_role is not None and cilium_role != selected.primary_cilium_role:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--secondary-cilium-channel requires channel 1 to carry the primary "
                f"cilium role {selected.primary_cilium_role!r}, not {cilium_role!r}.",
                {
                    **selected.context,
                    "flag": "--secondary-cilium-channel",
                    "cilium_role": cilium_role,
                    "secondary_cilium_channel": secondary_channel,
                },
            )
        if secondary_channel < 2:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--secondary-cilium-channel must be a 0-based channel index >= 2 "
                f"(channels 0 and 1 are nucleus and primary cilium), got {secondary_channel}.",
                {
                    "flag": "--secondary-cilium-channel",
                    "secondary_cilium_channel": secondary_channel,
                },
            )

    # What the pixel-size resolver said about the value it read from the
    # image (a corrected OME value, a sidecar found and not used, sources
    # that differ); empty when the value was stated on the command line.
    pixel_size_notices: list[str] = []
    pixel_size_cross_checked_sources: tuple[str, ...] = ()
    pixel_size_cross_checked_stated: dict[str, float] = {}
    pixel_size_drift_absolute: float | None = None
    if args.pixel_size_um is not None:
        raw_pixel_size_text = str(args.pixel_size_um)
        try:
            pixel_size_um = float(raw_pixel_size_text)
        except ValueError:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--pixel-size-um must be a positive pixel size in µm/px, "
                f"not {raw_pixel_size_text!r}.",
                {"flag": "--pixel-size-um", "value": raw_pixel_size_text},
            )
        if not math.isfinite(pixel_size_um) or pixel_size_um <= 0.0:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--pixel-size-um must be a positive pixel size in µm/px, "
                f"not {pixel_size_um}.",
                {"flag": "--pixel-size-um", "value": pixel_size_um},
            )
        if not pixel_size_is_plausible(pixel_size_um):
            return _refuse_implausible_pixel_size(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                "--pixel-size-um",
                pixel_size_um,
                {"flag": "--pixel-size-um"},
            )
        try:
            reconciled = reconcile_supplied_pixel_size_with_image(
                image_path=image_path,
                supplied_value=pixel_size_um,
                supplied_text=raw_pixel_size_text,
                explicit_source=args.pixel_size_source,
                resolve_file=resolve_file_pixel_size,
                use_image_hint="or omit --pixel-size-um to use the image's pixel size",
            )
        except UnreadableImageFile as exc:
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"--image {exc}.",
                {"flag": "--image", "image": str(image_path), "reason": exc.reason},
            )
        except CiliaScopeError as exc:
            if exc.code is not CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
                raise
            return _refuse(exc.code, exc.message, dict(exc.context))
        pixel_size_um = reconciled.value
        pixel_size_source = str(reconciled.source)
        pixel_size_cross_checked_sources = reconciled.cross_checked_sources
        pixel_size_cross_checked_stated = dict(
            reconciled.cross_checked_stated_um_per_px
        )
        if (
            pixel_size_cross_checked_sources
            and reconciled.drift_absolute_um_per_px > 0.0
        ):
            pixel_size_drift_absolute = reconciled.drift_absolute_um_per_px
    elif args.pixel_size_source is not None:
        return _refuse(
            CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            "--pixel-size-source names where a value given with "
            "--pixel-size-um came from, and no --pixel-size-um was given.",
            {"flag": "--pixel-size-source", "value": str(args.pixel_size_source)},
        )
    else:
        # The resolver every entry point shares: the image's own metadata,
        # then an acquisition sidecar or sample_metadata.yaml beside it.
        try:
            resolution = resolve_file_pixel_size((image_path,))
        except UnreadableImageFile as exc:
            # Not a TIFF: a refused argument, naming the file once with
            # the reason.
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"--image {exc}.",
                {"flag": "--image", "image": str(image_path), "reason": exc.reason},
            )
        except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as exc:
            # The reader's own text names files and tags; it stays in the
            # context, and the sentence says which statement could not be used.
            if isinstance(exc, LeicaSidecarMalformed):
                what = "has a Leica acquisition sidecar that cannot be read as a pixel size"
            elif isinstance(exc, KeyenceSidecarMalformed):
                what = "has a Keyence metadata block that cannot be read as a pixel size"
            else:
                what = "states a pixel size in its metadata that cannot be used"
            return _refuse(
                CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                f"--image {image_path.name} {what}; state the pixel size with "
                "--pixel-size-um.",
                {"image": str(image_path), "reason": str(exc)},
            )
        except CiliaScopeError as exc:
            if exc.code is not CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
                raise
            return _refuse(exc.code, exc.message, dict(exc.context))
        calibration = resolution.resolved
        # A source found beside the image and not used (a sidecar that
        # cannot be read, say) is told after the refusal, one sentence each,
        # as a folder run's plan tells it, so the person hears both why no
        # value was taken and what else was found broken.
        left_out = "".join(
            f" {problem.rstrip().rstrip('.')}." for problem in resolution.sidecar_problems
        )
        if calibration is None and resolution.out_of_range is not None:
            return _refuse(
                CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                "--image carries no usable pixel size: "
                f"{out_of_range_pixel_size_note(resolution)}. State the pixel "
                f"size with --pixel-size-um.{left_out}",
                {
                    "image": str(image_path),
                    "out_of_range_pixel_size_um": float(
                        resolution.out_of_range.pixel_size_um
                    ),
                    "out_of_range_pixel_size_source": resolution.out_of_range.source,
                },
            )
        if calibration is None:
            return _refuse(
                CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
                f"--image carries no pixel size; state it with --pixel-size-um.{left_out}",
                {"image": str(image_path)},
            )
        pixel_size_um = float(calibration.pixel_size_um)
        pixel_size_source = str(calibration.source)
        pixel_size_notices = list(resolution_reports(resolution))

    try:
        image_shape = _tiff_series_shape(image_path)
    except UnreadableImageFile as exc:
        return _refuse(
            CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            f"--image {exc}.",
            {"flag": "--image", "image": str(image_path), "reason": exc.reason},
        )
    except Exception as exc:
        return _refuse(
            CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            "The channels of --image could not be read from its TIFF metadata; "
            "the reason in this error's context says why.",
            {"image": str(image_path), "reason": f"{type(exc).__name__}: {exc}"},
        )
    required_channels = (0, 1) if secondary_channel is None else (0, 1, secondary_channel)
    if len(image_shape) != 3 or image_shape[0] <= max(required_channels):
        return _refuse(
            CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            (
                "Cilium inference requires an image with nucleus and "
                "cilium channels on axis 0."
                if secondary_channel is None
                else f"--secondary-cilium-channel {secondary_channel} is out of range for "
                f"--image with {image_shape[0] if len(image_shape) == 3 else 0} channel(s) on axis 0."
            ),
            {"image_shape": image_shape},
        )
    # The model reads the nucleus from channel 0 and the cilium from
    # channel 1 (plus the optional secondary cilium channel when requested).
    # A file whose leading axis is not declared to be channels (pages that
    # could as well be z-slices or time points) is refused here with the
    # reader's own reason, before a model is started.
    for channel in required_channels:
        try:
            image_plane_facts(ImagePlaneSource(image_path, channel))
        except ValueError as exc:
            return _refuse(
                CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
                "--image does not give a nucleus channel and a cilium "
                f"channel: {exc}",
                {
                    "image": str(image_path),
                    "image_shape": image_shape,
                    "reason": str(exc),
                },
            )

    extra_env = dict(selected.extra_env)
    inference_kwargs: dict[str, Any] = {}
    effective_runner_kwargs: dict[str, Any] | None = (
        dict(selected.runner_kwargs) if selected.runner_kwargs is not None else None
    )
    if cilium_role is not None and cilium_role != selected.primary_cilium_role:
        effective_runner_kwargs = dict(effective_runner_kwargs or {})
        effective_runner_kwargs["cilium_role"] = cilium_role
    if args.nucleus_mask and args.nucleus_profile:
        return _refuse(
            CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            "Pass at most one of --nucleus-mask or --nucleus-profile.",
            {
                "nucleus_mask": str(args.nucleus_mask),
                "nucleus_profile": str(args.nucleus_profile),
            },
        )
    if args.nucleus_mask:
        nucleus_mask_path = Path(args.nucleus_mask)
        if not nucleus_mask_path.is_file():
            return _refuse(
                CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                f"--nucleus-mask does not exist: {nucleus_mask_path}",
                {"flag": "--nucleus-mask", "nucleus_mask": str(nucleus_mask_path)},
            )
        effective_runner_kwargs = dict(effective_runner_kwargs or {})
        effective_runner_kwargs["nucleus_instances_path"] = str(nucleus_mask_path)
    elif args.nucleus_profile:
        from ciliascope.inference.profiles.model_profile_store import (
            nucleus_checkpoint_path_for_profile_id,
        )

        extra_env[NUCLEUS_PROFILE_ID_ENV_VAR] = str(args.nucleus_profile)
        nucleus_ckpt = nucleus_checkpoint_path_for_profile_id(str(args.nucleus_profile))
        if nucleus_ckpt is not None:
            extra_env[NUCLEUS_CHECKPOINT_PATH_ENV_VAR] = nucleus_ckpt
    elif selected.requires_nucleus_prior:
        return _refuse(
            CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            "This 3-channel cilium model requires a nucleus prior: pass "
            "--nucleus-mask <path> or --nucleus-profile <profile_id>.",
            dict(selected.context),
        )
    if effective_runner_kwargs is not None:
        inference_kwargs["runner_kwargs"] = effective_runner_kwargs
    # With --base-points-out the mask is first written beside its final name,
    # under a name no other file in the folder has, and moved there only once
    # the run is known to have returned its base points, so a refused or
    # failed run leaves no mask without its points and touches no file the
    # folder already held.
    labels_path = (
        output_path.with_name(f".partial-{secrets.token_hex(8)}-{output_path.name}")
        if base_points_path is not None
        else output_path
    )
    try:
        try:
            result = _supervised_inference_path_runner()(
                runner_id=selected.runner_id,
                image_paths=tuple(image_path for _ in required_channels),
                input_channels=required_channels,
                pixel_size_um=pixel_size_um,
                output_labels_path=labels_path,
                extra_env=extra_env,
                cilium_length_bounds=cilium_length_bounds,
                **inference_kwargs,
            )
        except CascadeResultInvalid as err:
            # The model ran; what it returned cannot be used. The fault in its
            # result record is kept in the context, not shown.
            return _refuse(
                CiliaScopeErrorCode.MODEL_OUTPUT_INVALID,
                "The model ran and returned output that cannot be used; the reason "
                "in this error's context names the fault.",
                {
                    **selected.context,
                    "runner_id": selected.runner_id,
                    "field": err.field,
                    "result_record": str(err.sidecar_path),
                    "reason": str(err),
                },
            )
        if result.failure_report is not None:
            report = result.failure_report
            context: dict[str, object] = {
                **selected.context,
                "runner_id": selected.runner_id,
                "failure_kind": report.failure_kind,
                "detail_message": report.detail_message,
            }
            if result.run_dir is not None:
                context["run_dir"] = str(result.run_dir)
            return _refuse(
                CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE, report.user_message, context
            )
        if result.prediction is None:
            return _refuse(
                CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
                f"runner {selected.runner_id!r} did not return a prediction.",
                {**selected.context, "runner_id": selected.runner_id},
            )
        if base_points_path is not None:
            if result.base_side is None:
                return _refuse(
                    CiliaScopeErrorCode.MODEL_OUTPUT_INVALID,
                    "The model's pack lists a supervised base head, but the run "
                    "returned no base points; no mask was written.",
                    {**selected.context, "runner_id": selected.runner_id},
                )
        sha = sha256_of_file(labels_path)

        # The harness applies the cilium detection bounds on the way out, so
        # the mask just written already excludes what fell outside them. A
        # caller comparing two runs of the same field would otherwise see the
        # count change with nothing saying why.
        payload = {
            "output_mask_path": str(output_path),
            "output_mask_sha256": sha,
            "source_model_id": result.source_model_id or selected.source_model_id,
            "pixel_size_um": pixel_size_um,
            "pixel_size_um_source": pixel_size_source,
            "pixel_size_notices": pixel_size_notices,
        }
        if pixel_size_cross_checked_sources:
            payload["pixel_size_um_cross_checked_sources"] = list(
                pixel_size_cross_checked_sources
            )
            payload["pixel_size_um_cross_checked_stated_um_per_px"] = (
                pixel_size_cross_checked_stated
            )
            if pixel_size_drift_absolute is not None:
                payload[
                    "pixel_size_um_cross_check_drift_warning_absolute_um_per_px"
                ] = pixel_size_drift_absolute
        if base_points_path is not None:
            payload["base_points_path"] = str(base_points_path)
            payload["base_point_count"] = _write_base_points(
                base_points_path,
                base_side=result.base_side,
                image_path=image_path,
                mask_path=output_path,
                mask_sha256=sha,
                source_model_id=str(payload["source_model_id"]),
                pixel_size_um=pixel_size_um,
            )
            # The mask takes its final name only once its points are written.
            labels_path.replace(output_path)
        bounds = result.cilium_length_bounds
        if bounds is not None:
            payload["cilia_rejected_below_length_floor"] = (
                bounds.dropped_below_floor_count
            )
            payload["cilia_rejected_above_length_ceiling"] = (
                bounds.dropped_above_ceiling_count
            )
            payload["cilium_length_bounds_um"] = (
                f"{bounds.minimum_length_um:g}-{bounds.maximum_length_um:g}"
            )
        emit_success(payload)
        return EXIT_SUCCESS
    finally:
        if labels_path != output_path:
            labels_path.unlink(missing_ok=True)


__all__ = ["run"]
