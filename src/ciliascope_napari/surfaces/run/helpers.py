"""Pure utility functions for the Run section.

Module-level helpers with no dependency on :class:`RunSection` itself, so
the widget module carries only the widget.
"""

from __future__ import annotations

import logging

import re

import numpy as np

from ciliascope.contracts.validators import require_non_negative_float, require_positive_float
from ciliascope.data.labels import label_ids
from ciliascope.errors import (
    InputRefusal,
    NucleusRunnerNotInstalled,
    NucleusRunnerUnknown,
)
from ciliascope.inference.postprocess.run_merge import (
    kept_work_phrase,
    label_dtype_overflow,
    too_many_labels_refusal,
)
from ciliascope.inference.profiles.artifact_registry import (
    discover_available_cilium_profiles,
)
from ciliascope.inference.nucleus_diameter import (
    nucleus_diameter_px_for_runner as _nucleus_diameter_px_for_runner,
    smaller_image_axis_pixels as _smaller_image_axis_pixels,
)

_NUCLEUS_RUNNER_INSTALL_EXTRAS = {
    "cellpose-sam-cpsam": "nucleus-cellpose-sam",
}

_LOG = logging.getLogger("ciliascope_napari")

_NUCLEUS_RUNNER_DISPLAY_NAMES = {
    "watershed-otsu-distance": "Watershed",
    "cellpose-sam-cpsam": "Cellpose-SAM",
}
_CHILD_PROCESS_PENDING_LABEL = "supervised child process"


def _has_nonzero_mask(mask: np.ndarray | None) -> bool:
    return mask is not None and bool(np.any(np.asarray(mask) != 0))


_KEPT_SUFFIX = " will be kept where possible"


def _refresh_preservation_policy_text(
    *,
    has_edits: bool,
    has_imported: bool,
    has_opened: bool = False,
    noun: str = "object",
) -> str:
    """What a "Find again" run will keep, said before it runs.

    ``has_opened`` names the objects the image was opened with, which the
    run keeps whole; ``noun`` ("nucleus" / "cilium") names them.
    """

    phrase = kept_work_phrase(
        has_edits=has_edits,
        has_imported=has_imported,
        has_opened=has_opened,
        noun=noun,
    )
    return f"{phrase}{_KEPT_SUFFIX}"


def _refresh_preservation_tooltip_text(policy_text: str) -> str:
    if policy_text.endswith(_KEPT_SUFFIX):
        kept = policy_text[: -len(_KEPT_SUFFIX)].replace(
            "imported prediction pixels", "imported model pixels"
        )
        return f"Find again, keeping {kept} where possible."
    return "Find again, replacing masks that were not edited."


def _run_success_text(role: str, count: int, elapsed_seconds: float) -> str:
    if role == "nucleus":
        noun = "nucleus" if count == 1 else "nuclei"
    elif role == "cilium":
        noun = "cilium" if count == 1 else "cilia"
    else:
        noun = role if count == 1 else f"{role}s"
    return f"Found {count} {noun} in {elapsed_seconds:.1f} s"


def _opened_objects_fragment(
    role: str,
    *,
    opened: np.ndarray | None,
    kept: np.ndarray | None,
    before: np.ndarray | None,
    after: np.ndarray,
) -> str | None:
    """What a run did to an image opened with objects: how many it kept, how many it added.

    "Found N" counts the model's objects; when the image was opened with
    objects the mask keeps them and takes only the prediction's objects in
    empty areas, so N alone does not say what the mask now holds. ``None``
    when the image was opened with no objects of this kind.
    """

    opened_count = 0 if opened is None else len(label_ids(opened))
    if not opened_count:
        return None
    noun = role if opened_count == 1 else {"nucleus": "nuclei", "cilium": "cilia"}.get(role, f"{role}s")
    kept_count = 0 if kept is None else len(label_ids(kept))
    before_ids = set() if before is None else set(label_ids(before))
    added = len(set(label_ids(after)) - before_ids)
    if kept_count == opened_count:
        kept_part = "kept the 1" if opened_count == 1 else f"kept all {opened_count}"
    else:
        kept_part = f"kept {kept_count} of {opened_count}"
    return f"{kept_part} {noun} the image was opened with, added {added}"


def _join_human_list(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def _run_details_parts(
    *,
    result_text: str,
    source_model_id: str,
    device_label: str,
    elapsed_seconds: float,
    followup_parts: tuple[str, ...],
    warning_messages: tuple[str, ...],
) -> tuple[str, str]:
    warning_labels = tuple(_run_warning_label(message) for message in warning_messages)
    lines = [
        "Run details:",
        f"Result: {result_text}.",
        f"Runner: {_source_model_display_name(source_model_id)}.",
        f"Device: {_public_device_label(device_label)}.",
        f"Elapsed: {elapsed_seconds:.2f} s.",
    ]
    if followup_parts:
        lines.append(f"After run: {'. '.join(followup_parts)}.")
    for label, message in zip(warning_labels, warning_messages, strict=True):
        lines.extend(("", f"{label}:", str(message)))
    button_text = (
        "Check model scale"
        if any(label == "Model-scale warning" for label in warning_labels)
        else "Details"
    )
    return "\n".join(lines), button_text


def _run_warning_label(message: str) -> str:
    normalized = str(message).casefold()
    scale_terms = (
        "pixel size",
        "calibration",
        "micron",
        "micrometer",
        "µm",
    )
    ascii_um_unit = re.search(r"(?<![a-z])um(?![a-z])", normalized) is not None
    scale_word = re.search(r"\bscale\b", normalized) is not None
    if ascii_um_unit or scale_word or any(term in normalized for term in scale_terms):
        return "Model-scale warning"
    return "Diagnostic warning"


def _short_split_fragment(splits) -> str:
    """A short clause saying how many predicted objects came in disconnected pieces.

    Each such object is given one label per piece. Used both as a
    status-label suffix and as a followup_parts entry, so the visible label
    and the run-details tooltip carry the same words.
    """

    n = len(splits)
    noun = "object" if n == 1 else "objects"
    return f"{n} {noun} in disconnected pieces given a label per piece"


def _length_bounds_fragment(report) -> str | None:
    """Return a terse fragment naming detections the length bounds removed.

    ``None`` when the run had no bounds record or the bounds removed
    nothing, so the status line stays quiet about a rule that changed
    nothing. Reads the counts off the record the run produced rather than
    recomputing them from the mask.
    """

    if report is None:
        return None
    removed = (
        report.dropped_below_floor_count + report.dropped_above_ceiling_count
    )
    if removed == 0:
        return None
    return (
        f"{removed} detection{'s' if removed != 1 else ''} outside "
        f"{report.minimum_length_um:g}–{report.maximum_length_um:g} "
        "µm dropped"
    )


def _cast_split_result_or_raise(
    target_data: np.ndarray,
    *,
    layer_dtype: np.dtype,
    target_role: str,
) -> np.ndarray:
    """Cast ``target_data`` back to ``layer_dtype`` after auto-splitting.

    ``split_multicomponent_ids`` widens the dtype when fresh ids exceed
    the input dtype's max. Run layers are pinned to ``np.uint16``; silently
    re-casting would wrap overflowing fresh ids to background, so that case
    is refused instead.
    """

    if label_dtype_overflow(target_data, layer_dtype) is not None:
        raise too_many_labels_refusal(target_role, layer_dtype)
    return np.asarray(target_data).astype(layer_dtype, copy=False)


def nucleus_diameter_cap_warning(
    *,
    runner_id: str | None,
    auto_diameter: bool,
    diameter_um: object,
    pixel_size_um: object,
    nucleus_image_shape: tuple[int, ...] | None,
) -> str | None:
    """User-facing message when the requested diameter would be capped.

    Returns ``None`` when no refusal applies, including the cases that
    :func:`nucleus_diameter_env_value` already handles silently
    (native resolution, non-aware runner, invalid pixel size). Returns a
    short refusal string when the requested diameter exceeds the smaller
    image axis, so the run can surface the decision next to its
    run-details summary while the field is segmented at native
    resolution instead.
    """

    if nucleus_image_shape is None:
        return None
    diameter_px = _nucleus_diameter_px_for_runner(
        runner_id=runner_id,
        auto_diameter=auto_diameter,
        diameter_um=diameter_um,
        pixel_size_um=pixel_size_um,
    )
    if diameter_px is None:
        return None
    smaller_axis_px = _smaller_image_axis_pixels(nucleus_image_shape)
    if smaller_axis_px is None or diameter_px <= smaller_axis_px:
        return None
    try:
        diameter_value = float(diameter_um)
    except (TypeError, ValueError):
        return None
    return (
        f"Nucleus diameter {diameter_value:g} µm ({diameter_px:.0f} px) "
        f"exceeds the smaller image axis ({smaller_axis_px} px); "
        "segmenting at native resolution instead. Reduce the diameter or "
        "check Native resolution to silence this warning."
    )


# These three read thresholds out of a model profile's own config file,
# which a lab can hand-edit. An out-of-range value is the file's problem,
# not the code's, so each turns the shared validator's error into a refusal
# Find objects shows verbatim.


def _config_positive_float(value: object, *, name: str) -> float:
    try:
        return require_positive_float(value, name)
    except (TypeError, ValueError) as err:
        raise InputRefusal(
            f"{name} must be a positive finite number; got {value!r}"
        ) from err


def _config_non_negative_float(value: object, *, name: str) -> float:
    try:
        return require_non_negative_float(value, name)
    except (TypeError, ValueError) as err:
        raise InputRefusal(
            f"{name} must be a non-negative finite value; got {value!r}"
        ) from err


def _valid_pixel_size_um(pixel_size_um: float | None) -> bool:
    if pixel_size_um is None:
        return False
    try:
        pixel_size = float(pixel_size_um)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(pixel_size) and pixel_size > 0.0)


def _pixel_size_plausibility_blocker(pixel_size_registry: object) -> str | None:
    if not bool(getattr(pixel_size_registry, "plausibility_unresolved", False)):
        return None
    message = getattr(pixel_size_registry, "plausibility_message", None)
    if isinstance(message, str) and message.strip():
        return message
    return "Resolve the pixel-size warning on the Load images tab before running models."


def _join_unavailable_reasons(reasons: tuple[str, ...]) -> str:
    """Join availability-check reasons as one period-terminated paragraph.

    Each reason already reads as a complete sentence; joining with ``"; "``
    welds two sentences together and double-stamps the trailing period
    when callers also append ``"."`` at the end of the surrounding string.
    """

    cleaned = [reason.strip().rstrip(".").rstrip() for reason in reasons]
    cleaned = [reason for reason in cleaned if reason]
    if not cleaned:
        return ""
    return ". ".join(cleaned) + "."


def _nucleus_runner_not_installed_message(err: NucleusRunnerNotInstalled) -> str:
    display_name = _nucleus_runner_display_name(err.runner_id)
    if getattr(err, "unavailable_reasons", ()):
        reason_text = _join_unavailable_reasons(err.unavailable_reasons)
        if _reason_starts_with_display_name(reason_text, display_name):
            return reason_text
        return f"{display_name} is unavailable: {reason_text}"
    if err.missing_requirements == ("cuda_or_mps",):
        return f"{display_name} needs an NVIDIA or Apple Silicon GPU, which this computer lacks."
    _log_nucleus_runner_install_command(err)
    return f"{display_name} is not installed on this computer."


def _log_nucleus_runner_install_command(err: NucleusRunnerNotInstalled) -> None:
    """Log what is missing for a nucleus model and the command that installs it.

    The command is for whoever installs the plugin, so it goes to the log
    rather than the status line.
    """

    extra_name = _NUCLEUS_RUNNER_INSTALL_EXTRAS.get(
        err.runner_id,
        "nucleus-cellpose-sam",
    )
    _LOG.info(
        "nucleus model %s is missing %s; pip install 'ciliascope[%s]' installs it",
        err.runner_id,
        ", ".join(err.missing_requirements),
        extra_name,
    )


def _reason_starts_with_display_name(reason_text: str, display_name: str) -> bool:
    if not display_name:
        return False
    lowered = reason_text.casefold()
    lowered_name = display_name.casefold()
    if not lowered.startswith(lowered_name):
        return False
    tail_index = len(display_name)
    if tail_index == len(reason_text):
        return True
    # Guard against partial-prefix matches where a display name is a
    # prefix of a longer word. The next character must be a non-letter
    # so a runner-name prefix is only suppressed when it forms a
    # complete word.
    return not reason_text[tail_index].isalpha()


def _nucleus_runner_unknown_message(err: NucleusRunnerUnknown) -> str:
    _LOG.error(
        "nucleus runner %s is not registered; registered: %s",
        err.runner_id,
        ", ".join(err.registered_runner_ids) or "none",
    )
    return (
        f"{_nucleus_runner_display_name(err.runner_id)} is not registered on "
        "this install. Pick another nucleus model."
    )


def _nucleus_runner_display_name(runner_id: str) -> str:
    return _NUCLEUS_RUNNER_DISPLAY_NAMES.get(runner_id, runner_id)


def nucleus_profile_display_name(
    profile_id: str, fallback_display_name: str | None
) -> str:
    """Annotator-facing label for a nucleus profile in the model combo.

    Built-in runner profiles keep their short curated names
    (``Watershed``, ``Cellpose-SAM``). A discovered
    fine-tuned profile -- which has no curated entry -- shows its
    manifest ``display_name`` instead, falling back to the raw profile
    id only when no display name is recorded.
    """

    curated = _NUCLEUS_RUNNER_DISPLAY_NAMES.get(profile_id)
    if curated is not None:
        return curated
    if fallback_display_name:
        return fallback_display_name
    return profile_id


def _source_model_display_name(source_model_id: str) -> str:
    try:
        profiles, _errors = discover_available_cilium_profiles(
            verify_hashes=False,
        )
        for profile in profiles:
            if profile.profile_id == source_model_id:
                return profile.display_name
    except Exception as exc:
        from ciliascope_napari.shared.debug import session_log

        session_log.get_session_logger().debug(
            "Profile discovery failed for display-name lookup of %s: %s",
            source_model_id,
            exc,
            exc_info=True,
        )
    return _nucleus_runner_display_name(source_model_id)


def _public_device_label(device_label: str) -> str:
    label = str(device_label).strip()
    if label.casefold() == _CHILD_PROCESS_PENDING_LABEL:
        return "background worker"
    known = {
        "cpu": "CPU",
        "cuda": "CUDA",
        "mps": "Apple Silicon GPU",
    }
    return known.get(label.casefold(), label)
