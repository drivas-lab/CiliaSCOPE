"""Structured operational-log helpers for plugin workflow steps.

Companion to :mod:`ciliascope_napari.shared.debug.session_log`: these
functions write per-session log lines that record what the plugin did
at each workflow boundary -- the live viewer's layer inventory, the
calibrated sample semantics at load, the run lifecycle (attempt,
begin, success, failure, cancel, stale result), the layers attached on
sample load, retire decisions, and swallowed exceptions. They are the
evidence a user attaches to a bug report.

Every helper emits through :func:`session_log.get_session_logger`, so it
shares the single per-launch log file and RSS-stamped formatter set up
there.
"""

from __future__ import annotations

import os
import shlex
import sys
import traceback
from collections.abc import Mapping, Sequence
from typing import Any

from ciliascope_napari.shared.debug.session_log import get_session_logger

_LAYER_INVENTORY_ENV = "CILIASCOPE_DEBUG_LAYERS"


def log_layer_inventory(viewer: Any, context: str) -> None:
    """Log the live viewer's layer inventory, gated by ``CILIASCOPE_DEBUG_LAYERS``.

    Diagnostic for the sample-switch mask-persistence question: at a given
    boundary, record every layer the viewer currently holds, its concrete
    class name, and the ``ciliascope_layer_role`` metadata tag the plugin
    stamps onto the layers it owns. A layer that belongs to a prior sample
    still present in a ``post-sample-load`` block is the surviving layer.

    No-op unless the env var is set, so it adds nothing to a normal
    session. Reads defensively: a viewer without a ``layers`` attribute,
    or a layer whose metadata access raises, is reported rather than
    allowed to mask the inventory.
    """
    if not os.environ.get(_LAYER_INVENTORY_ENV):
        return
    logger = get_session_logger()
    layers = getattr(viewer, "layers", None)
    if layers is None:
        logger.info(f"layer-inventory context={context} layers=<none>")
        return
    try:
        entries = list(layers)
    except (TypeError, RuntimeError, SystemError) as exc:
        logger.info(f"layer-inventory context={context} layers=<unreadable {exc!r}>")
        return
    logger.info(f"layer-inventory context={context} count={len(entries)} begin")
    for index, layer in enumerate(entries):
        cls = type(layer).__name__
        try:
            name = getattr(layer, "name", "")
        except (RuntimeError, SystemError):
            name = "<unreadable>"
        try:
            metadata = getattr(layer, "metadata", None) or {}
            role = metadata.get("ciliascope_layer_role", "<unset>")
        except (AttributeError, RuntimeError, SystemError):
            role = "<unreadable>"
        logger.info(
            f"layer-inventory context={context} [{index}] "
            f"class={cls} role={role} name={name!r}"
        )
    logger.info(f"layer-inventory context={context} end")


def _read_layer_attribute(layer: Any, name: str) -> Any:
    try:
        return getattr(layer, name)
    except (AttributeError, RuntimeError, SystemError):
        return "<unreadable>"


def _format_layer_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        try:
            return repr(tuple(value))
        except (TypeError, RuntimeError, SystemError):
            return "<unreadable>"
    return str(value)


def _format_colormap(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    name = _read_layer_attribute(value, "name")
    if name != "<unreadable>":
        return _format_layer_value(name)
    return _format_layer_value(value)


def _channel_assignment_source_by_index(state: Any) -> dict[int, str]:
    channels = getattr(state, "channels", None)
    assignments = getattr(channels, "assignments", ()) if channels is not None else ()
    sources: dict[int, str] = {}
    for assignment in assignments:
        try:
            index = int(getattr(assignment, "index"))
            source = getattr(assignment, "marker_id_source")
        except (AttributeError, TypeError, ValueError):
            continue
        sources[index] = str(source)
    return sources


def _safe_tuple_attr(obj: Any, attr: str) -> tuple[Any, ...]:
    try:
        value = getattr(obj, attr, ()) or ()
        return tuple(value)
    except (AttributeError, TypeError, RuntimeError, SystemError):
        return ()


def _safe_bool_attr(obj: Any, attr: str) -> bool:
    try:
        return bool(getattr(obj, attr, False))
    except (AttributeError, RuntimeError, SystemError):
        return False


def _safe_attr(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        return getattr(obj, attr, default)
    except (AttributeError, RuntimeError, SystemError):
        return default


def _format_log_value(value: Any) -> str:
    if value is None:
        return "None"
    text = str(value)
    if text == "":
        return "''"
    return shlex.quote(text)


def _format_shape(shape: Any) -> str:
    try:
        return "(" + ",".join(str(int(dim)) for dim in tuple(shape)) + ")"
    except (TypeError, ValueError, RuntimeError, SystemError):
        return "<unreadable>"


def _format_shapes(shapes: Sequence[Any]) -> str:
    return ",".join(_format_shape(shape) for shape in shapes)


def _sample_id_from_state(state: Any) -> Any:
    identity = _safe_attr(state, "identity")
    return _safe_attr(identity, "sample_id")


def _run_state_fields(state: Any) -> str:
    pixel_size, pixel_size_source = _pixel_size_fields_from_state(state)
    return (
        f"sample_id={_format_log_value(_sample_id_from_state(state))} "
        f"pixel_size={_format_log_value(pixel_size)} "
        f"pixel_size_source={_format_log_value(pixel_size_source)}"
    )


def _pixel_size_fields_from_calibration(calibration: Any) -> tuple[str, str]:
    if calibration is None:
        return "None", "None"
    try:
        value = getattr(calibration, "pixel_size_um")
    except (AttributeError, RuntimeError, SystemError):
        value = None
    try:
        source = getattr(calibration, "source")
    except (AttributeError, RuntimeError, SystemError):
        source = None
    return (
        "None" if value is None else str(value),
        "None" if source is None else str(source),
    )


def _pixel_size_fields_from_state(state: Any) -> tuple[str, str]:
    try:
        registry = getattr(state, "pixel_size")
    except (AttributeError, RuntimeError, SystemError):
        return "None", "None"
    try:
        value = getattr(registry, "value")
    except (AttributeError, RuntimeError, SystemError):
        value = None
    try:
        source = getattr(registry, "source")
    except (AttributeError, RuntimeError, SystemError):
        source = None
    return (
        "None" if value is None else str(value),
        "None" if source is None else str(source),
    )


def _log_sample_semantics(
    *,
    stage: str,
    source_count: int,
    image_layer_count: int,
    channel_layer_path_count: int,
    channel_assignment_count: int,
    overlay_derived: bool,
    source_plane_indices: Any,
    source_plane_count: Any,
    pixel_size: str,
    pixel_size_source: str,
) -> None:
    count_mismatch = (
        source_count != image_layer_count
        or channel_layer_path_count != image_layer_count
        or channel_assignment_count != image_layer_count
    )
    get_session_logger().info(
        "sample-load-semantic "
        f"stage={stage} "
        f"source_count={source_count} "
        f"image_layer_count={image_layer_count} "
        f"channel_layer_path_count={channel_layer_path_count} "
        f"channel_assignment_count={channel_assignment_count} "
        f"overlay_derived={overlay_derived} "
        f"source_plane_indices={source_plane_indices!r} "
        f"source_plane_count={source_plane_count!r} "
        f"pixel_size={pixel_size} "
        f"pixel_size_source={pixel_size_source} "
        f"count_mismatch={count_mismatch}"
    )


def log_loaded_sample_semantics(loaded: Any, *, stage: str) -> None:
    """Record semantic counts carried by a loader result."""

    try:
        channels = getattr(loaded, "channels", None)
        assignments = tuple(getattr(channels, "assignments", ()) or ())
    except (AttributeError, TypeError, RuntimeError, SystemError):
        assignments = ()
    pixel_size, pixel_size_source = _pixel_size_fields_from_calibration(
        _safe_attr(loaded, "calibration")
    )
    _log_sample_semantics(
        stage=stage,
        source_count=len(_safe_tuple_attr(loaded, "source_paths")),
        image_layer_count=len(_safe_tuple_attr(loaded, "image_layers")),
        channel_layer_path_count=len(_safe_tuple_attr(loaded, "channel_layer_paths")),
        channel_assignment_count=len(assignments),
        overlay_derived=_safe_bool_attr(loaded, "overlay_derived"),
        source_plane_indices=_safe_attr(loaded, "source_plane_indices"),
        source_plane_count=_safe_attr(loaded, "source_plane_count"),
        pixel_size=pixel_size,
        pixel_size_source=pixel_size_source,
    )


def log_state_sample_semantics(state: Any, *, stage: str) -> None:
    """Record semantic counts after a loaded sample has mutated state."""

    try:
        identity = getattr(state, "identity")
        source_paths = tuple(getattr(identity, "source_paths", ()) or ())
    except (AttributeError, TypeError, RuntimeError, SystemError):
        source_paths = ()
    try:
        channels = getattr(state, "channels", None)
        assignments = tuple(getattr(channels, "assignments", ()) or ())
    except (AttributeError, TypeError, RuntimeError, SystemError):
        assignments = ()
    pixel_size, pixel_size_source = _pixel_size_fields_from_state(state)
    _log_sample_semantics(
        stage=stage,
        source_count=len(source_paths),
        image_layer_count=len(_safe_tuple_attr(state, "image_layers")),
        channel_layer_path_count=len(_safe_tuple_attr(state, "channel_layer_paths")),
        channel_assignment_count=len(assignments),
        overlay_derived=_safe_bool_attr(state, "overlay_derived"),
        source_plane_indices=_safe_attr(state, "overlay_source_plane_indices"),
        source_plane_count=_safe_attr(state, "overlay_source_plane_count"),
        pixel_size=pixel_size,
        pixel_size_source=pixel_size_source,
    )


def log_run_attempt(
    state: Any,
    *,
    target: str,
    result: str,
    merge_policy: str,
    reason: str | None = None,
    runner_id: str | None = None,
    profile_id: str | None = None,
) -> None:
    """Record a semantic run attempt boundary."""

    get_session_logger().info(
        "run-attempt "
        f"target={_format_log_value(target)} "
        f"result={_format_log_value(result)} "
        f"merge_policy={_format_log_value(merge_policy)} "
        f"{_run_state_fields(state)} "
        f"runner_id={_format_log_value(runner_id)} "
        f"profile_id={_format_log_value(profile_id)} "
        f"reason={_format_log_value(reason)}"
    )


def log_run_begin(
    state: Any,
    *,
    target: str,
    merge_policy: str,
    input_shapes: Sequence[Any],
    runner_id: str | None = None,
    profile_id: str | None = None,
    device: str | None = None,
) -> None:
    """Record the boundary after run context capture and before worker start."""

    get_session_logger().info(
        "run-begin "
        f"target={_format_log_value(target)} "
        f"merge_policy={_format_log_value(merge_policy)} "
        f"{_run_state_fields(state)} "
        f"runner_id={_format_log_value(runner_id)} "
        f"profile_id={_format_log_value(profile_id)} "
        f"device={_format_log_value(device)} "
        f"input_shapes={_format_shapes(input_shapes)}"
    )


def log_run_success(
    state: Any,
    *,
    target: str,
    merge_policy: str,
    source_model_id: str | None,
    device: str | None,
    elapsed_seconds: float | None,
    output_shape: Any,
    object_count: int | None,
    phase_durations_s: Mapping[str, object] | None = None,
    object_counts: Mapping[str, object] | None = None,
) -> None:
    """Record an accepted prediction result after state mutation."""

    elapsed = "None" if elapsed_seconds is None else f"{float(elapsed_seconds):.3f}"
    get_session_logger().info(
        "run-success "
        f"target={_format_log_value(target)} "
        f"merge_policy={_format_log_value(merge_policy)} "
        f"{_run_state_fields(state)} "
        f"source_model_id={_format_log_value(source_model_id)} "
        f"device={_format_log_value(device)} "
        f"elapsed_seconds={elapsed} "
        f"output_shape={_format_shape(output_shape)} "
        f"object_count={_format_log_value(object_count)} "
        f"phase_durations_s={_format_log_value(dict(phase_durations_s or {}))} "
        f"object_counts={_format_log_value(dict(object_counts or {}))}"
    )


def log_run_failure(
    state: Any,
    *,
    target: str,
    failure_kind: str | None,
    message: str | None,
    detail: str | None = None,
    log_directory: str | None = None,
    log_context: Any | None = None,
    runner_id: str | None = None,
    profile_id: str | None = None,
    device: str | None = None,
    merge_policy: str | None = None,
    elapsed_seconds: float | None = None,
) -> None:
    """Record a structured run failure boundary.

    ``message`` is the sentence the person was shown; ``detail`` is what
    actually went wrong (the exception's class and text), which that
    sentence leaves out and says is in the session log.
    """

    if log_context is not None:
        runner_id = runner_id if runner_id is not None else _safe_attr(log_context, "runner_id")
        profile_id = profile_id if profile_id is not None else _safe_attr(log_context, "profile_id")
        device = device if device is not None else _safe_attr(log_context, "device")
        merge_policy = (
            merge_policy
            if merge_policy is not None
            else _safe_attr(log_context, "merge_policy")
        )
    elapsed = "None" if elapsed_seconds is None else f"{float(elapsed_seconds):.3f}"
    get_session_logger().info(
        "run-failure "
        f"target={_format_log_value(target)} "
        f"merge_policy={_format_log_value(merge_policy)} "
        f"{_run_state_fields(state)} "
        f"runner_id={_format_log_value(runner_id)} "
        f"profile_id={_format_log_value(profile_id)} "
        f"device={_format_log_value(device)} "
        f"elapsed_s={elapsed} "
        f"failure_kind={_format_log_value(failure_kind)} "
        f"message={_format_log_value(message)} "
        f"detail={_format_log_value(detail)} "
        f"log_directory={_format_log_value(log_directory)}"
    )


def log_folder_measure_field_failed(
    *,
    sample_id: str,
    error_code: str | None,
    message: str | None,
) -> None:
    """Record one field a folder measurement could not measure.

    The run record on disk keeps the same fields, but a bug report is read
    from the session log first, so the image name and the reason travel
    there too. Warning tier, because the run itself went on.
    """

    get_session_logger().warning(
        "folder-measure-field-failed "
        f"sample_id={_format_log_value(sample_id)} "
        f"error_code={_format_log_value(error_code)} "
        f"message={_format_log_value(message)}"
    )


def log_folder_measure_end(
    *,
    terminal_status: str,
    run_dir: Any,
    measured: int | None = None,
    reused: int | None = None,
    failed: int | None = None,
    skipped: int | None = None,
    error: str | None = None,
) -> None:
    """Record how a folder measurement settled and where its record lives.

    The run directory named here is what the bug-report bundle reads
    ``batch_run.yaml`` from. Counts are absent when the run raised before
    it could classify its fields; ``error`` carries that failure text.
    """

    counts = ""
    if measured is not None:
        counts = (
            f" measured={int(measured)} reused={int(reused or 0)} "
            f"failed={int(failed or 0)} skipped={int(skipped or 0)}"
        )
    error_field = "" if error is None else f" error={_format_log_value(error)}"
    get_session_logger().info(
        "folder-measure-end "
        f"terminal_status={_format_log_value(terminal_status)}"
        f"{counts}{error_field} "
        f"run_dir={_format_log_value(str(run_dir))}"
    )


def log_folder_predict_end(
    *,
    terminal_status: str,
    run_dir: Any,
    predicted: int | None = None,
    reused: int | None = None,
    failed: int | None = None,
    skipped: int | None = None,
    error: str | None = None,
) -> None:
    """Record how a folder prediction settled and where its record lives.

    A prediction that failed fields may never reach a measurement, so this
    line is how the bug-report bundle finds that run's ``batch_run.yaml``.
    Counts are absent when the pass stopped, and ``error`` carries why.
    """

    counts = ""
    if predicted is not None:
        counts = (
            f" predicted={int(predicted)} reused={int(reused or 0)} "
            f"failed={int(failed or 0)} skipped={int(skipped or 0)}"
        )
    error_field = "" if error is None else f" error={_format_log_value(error)}"
    get_session_logger().info(
        "folder-predict-end "
        f"terminal_status={_format_log_value(terminal_status)}"
        f"{counts}{error_field} "
        f"run_dir={_format_log_value(str(run_dir))}"
    )


def log_run_cancel_requested(
    state: Any,
    *,
    target: str,
    source: str,
) -> None:
    """Record a cooperative cancellation request."""

    get_session_logger().info(
        "run-cancel-requested "
        f"target={_format_log_value(target)} "
        f"source={_format_log_value(source)} "
        f"{_run_state_fields(state)}"
    )


def log_run_stale_result(
    state: Any,
    *,
    target: str,
    reason: str,
    output_shape: Any | None = None,
) -> None:
    """Record a discarded worker result whose context is no longer current."""

    get_session_logger().info(
        "run-stale-result "
        f"target={_format_log_value(target)} "
        f"reason={_format_log_value(reason)} "
        f"{_run_state_fields(state)} "
        f"output_shape={_format_shape(output_shape) if output_shape is not None else 'None'}"
    )


def log_sample_load_phase(marker: str, boundary: str) -> None:
    """Record a named sample-load phase boundary."""

    get_session_logger().info(
        "sample-load-phase "
        f"{_format_log_value(marker)} "
        f"{_format_log_value(boundary)}"
    )


def log_sample_load_layers(state: Any, context: str) -> None:
    """Record loaded image-layer display state after a sample-load boundary."""
    logger = get_session_logger()
    layers = getattr(state, "image_layers", None) or ()
    try:
        layer_entries = tuple(layers)
    except (TypeError, RuntimeError, SystemError) as exc:
        logger.info(f"sample-load-layers context={context} layers=<unreadable {exc!r}>")
        return
    marker_ids = tuple(getattr(state, "channel_marker_ids", ()) or ())
    marker_id_sources = _channel_assignment_source_by_index(state)
    logger.info(f"sample-load-layers context={context} count={len(layer_entries)} begin")
    for index, layer in enumerate(layer_entries):
        marker_id = marker_ids[index] if index < len(marker_ids) else None
        marker_id_text = str(marker_id) if marker_id else "None"
        marker_id_source = marker_id_sources.get(index, "None")
        name = _read_layer_attribute(layer, "name")
        contrast_limits = _read_layer_attribute(layer, "contrast_limits")
        contrast_limits_range = _read_layer_attribute(layer, "contrast_limits_range")
        gamma = _read_layer_attribute(layer, "gamma")
        colormap = _format_colormap(_read_layer_attribute(layer, "colormap"))
        logger.info(
            f"sample-load-layer context={context} index={index} name={name!r} "
            f"marker_id={marker_id_text} marker_id_source={marker_id_source} "
            f"contrast_limits={_format_layer_value(contrast_limits)} "
            f"contrast_limits_range={_format_layer_value(contrast_limits_range)} "
            f"gamma={_format_layer_value(gamma)} colormap={colormap}"
        )
    logger.info(f"sample-load-layers context={context} end")


def log_retire_decision(
    *,
    include_untracked: bool,
    mask_layer: Any,
    nucleus_mask_layer: Any,
    skip_layers: Any,
    image_layers: Any,
    to_remove: Any,
) -> None:
    """Log the inputs and computed removal set of a sample-retirement pass.

    Gated by ``CILIASCOPE_DEBUG_LAYERS``. Records whether the two tracked
    mask references were live at retirement and what the removal loop will
    act on, so a mask that stays on the canvas can be attributed to an
    untracked reference (``mask_layer=None``) versus a sweep miss.
    """
    if not os.environ.get(_LAYER_INVENTORY_ENV):
        return

    def _ident(layer: Any) -> str:
        if layer is None:
            return "None"
        try:
            return f"{type(layer).__name__}:{getattr(layer, 'name', '?')!r}"
        except (RuntimeError, SystemError):
            return f"{type(layer).__name__}:<unreadable>"

    get_session_logger().info(
        f"retire:decision include_untracked={include_untracked} "
        f"mask_layer={_ident(mask_layer)} nucleus_mask_layer={_ident(nucleus_mask_layer)} "
        f"skip={len(tuple(skip_layers))} image_layers={len(tuple(image_layers))} "
        f"to_remove=[{', '.join(_ident(layer) for layer in to_remove)}]"
    )


def log_swallowed_exception(context: str) -> None:
    """Log the current exception with its traceback at WARNING level.

    Lets an otherwise-swallowed exception leave evidence in the log. Call
    inside an ``except`` block; reads ``sys.exc_info()`` to capture the
    active exception.
    """
    exc_type, exc_value, exc_tb = sys.exc_info()
    if exc_type is None:
        return
    tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    get_session_logger().warning(f"swallowed-exception context={context}\n{tb}")
