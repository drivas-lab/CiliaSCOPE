"""Shared in-process Cellpose-SAM prediction call."""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec

import numpy as np

from ciliascope.contracts.validators import require_positive_float
from ciliascope.data.label_dtype import ensure_uint16_label_range
from ciliascope.runtime.devices import requested_accelerator_kind, select_device
from ciliascope.runtime.cellpose_stage_diagnostics import record_cellpose_stage
from ciliascope.runtime.child_env import INFERENCE_DEVICE_ENV_VAR
from ciliascope.runtime.model_cache import (
    CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR,
    ensure_cellpose_model_cache_dir_from_env_or_default,
    model_cache_info,
)

_MISSING = object()

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
"""The constructed Cellpose model resident in this process, at most one.

Constructing ``CellposeModel`` loads the full weight set, so it is done
once. Keyed on ``(model_id, device, cache_dir)``, the three inputs that
select which weights load and where from, and cleared on every insert so
a child process holds exactly one resident model's memory.
"""


def clear_cellpose_model_cache() -> None:
    """Drop the resident Cellpose model so the next call constructs afresh."""

    _MODEL_CACHE.clear()


def cellpose_sam_predict(
    image: np.ndarray,
    *,
    model_id: str = "cpsam",
    pixel_size_um: float,
    nucleus_diameter_px: float | None = None,
) -> np.ndarray:
    """Predict a 2-D ``uint16`` Cellpose-SAM nucleus instance mask inside a supervised
    child context.

    Validates positive finite ``pixel_size_um`` (µm/px), requires supervised context
    (and CPU containment when no accelerator was requested), checks ``cellpose``
    availability, and aborts with ``RuntimeError`` if a parent-requested accelerator
    downgrades to CPU before delegating to ``cellpose_sam_predict_headless``.
    """

    require_positive_float(pixel_size_um, "pixel_size_um")
    pixel_size = float(pixel_size_um)

    requested_device = _requested_accelerator_device()
    from ciliascope.runtime.runtime_safety import (
        require_supervised_runtime_context,
    )

    require_supervised_runtime_context(
        "cellpose_sam_predict",
        cpu_containment_required=requested_device is None,
    )
    _require_cellpose_available()

    device = select_device()
    if requested_device is not None and device.type not in {"cuda", "mps"}:
        raise RuntimeError(
            "Cellpose-SAM was launched without CPU containment because the "
            f"parent expected accelerator device {requested_device!r}, but "
            f"the runtime selected {device.type!r}; aborting before heavy "
            "inference."
        )

    return cellpose_sam_predict_headless(
        image,
        model_id=model_id,
        pixel_size_um=pixel_size,
        nucleus_diameter_px=nucleus_diameter_px,
        device=device,
    )


def cellpose_sam_predict_headless(
    image: np.ndarray,
    *,
    model_id: str = "cpsam",
    pixel_size_um: float,
    nucleus_diameter_px: float | None = None,
    device: object | None = None,
) -> np.ndarray:
    """Run Cellpose-SAM on one grayscale plane and return uint16 labels of the same
    shape. The diameter in pixels controls scaling to 30 px. None keeps native
    resolution. Calibration (µm/px) is checked separately. Cache one model per active
    checkpoint, device and cache directory.
    """

    pixel_size = float(pixel_size_um)
    if not np.isfinite(pixel_size) or pixel_size <= 0.0:
        raise ValueError(
            f"pixel_size_um must be a positive finite value, got {pixel_size_um!r}"
        )
    _require_cellpose_available()

    if device is None:
        device = select_device()

    input_image = np.asarray(image, dtype=np.float32)
    if input_image.ndim != 2:
        raise ValueError(
            "Cellpose-SAM expects a 2D input image, got "
            f"shape {input_image.shape}"
        )

    record_cellpose_stage("cache_resolve_begin")
    try:
        cellpose_cache_dir = ensure_cellpose_model_cache_dir_from_env_or_default()
    except OSError as exc:
        record_cellpose_stage(
            "cache_resolve_failed",
            detail={
                "exception_type": type(exc).__name__,
                "filename": exc.filename,
            },
        )
        raise RuntimeError(
            "Cellpose-SAM model cache directory is not writable: "
            f"{exc.filename or '~/.cellpose/models'}. "
            "Choose a writable Cellpose cache before running Cellpose-SAM."
        ) from exc
    cache_status = _cellpose_cache_status_payload(cellpose_cache_dir)
    record_cellpose_stage(
        "cache_resolve_end",
        detail={"cellpose_cache_status": cache_status},
    )
    prior_cache_env = os.environ.get(CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR)
    had_cache_env = CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR in os.environ
    os.environ[CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR] = str(cellpose_cache_dir)

    try:
        record_cellpose_stage("cellpose_import_begin")
        try:
            from cellpose import models as cellpose_models
            from cellpose.models import CellposeModel
        except ModuleNotFoundError as exc:
            record_cellpose_stage(
                "cellpose_import_failed",
                detail={
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            raise ModuleNotFoundError(
                "Cellpose-SAM prediction requires the 'cellpose' package"
            ) from exc
        record_cellpose_stage("cellpose_import_end")

        prior_model_dir = getattr(cellpose_models, "MODEL_DIR", _MISSING)
        prior_model_list_path = getattr(cellpose_models, "MODEL_LIST_PATH", _MISSING)
        cellpose_models.MODEL_DIR = cellpose_cache_dir
        cellpose_models.MODEL_LIST_PATH = os.fspath(
            cellpose_cache_dir / "gui_models.txt"
        )

        try:
            cache_key = (
                str(model_id),
                str(device),
                os.fspath(cellpose_cache_dir),
            )
            model = _MODEL_CACHE.get(cache_key)
            if model is None:
                record_cellpose_stage(
                    "model_construct_begin",
                    detail={
                        "device_type": getattr(device, "type", str(device)),
                        "model_id_kind": _model_id_kind(model_id),
                        "cellpose_cache_status": cache_status,
                    },
                )
                try:
                    model = CellposeModel(
                        gpu=device.type != "cpu",
                        device=device,
                        pretrained_model=model_id,
                    )
                except Exception as exc:
                    record_cellpose_stage(
                        "model_construct_failed",
                        detail={
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                            "cellpose_cache_status": _cellpose_cache_status_payload(
                                cellpose_cache_dir
                            ),
                        },
                    )
                    raise
                record_cellpose_stage(
                    "model_construct_end",
                    detail={
                        "cellpose_cache_status": _cellpose_cache_status_payload(
                            cellpose_cache_dir
                        )
                    },
                )
                # One resident model per child process: a new identity
                # (a profile switch in a context without worker-per-key
                # isolation) evicts the previous weights rather than
                # accumulating them.
                _MODEL_CACHE.clear()
                _MODEL_CACHE[cache_key] = model
            else:
                record_cellpose_stage(
                    "model_cache_hit",
                    detail={
                        "device_type": getattr(device, "type", str(device)),
                        "model_id_kind": _model_id_kind(model_id),
                    },
                )
            eval_kwargs: dict[str, object] = {"channels": [0, 0]}
            if nucleus_diameter_px is not None:
                eval_kwargs["diameter"] = float(nucleus_diameter_px)
            record_cellpose_stage(
                "eval_begin",
                detail={
                    "image_shape": list(input_image.shape),
                    "image_dtype": str(input_image.dtype),
                    "diameter_provided": nucleus_diameter_px is not None,
                },
            )
            from ciliascope.inference.runners.cellpose_sam_relative_position import (
                install_cached_relative_position,
            )

            try:
                # Cellpose-SAM's encoder is Segment Anything's; its relative-position
                # term runs with tables gathered once, giving bit-identical labels.
                install_cached_relative_position()
                labels, _flows, _styles = model.eval(input_image, **eval_kwargs)
            except Exception as exc:
                record_cellpose_stage(
                    "eval_failed",
                    detail={
                        "exception_type": type(exc).__name__,
                        "message": str(exc),
                    },
                )
                raise
            labels_array = np.asarray(labels)
            if labels_array.ndim != 2 or labels_array.shape != input_image.shape:
                raise ValueError(
                    "Cellpose-SAM prediction expects a 2D label image matching the "
                    f"input, got shape {labels_array.shape}"
                )
            result = ensure_uint16_label_range(labels_array, source="Cellpose-SAM")
            record_cellpose_stage(
                "eval_end",
                detail={
                    "label_shape": list(result.shape),
                    "label_dtype": str(result.dtype),
                },
            )
            return result
        finally:
            _restore_module_attr(cellpose_models, "MODEL_DIR", prior_model_dir)
            _restore_module_attr(
                cellpose_models, "MODEL_LIST_PATH", prior_model_list_path
            )
    finally:
        if had_cache_env:
            assert prior_cache_env is not None
            os.environ[CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR] = prior_cache_env
        else:
            os.environ.pop(CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR, None)


def _require_cellpose_available() -> None:
    if sys.modules.get("cellpose") is not None:
        return
    if "cellpose" in sys.modules:
        raise ModuleNotFoundError(
            "Cellpose-SAM prediction requires the 'cellpose' package"
        )
    try:
        available = find_spec("cellpose") is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        raise ModuleNotFoundError(
            "Cellpose-SAM prediction requires the 'cellpose' package"
        )


def _requested_accelerator_device() -> str | None:
    """Return the parent-requested accelerator label, if one was set."""

    device_label = os.environ.get(INFERENCE_DEVICE_ENV_VAR, "").strip().casefold()
    if requested_accelerator_kind(device_label) is not None:
        return device_label
    return None


def _restore_module_attr(module: object, name: str, value: object) -> None:
    if value is _MISSING:
        try:
            delattr(module, name)
        except AttributeError:
            pass
    else:
        setattr(module, name, value)


def _cellpose_cache_status_payload(path: PathLike) -> dict[str, object]:
    info = model_cache_info(path)
    return {
        "path": str(info.path),
        "exists": info.exists,
        "direct_file_count": info.direct_file_count,
        "direct_size_bytes": info.direct_size_bytes,
    }


def _model_id_kind(model_id: str) -> str:
    if os.sep in model_id or bool(os.altsep and os.altsep in model_id):
        return "checkpoint_path"
    return "builtin_tag"


PathLike = str | os.PathLike[str]
