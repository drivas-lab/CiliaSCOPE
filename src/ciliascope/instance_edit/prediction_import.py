"""Import connected components from raw prediction masks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ciliascope.errors import InputRefusal


@dataclass(frozen=True)
class PredictionImportResult:
    updated_mask: np.ndarray
    imported_mask: np.ndarray
    instance_id: int
    source_label: int
    pixel_count: int
    seed_yx: tuple[int, int]


def _dtype_for_instance_id(dtype: np.dtype, instance_id: int) -> np.dtype:
    label_dtype = np.dtype(dtype)
    if not np.issubdtype(label_dtype, np.integer):
        return np.dtype(np.int64)
    info = np.iinfo(label_dtype)
    if info.min <= instance_id <= info.max:
        return label_dtype
    return np.promote_types(label_dtype, np.min_scalar_type(instance_id))


def import_prediction_component(
    *,
    current_mask: np.ndarray,
    prediction_mask: np.ndarray,
    imported_mask: np.ndarray | None,
    click_yx: tuple[float, float],
    instance_id: int,
    overlap_policy: str = "share_overlap",
) -> PredictionImportResult | None:
    """Copy the clicked prediction component into ``current_mask``.

    Returns ``None`` when the click lands on prediction background.
    """

    current = np.asarray(current_mask)
    prediction = np.asarray(prediction_mask)
    if current.ndim != 2 or prediction.ndim != 2:
        raise ValueError("current_mask and prediction_mask must be 2-D")
    if current.shape != prediction.shape:
        raise ValueError(
            "current_mask and prediction_mask must share shape; got "
            f"{current.shape} and {prediction.shape}"
        )
    if imported_mask is None:
        imported = np.zeros(current.shape, dtype=current.dtype)
    else:
        imported = np.asarray(imported_mask)
        if imported.shape != current.shape:
            raise ValueError(
                "imported_mask must share current_mask shape; got "
                f"{imported.shape} and {current.shape}"
            )
        imported = imported.astype(current.dtype, copy=True)

    if len(click_yx) != 2:
        raise ValueError("click_yx must contain row and column coordinates")
    row = int(round(float(click_yx[0])))
    col = int(round(float(click_yx[1])))
    if row < 0 or col < 0 or row >= current.shape[0] or col >= current.shape[1]:
        raise ValueError(f"click_yx {click_yx!r} is outside mask shape {current.shape}")

    source_label = int(prediction[row, col])
    if source_label == 0:
        return None
    component = _connected_component_from_seed(
        prediction,
        row=row,
        col=col,
        source_label=source_label,
    )
    if component is None:
        return None
    component_rows, component_cols = component
    return import_prediction_pixels(
        current_mask=current,
        component_rows=component_rows,
        component_cols=component_cols,
        imported_mask=imported,
        instance_id=instance_id,
        source_label=source_label,
        overlap_policy=overlap_policy,
    )


def import_prediction_pixels(
    *,
    current_mask: np.ndarray,
    component_rows: np.ndarray,
    component_cols: np.ndarray,
    imported_mask: np.ndarray | None,
    instance_id: int,
    source_label: int = 1,
    overlap_policy: str = "share_overlap",
) -> PredictionImportResult | None:
    """Copy explicit prediction-component coordinates into ``current_mask``.

    This is the crop-bounded companion to :func:`import_prediction_component`:
    prompt-based smart-add already knows the selected component pixels and
    should not materialize a full-FOV prediction mask to rediscover them.
    """

    current = np.asarray(current_mask)
    if current.ndim != 2:
        raise ValueError("current_mask must be 2-D")
    rows = np.asarray(component_rows, dtype=np.int64)
    cols = np.asarray(component_cols, dtype=np.int64)
    if rows.shape != cols.shape:
        raise ValueError("component_rows and component_cols must share shape")
    if rows.ndim != 1:
        rows = rows.reshape(-1)
        cols = cols.reshape(-1)
    if rows.size == 0:
        return None
    if (
        np.any(rows < 0)
        or np.any(cols < 0)
        or np.any(rows >= current.shape[0])
        or np.any(cols >= current.shape[1])
    ):
        raise ValueError("component coordinates are outside current_mask shape")
    if imported_mask is None:
        imported = np.zeros(current.shape, dtype=current.dtype)
    else:
        imported = np.asarray(imported_mask)
        if imported.shape != current.shape:
            raise ValueError(
                "imported_mask must share current_mask shape; got "
                f"{imported.shape} and {current.shape}"
            )
        imported = imported.astype(current.dtype, copy=True)

    instance_id = int(instance_id)
    if instance_id <= 0:
        raise ValueError("instance_id must be positive")
    output_dtype = _dtype_for_instance_id(current.dtype, instance_id)
    if output_dtype != current.dtype:
        current = current.astype(output_dtype, copy=True)
        if imported_mask is None:
            imported = np.zeros(current.shape, dtype=output_dtype)
        else:
            imported = imported.astype(output_dtype, copy=False)
    if np.any(current == instance_id):
        raise ValueError(
            f"instance_id {instance_id} already exists in current_mask; "
            "choose a new destination id"
        )

    component_rows = rows
    component_cols = cols
    current_values = current[component_rows, component_cols]
    overlap = current_values != 0
    if np.any(overlap):
        if overlap_policy == "import_unlabeled":
            keep = ~overlap
            if not np.any(keep):
                return None
            component_rows = component_rows[keep]
            component_cols = component_cols[keep]
        elif overlap_policy == "share_overlap":
            pass
        elif overlap_policy == "reject":
            raise InputRefusal(
                "The predicted object overlaps objects already in the mask; click an "
                "unlabeled one or edit the existing object."
            )
        else:
            raise ValueError(f"unknown overlap_policy {overlap_policy!r}")
    elif overlap_policy not in {"reject", "import_unlabeled", "share_overlap"}:
        raise ValueError(
            f"unknown overlap_policy {overlap_policy!r}"
        )

    updated = current.copy()
    updated[component_rows, component_cols] = instance_id
    imported[component_rows, component_cols] = instance_id
    return PredictionImportResult(
        updated_mask=updated,
        imported_mask=imported,
        instance_id=instance_id,
        source_label=int(source_label),
        pixel_count=int(component_rows.size),
        seed_yx=(int(component_rows[0]), int(component_cols[0])),
    )


def _connected_component_from_seed(
    prediction: np.ndarray,
    *,
    row: int,
    col: int,
    source_label: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if int(prediction[row, col]) != int(source_label):
        return None
    queue: deque[tuple[int, int]] = deque([(row, col)])
    seen: set[int] = {row * prediction.shape[1] + col}
    rows: list[int] = []
    cols: list[int] = []
    while queue:
        current_row, current_col = queue.popleft()
        rows.append(current_row)
        cols.append(current_col)
        for delta_row in (-1, 0, 1):
            for delta_col in (-1, 0, 1):
                if delta_row == 0 and delta_col == 0:
                    continue
                next_row = current_row + delta_row
                next_col = current_col + delta_col
                if (
                    next_row < 0
                    or next_col < 0
                    or next_row >= prediction.shape[0]
                    or next_col >= prediction.shape[1]
                ):
                    continue
                linear = next_row * prediction.shape[1] + next_col
                if (
                    linear in seen
                    or int(prediction[next_row, next_col]) != int(source_label)
                ):
                    continue
                seen.add(linear)
                queue.append((next_row, next_col))
    if not rows:
        return None
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def align_imported_prediction_mask(
    *,
    imported_mask: np.ndarray | None,
    current_mask: np.ndarray,
) -> np.ndarray | None:
    """Keep an imported-prediction workflow mask aligned to live labels."""

    if imported_mask is None:
        return None
    current = np.asarray(current_mask)
    imported = np.asarray(imported_mask)
    if imported.shape != current.shape:
        raise ValueError(
            "imported_mask must share current_mask shape; got "
            f"{imported.shape} and {current.shape}"
        )
    aligned = np.zeros(current.shape, dtype=current.dtype)
    accepted_pixels = imported != 0
    aligned[accepted_pixels] = current[accepted_pixels].astype(
        current.dtype, copy=False
    )
    aligned[current == 0] = 0
    return aligned
