"""Shared child-side output writer and parent-side result validator for one-shot and
persistent inference workers.

Defers ``numpy`` and ``tifffile`` imports until call time so children can apply CPU
containment before initializing numeric thread pools.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ciliascope.io.formats.ome_tiff import write_ome_tiff
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.validators import require_text

if TYPE_CHECKING:
    import numpy as np

CONDITIONED_RESULT_SIDECAR_FILE_NAME = "conditioned_cilium_result.yaml"
CONDITIONED_NUCLEUS_LABELS_FILE_NAME = "conditioned_nucleus_labels.ome.tif"
BASE_SIDE_RESULT_SIDECAR_FILE_NAME = "predicted_base_side.yaml"


class ChildResultRejected(ValueError):
    """Raised when a child reports ``status="succeeded"`` but fails parent-side output
    or provenance validation.
    """


# ---------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------


def write_inference_outputs(
    result: object,
    *,
    output_labels: Path,
    pixel_size_um: float,
    source: str,
    stage: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Write 2-D ``uint16`` labels (and any conditioned-cascade or base-side sidecar)
    and return absolute path fields. Accepts a label array, conditioned-cascade
    result (also writing nucleus OME-TIFF), or ``BaseSideRunResult``. It calls
    optional ``stage`` around the label write. Raises ``ValueError`` on non-2D,
    non-integer, negative, or out-of-range ``uint16`` labels.
    """

    import numpy as np

    from ciliascope.data.label_dtype import ensure_uint16_label_range

    sidecar = conditioned_cilium_result_payload(result)
    base_side_sidecar = None if sidecar is not None else base_side_result_payload(result)
    if sidecar is not None or base_side_sidecar is not None:
        label_source = getattr(result, "cilium_instances")
    else:
        label_source = result
    label_array = np.asarray(label_source)
    if label_array.ndim != 2:
        raise ValueError(f"{source} returned non-2D labels: {label_array.shape}")
    label_array = ensure_uint16_label_range(
        label_array,
        source=source,
        require_integer_dtype=True,
        reject_negative=True,
    )
    output_labels.parent.mkdir(parents=True, exist_ok=True)
    if stage is not None:
        stage("labels_write_begin")
    write_ome_tiff(output_labels, label_array, pixel_size_um=pixel_size_um)
    if stage is not None:
        stage("labels_write_end")

    fields = {"output_labels_path": str(output_labels.resolve())}
    if sidecar is not None:
        nucleus_path = _write_conditioned_nucleus_labels(
            result,
            output_labels=output_labels,
            pixel_size_um=pixel_size_um,
        )
        if nucleus_path is not None:
            sidecar["nucleus_instances_path"] = str(nucleus_path.resolve())
        sidecar_path = output_labels.with_name(CONDITIONED_RESULT_SIDECAR_FILE_NAME).resolve()
        write_yaml(sidecar_path, sidecar)
        fields["result_sidecar_path"] = str(sidecar_path)
    elif base_side_sidecar is not None:
        sidecar_path = output_labels.with_name(BASE_SIDE_RESULT_SIDECAR_FILE_NAME).resolve()
        write_yaml(sidecar_path, base_side_sidecar)
        fields["result_sidecar_path"] = str(sidecar_path)
    return fields


def base_side_result_payload(result: object) -> dict[str, Any] | None:
    """The sidecar mapping for a base-side run result, or None for anything else."""

    base_side = getattr(result, "base_side", None)
    if base_side is None or not hasattr(result, "cilium_instances"):
        return None
    to_payload = getattr(base_side, "to_payload", None)
    if to_payload is None:
        return None
    return dict(to_payload())


def runner_lineage_fields(runner: object) -> dict[str, Any]:
    """Extract optional non-blank ``training_commit_sha``,
    ``training_data_manifest_sha256``, and ``inference_runtime`` from ``runner``,
    omitting absent fields.
    """

    fields: dict[str, Any] = {}
    training_commit_sha = _optional_runner_text(runner, "training_commit_sha")
    if training_commit_sha is not None:
        fields["training_commit_sha"] = training_commit_sha
    manifest_sha256 = _optional_runner_text(runner, "training_data_manifest_sha256")
    if manifest_sha256 is not None:
        fields["training_data_manifest_sha256"] = manifest_sha256
    inference_runtime = runner_inference_runtime(runner)
    if inference_runtime is not None:
        fields["inference_runtime"] = inference_runtime
    return fields


def runner_inference_runtime(runner: object) -> dict[str, str] | None:
    """Return a runner's flat non-empty string mapping ``inference_runtime``, or
    ``None`` if absent, empty, or malformed.
    """

    value = getattr(runner, "inference_runtime", None)
    if not isinstance(value, dict) or not value:
        return None
    runtime: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str) or not item.strip():
            return None
        runtime[key] = item.strip()
    return runtime


def conditioned_cilium_result_payload(result: object) -> dict[str, Any] | None:
    """The sidecar mapping for a conditioned-cascade result, or None for a plain label array."""

    import numpy as np

    from ciliascope.data.labels import label_ids

    if not all(
        hasattr(result, attr)
        for attr in (
            "cilium_instances",
            "parent_assignments",
            "base_coordinates",
            "provenance",
        )
    ):
        return None
    instances = np.asarray(getattr(result, "cilium_instances"))
    parent_assignments = getattr(result, "parent_assignments")
    base_coordinates = getattr(result, "base_coordinates")
    provenance = getattr(result, "provenance")
    return {
        "kind": "conditioned_cilium_result",
        "cilium_ids": list(label_ids(instances)),
        "parent_assignments": {
            int(cilium_id): (None if parent_id is None else int(parent_id))
            for cilium_id, parent_id in dict(parent_assignments).items()
        },
        "base_coordinates": {
            int(cilium_id): [float(coord[0]), float(coord[1])]
            for cilium_id, coord in dict(base_coordinates).items()
        },
        "parent_head_evidence": {
            int(cilium_id): {
                "voted_row": float(evidence.voted_row),
                "voted_col": float(evidence.voted_col),
                "centroid_distance_px": (
                    None
                    if evidence.centroid_distance_px is None
                    else float(evidence.centroid_distance_px)
                ),
                "mean_orphan_probability": float(
                    evidence.mean_orphan_probability
                ),
            }
            for cilium_id, evidence in dict(
                getattr(result, "parent_head_evidence", {})
            ).items()
        },
        "phase_durations_s": {
            str(name): float(seconds)
            for name, seconds in dict(
                getattr(result, "phase_durations_s", {})
            ).items()
        },
        "object_counts": {
            str(name): int(count)
            for name, count in dict(getattr(result, "object_counts", {})).items()
        },
        "nucleus_stray_pieces_dropped": int(
            getattr(result, "nucleus_stray_pieces_dropped", 0)
        ),
        "provenance": {
            "nucleus_model_id": getattr(provenance, "nucleus_model_id", None),
            "nucleus_prior_source_model_id": getattr(
                provenance,
                "nucleus_prior_source_model_id",
                None,
            ),
            "cilium_artifact_fingerprint": getattr(
                provenance,
                "cilium_artifact_fingerprint",
                None,
            ),
            "training_commit": getattr(provenance, "training_commit", None),
            "prior_source": getattr(provenance, "prior_source", None),
        },
    }


def _write_conditioned_nucleus_labels(
    result: object,
    *,
    output_labels: Path,
    pixel_size_um: float,
) -> Path | None:
    if not hasattr(result, "nucleus_instances"):
        return None
    import numpy as np

    from ciliascope.data.label_dtype import ensure_uint16_label_range

    nucleus = ensure_uint16_label_range(
        np.asarray(getattr(result, "nucleus_instances")),
        source="conditioned nucleus inference",
        require_integer_dtype=True,
        reject_negative=True,
    )
    if nucleus.ndim != 2:
        raise ValueError(
            "conditioned nucleus inference returned non-2D labels: "
            f"{nucleus.shape}"
        )
    nucleus_path = output_labels.with_name(CONDITIONED_NUCLEUS_LABELS_FILE_NAME)
    write_ome_tiff(nucleus_path, nucleus, pixel_size_um=pixel_size_um)
    return nucleus_path


def _optional_runner_text(runner: object, attr: str) -> str | None:
    value = getattr(runner, attr, None)
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcceptedChildResult:
    """The parts of a successful child result the parent passes on."""

    labels: np.ndarray
    source_model_id: str
    device_label: str
    warning_messages: tuple[str, ...]
    elapsed_seconds: float
    result_sidecar_path: Path | None


def accept_child_success(
    payload: Mapping[str, Any],
    *,
    child_result_path: Path,
    output_labels_path: Path,
    expected_kind: str,
    expected_runner_id: str,
    expected_shape: tuple[int, ...] | None,
) -> AcceptedChildResult:
    """Validate a child's ``status="succeeded"`` payload and labels OME-TIFF, returning
    ``AcceptedChildResult``.

    Checks ``kind``, ``runner_id``, readable ``uint16`` labels (matching
    ``expected_shape`` when given), non-placeholder ``source_model_id`` and
    ``device_label``, numeric ``elapsed_seconds``, and existing optional
    ``result_sidecar_path`` (resolved relative to ``child_result_path``). Raises
    ``ChildResultRejected`` on the first failure.
    """

    import numpy as np
    import tifffile

    if payload.get("kind") != expected_kind:
        raise ChildResultRejected("supervised child reported an unexpected inference kind")
    if str(payload.get("runner_id")) != expected_runner_id:
        raise ChildResultRejected("supervised child reported an unexpected runner id")
    try:
        labels = np.asarray(tifffile.imread(output_labels_path))
    except Exception as exc:
        raise ChildResultRejected(
            f"supervised child labels output could not be read: {exc}"
        ) from exc
    if expected_shape is not None and labels.shape != expected_shape:
        raise ChildResultRejected(
            "supervised child labels do not match input shape: "
            f"{labels.shape} vs {expected_shape}"
        )
    if labels.dtype != np.uint16:
        raise ChildResultRejected(
            f"supervised child labels were {labels.dtype}, expected uint16"
        )
    warning_messages = _tuple_of_text(payload.get("warning_messages", ()))
    try:
        source_model_id = _runner_provenance_text(payload, "source_model_id")
    except (TypeError, ValueError) as exc:
        raise ChildResultRejected(
            f"supervised child returned invalid source-model provenance: {exc}"
        ) from exc
    try:
        device_label = _runner_provenance_text(payload, "device_label")
    except (TypeError, ValueError) as exc:
        raise ChildResultRejected(
            f"supervised child returned invalid device provenance: {exc}"
        ) from exc
    try:
        elapsed_seconds = float(payload.get("elapsed_seconds", 0.0))
    except (TypeError, ValueError) as exc:
        raise ChildResultRejected(
            f"supervised child returned invalid elapsed_seconds: {exc}"
        ) from exc
    try:
        result_sidecar_path = optional_result_sidecar_path(
            payload,
            child_result_path=child_result_path,
        )
    except ValueError as exc:
        raise ChildResultRejected(
            f"supervised child returned invalid sidecar path: {exc}"
        ) from exc
    return AcceptedChildResult(
        labels=labels,
        source_model_id=source_model_id,
        device_label=device_label,
        warning_messages=warning_messages,
        elapsed_seconds=elapsed_seconds,
        result_sidecar_path=result_sidecar_path,
    )


def optional_result_sidecar_path(
    payload: Mapping[str, Any],
    *,
    child_result_path: Path,
) -> Path | None:
    """The existing sidecar a child result names, resolved against the result's directory."""

    value = payload.get("result_sidecar_path")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("result_sidecar_path must be a non-empty string when present")
    path = Path(value.strip())
    if not path.is_absolute():
        path = child_result_path.parent / path
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    return path


def _tuple_of_text(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        return (str(value),)
    return tuple(str(item) for item in value)


def _runner_provenance_text(payload: Mapping[str, Any], key: str) -> str:
    """Required text that is neither a provenance nor a runner placeholder."""
    from ciliascope.runtime.runner_metadata import is_placeholder_text

    value = require_text(payload.get(key), key).strip()
    if is_placeholder_text(value):
        raise ValueError(f"{key} must not be a placeholder")
    return value


__all__ = [
    "BASE_SIDE_RESULT_SIDECAR_FILE_NAME",
    "CONDITIONED_NUCLEUS_LABELS_FILE_NAME",
    "CONDITIONED_RESULT_SIDECAR_FILE_NAME",
    "AcceptedChildResult",
    "ChildResultRejected",
    "accept_child_success",
    "base_side_result_payload",
    "conditioned_cilium_result_payload",
    "optional_result_sidecar_path",
    "runner_inference_runtime",
    "runner_lineage_fields",
    "write_inference_outputs",
]
