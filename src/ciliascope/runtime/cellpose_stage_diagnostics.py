"""Durable stage diagnostics for Cellpose-SAM inference requests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ciliascope.io.yaml_files import read_yaml, write_yaml

CELLPOSE_STAGE_STATUS_FILE_NAME = "cellpose_stage_status.yaml"
CELLPOSE_STAGE_STATUS_PATH_ENV_VAR = "CILIASCOPE_CELLPOSE_STAGE_STATUS_PATH"
CELLPOSE_SAM_CPSAM_RUNNER_ID = "cellpose-sam-cpsam"


def cellpose_stage_status_path_from_env(
    environ: dict[str, str] | None = None,
) -> Path | None:
    """Return the configured stage-status path, if this process has one."""

    env = os.environ if environ is None else environ
    raw = env.get(CELLPOSE_STAGE_STATUS_PATH_ENV_VAR, "").strip()
    if not raw:
        return None
    return Path(raw)


def record_cellpose_stage(
    stage: str,
    *,
    detail: dict[str, Any] | None = None,
) -> None:
    """Append one Cellpose-SAM stage event to the configured YAML file.

    The diagnostics are advisory: inference must not fail because a temp
    directory vanished or a stage-status write hit a transient filesystem
    error. Parent-owned timeout summaries still report a missing stage file.
    """

    path = cellpose_stage_status_path_from_env()
    if path is None:
        return
    stage_text = str(stage).strip()
    if not stage_text:
        return
    try:
        payload: dict[str, Any]
        if path.exists():
            loaded = read_yaml(path)
            payload = loaded if isinstance(loaded, dict) else {}
        else:
            payload = {}
        events = payload.get("events")
        if not isinstance(events, list):
            events = []
        event: dict[str, Any] = {
            "index": len(events),
            "stage": stage_text,
        }
        if detail:
            event["detail"] = _bounded_mapping(detail)
        events.append(event)
        payload = {
            "kind": "cellpose_sam_stage_status",
            "latest_stage": stage_text,
            "event_count": len(events),
            "events": events,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(path, payload)
    except Exception:
        return


def runner_uses_cellpose_stage_status(runner_id: str | None) -> bool:
    """True for runners whose timeout diagnostics need Cellpose stage status."""

    return str(runner_id or "").strip() == CELLPOSE_SAM_CPSAM_RUNNER_ID


def _bounded_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    bounded: dict[str, Any] = {}
    for key, value in mapping.items():
        key_text = str(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            bounded[key_text] = value
        elif isinstance(value, Path):
            bounded[key_text] = str(value)
        elif isinstance(value, dict):
            bounded[key_text] = _bounded_mapping(value)
        elif isinstance(value, (list, tuple)):
            bounded[key_text] = [
                item
                if isinstance(item, (str, int, float, bool)) or item is None
                else str(item)
                for item in value[:20]
            ]
        else:
            bounded[key_text] = str(value)
    return bounded


__all__ = [
    "CELLPOSE_SAM_CPSAM_RUNNER_ID",
    "CELLPOSE_STAGE_STATUS_FILE_NAME",
    "CELLPOSE_STAGE_STATUS_PATH_ENV_VAR",
    "cellpose_stage_status_path_from_env",
    "record_cellpose_stage",
    "runner_uses_cellpose_stage_status",
]
