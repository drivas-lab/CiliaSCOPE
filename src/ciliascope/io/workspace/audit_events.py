"""Workspace-level audit-event log for annotator lifecycle transitions.

Events are appended to ``<workspace_root>/audit-events.yaml`` as a YAML
sequence of mappings, the whole log rewritten atomically on each append. The
log records preference-reset events, pre-Finalize snapshots, Unfinalize
transitions, and annotated-data exports.

No field holds a placeholder string: a field that cannot be populated with
real data is omitted or written as ``None``.

If the existing log cannot be parsed or is not a YAML sequence, its content
is copied to ``audit-events.yaml.corrupt`` and the log restarts with the new
entry; every recorder below does this.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ciliascope.io.atomic import atomic_write_text
from ciliascope.io.yaml_files import read_yaml_document

AUDIT_EVENTS_FILENAME = "audit-events.yaml"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_events_or_recover(log_path: Path) -> list[Any]:
    if not log_path.exists():
        return []
    try:
        parsed = read_yaml_document(log_path)
    except Exception:
        _preserve_corrupt_log(log_path)
        return []
    if isinstance(parsed, list):
        return list(parsed)
    if parsed is None:
        return []
    _preserve_corrupt_log(log_path)
    return []


def _preserve_corrupt_log(log_path: Path) -> None:
    corrupt_path = log_path.with_suffix(".yaml.corrupt")
    try:
        shutil.copy2(str(log_path), str(corrupt_path))
    except OSError:
        pass


def _write_events_atomic(log_path: Path, events: list[Any]) -> None:
    text = yaml.safe_dump(events, default_flow_style=False, sort_keys=False)
    atomic_write_text(log_path, text)


def _append_event(workspace_root: Path | str, event_dict: dict[str, Any]) -> None:
    workspace_root = Path(workspace_root)
    workspace_root.mkdir(parents=True, exist_ok=True)
    log_path = workspace_root / AUDIT_EVENTS_FILENAME
    events = _read_events_or_recover(log_path)
    events.append(event_dict)
    _write_events_atomic(log_path, events)


def record_event(workspace_root: Path | str, event_dict: dict[str, Any]) -> None:
    """Append ``event_dict`` to ``<workspace_root>/audit-events.yaml``.

    Parameters
    ----------
    workspace_root : Path | str
        The working folder; created when missing.
    event_dict : dict[str, Any]
        The event. When it has no ``when_utc`` key, a copy with the current
        UTC time (``YYYY-MM-DDTHH:MM:SSZ``) under that key is recorded; the
        caller's mapping is not changed.
    """
    if "when_utc" not in event_dict:
        event_dict = dict(event_dict)
        event_dict["when_utc"] = _utc_now_z()
    _append_event(workspace_root, event_dict)


def record_pre_finalize_snapshot(
    workspace_root: Path,
    *,
    sample_id: str,
    snapshot_path: Path,
    saved_at: str,
) -> None:
    """Record that a pre-Finalize working-annotation snapshot was written.

    Parameters
    ----------
    workspace_root : Path
        The working folder.
    sample_id : str
        The sample the snapshot is of.
    snapshot_path : Path
        Where the snapshot was written; recorded as a string.
    saved_at : str
        The snapshot's own save time, recorded as given.
    """
    _append_event(
        workspace_root,
        {
            "event": "pre_finalize_snapshot",
            "recorded_at": _utc_now_iso(),
            "sample_id": sample_id,
            "snapshot_path": str(snapshot_path),
            "saved_at": saved_at,
        },
    )


def record_unfinalize(
    workspace_root: Path,
    *,
    sample_id: str,
    finalize_utc: str,
    unfinalize_utc: str,
    had_been_exported: bool,
    batch_id: str | None = None,
    slide_id: str | None = None,
) -> None:
    """Record that a sample was returned to editable mode.

    Parameters
    ----------
    workspace_root : Path
        The working folder.
    sample_id : str
        The sample returned to editable mode.
    finalize_utc, unfinalize_utc : str
        When it was finalized and when unfinalized, recorded as given.
    had_been_exported : bool
        Recorded as given.
    batch_id : str | None
        Recorded when given.
    slide_id : str | None
        The slide directory the archived package lived under
        (``<workspace>/packages/<slide_id>/<sample_id>/`` before the package
        was moved into the unfinalized archive). Recorded when given, so a
        reader can recompose the path the package occupied.
    """
    payload = {
        "event": "unfinalize",
        "recorded_at": _utc_now_iso(),
        "sample_id": sample_id,
        "finalize_utc": finalize_utc,
        "unfinalize_utc": unfinalize_utc,
        "had_been_exported": had_been_exported,
    }
    if slide_id is not None:
        payload["slide_id"] = slide_id
    if batch_id is not None:
        payload["batch_id"] = batch_id
    _append_event(workspace_root, payload)


def record_export(
    workspace_root: Path,
    *,
    sample_ids: list[str],
    output_path: Path,
    n_samples: int,
    size_bytes: int,
    included_all: bool,
    batch_id: str | None = None,
    filters: dict[str, str] | None = None,
    slide_ids: list[str | None] | None = None,
) -> None:
    """Record that an annotation transport ZIP was produced.

    Parameters
    ----------
    workspace_root : Path
        The working folder.
    sample_ids : list[str]
        The exported samples.
    output_path : Path
        The ZIP written; recorded as a string.
    n_samples : int
        Number of samples exported, recorded as given.
    size_bytes : int
        Size of the ZIP in bytes, recorded as given.
    included_all : bool
        Recorded as given.
    batch_id : str | None
        Recorded when given.
    filters : dict[str, str] | None
        Recorded when given and not empty.
    slide_ids : list[str | None] | None
        Parallel to ``sample_ids``: the slide directory each exported package
        lived under (``<workspace>/packages/<slide_id>/<sample_id>/``).
        Entries may be ``None`` for samples that have no recorded slide id,
        so partially populated batches do not introduce placeholder strings.

    Raises
    ------
    ValueError
        When ``slide_ids`` is given and its length differs from that of
        ``sample_ids``; nothing is recorded.
    """
    payload = {
        "event": "export",
        "recorded_at": _utc_now_iso(),
        "sample_ids": list(sample_ids),
        "output_path": str(output_path),
        "n_samples": n_samples,
        "size_bytes": size_bytes,
        "included_all": included_all,
    }
    if slide_ids is not None:
        if len(slide_ids) != len(sample_ids):
            raise ValueError(
                "slide_ids must be the same length as sample_ids, "
                f"got {len(slide_ids)} and {len(sample_ids)}"
            )
        payload["slide_ids"] = list(slide_ids)
    if batch_id is not None:
        payload["batch_id"] = batch_id
    if filters:
        payload["filters"] = dict(filters)
    _append_event(workspace_root, payload)


__all__ = [
    "AUDIT_EVENTS_FILENAME",
    "record_event",
    "record_pre_finalize_snapshot",
    "record_unfinalize",
    "record_export",
]
