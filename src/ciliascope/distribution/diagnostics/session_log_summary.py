"""Parse session logs into a compact bug-report summary."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class LogRecord:
    path: Path
    line_number: int
    timestamp: str
    elapsed_seconds: float | None
    level: str
    component: str
    message: str


_LOG_LINE_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z)\s+"
    r"RSS=(?P<rss>\S+)\s+"
    r"(?:(?:elapsed|ELAPSED)=(?P<elapsed>[0-9]+(?:\.[0-9]+)?)s?\s+)?"
    r"(?P<level>[A-Z]+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?P<message>.*)$"
)
_SLOW_OPERATION_THRESHOLD_SECONDS = 5.0
_EXAMPLE_LIMIT = 3


def parse_session_log(path: Path) -> tuple[list[LogRecord], list[str]]:
    """Parse one session log without failing the caller on malformed lines."""

    records: list[LogRecord] = []
    warnings: list[str] = []
    first_timestamp: datetime | None = None
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [], [f"{Path(path).name}: unreadable log: {type(exc).__name__}: {exc}"]

    for line_number, line in enumerate(lines, start=1):
        match = _LOG_LINE_RE.match(line)
        if match is None:
            # A traceback (or any other multi-line message) is one record
            # whose later lines carry no timestamp. They belong to the record
            # that opened them; only a line before any record is an orphan.
            if not line.strip():
                continue
            if records:
                previous = records[-1]
                records[-1] = LogRecord(
                    path=previous.path,
                    line_number=previous.line_number,
                    timestamp=previous.timestamp,
                    elapsed_seconds=previous.elapsed_seconds,
                    level=previous.level,
                    component=previous.component,
                    message=f"{previous.message}\n{line}",
                )
                continue
            warnings.append(
                f"{Path(path).name}:{line_number}: orphan continuation: "
                f"{_compact_example(line)}"
            )
            continue

        timestamp = match.group("timestamp")
        parsed_timestamp = _parse_timestamp(timestamp)
        if first_timestamp is None and parsed_timestamp is not None:
            first_timestamp = parsed_timestamp
        raw_elapsed = match.group("elapsed")
        elapsed_seconds: float | None
        if raw_elapsed is not None:
            elapsed_seconds = _to_float(raw_elapsed)
        elif parsed_timestamp is not None and first_timestamp is not None:
            elapsed_seconds = (parsed_timestamp - first_timestamp).total_seconds()
        else:
            elapsed_seconds = None
        records.append(
            LogRecord(
                path=Path(path),
                line_number=line_number,
                timestamp=timestamp,
                elapsed_seconds=elapsed_seconds,
                level=match.group("level"),
                component=match.group("component"),
                message=match.group("message"),
            )
        )
    return records, warnings


def summarize_session_logs(paths: Iterable[Path]) -> dict[str, object]:
    """Return a YAML-ready diagnostic summary for session log paths."""

    all_records: list[LogRecord] = []
    parse_warnings: list[str] = []
    for path in paths:
        records, warnings = parse_session_log(Path(path))
        all_records.extend(records)
        parse_warnings.extend(warnings)

    records_by_time = sorted(
        all_records,
        key=lambda record: (_timestamp_sort_key(record.timestamp), record.path.name),
    )
    return {
        "summary_version": 4,
        "log_files": _log_file_summary(all_records),
        "error_groups": _error_group_summaries(records_by_time),
        "run_failures": _run_failure_summaries(records_by_time),
        "measurement_failures": _measurement_failure_summaries(records_by_time),
        "folder_run_stops": _folder_run_stop_summaries(records_by_time),
        "slow_operations": _slow_operation_summaries(records_by_time),
        "warning_groups": _warning_group_summaries(records_by_time),
        "update_events": _update_event_summaries(records_by_time),
        "parse_warnings": parse_warnings,
    }


def _log_file_summary(records: list[LogRecord]) -> dict[str, object]:
    files = sorted({record.path.name for record in records})
    timestamps = [
        record.timestamp for record in records if _parse_timestamp(record.timestamp)
    ]
    return {
        "count": len(files),
        "files": files,
        "earliest_timestamp": min(timestamps) if timestamps else None,
        "latest_timestamp": max(timestamps) if timestamps else None,
    }


def _run_failure_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    begins: list[tuple[LogRecord, dict[str, str]]] = []
    failures: list[dict[str, object]] = []
    for record in records:
        event, fields = _event_and_fields(record.message)
        if event == "run-begin":
            begins.append((record, fields))
            continue
        if event != "run-failure":
            continue
        begin = _matching_run_begin(record, fields, begins)
        begin_record: LogRecord | None = begin[0] if begin is not None else None
        begin_fields: dict[str, str] = begin[1] if begin is not None else {}
        merged_fields = {**begin_fields, **fields}
        elapsed = _failure_elapsed_seconds(
            failure_record=record,
            failure_fields=fields,
            begin_record=begin_record,
        )
        log_directory = fields.get("log_directory")
        failure = {
            "source": _source_ref(record),
            "target": fields.get("target") or begin_fields.get("target"),
            "workflow": _workflow_for_fields(merged_fields),
            "runner_id": merged_fields.get("runner_id"),
            "profile_id": merged_fields.get("profile_id"),
            "device": merged_fields.get("device"),
            "merge_policy": merged_fields.get("merge_policy"),
            "failure_kind": fields.get("failure_kind"),
            "error": fields.get("message") or _message_without_event(record.message),
            "elapsed_seconds_approx": elapsed,
            "matched_begin": _source_ref(begin_record) if begin_record else None,
        }
        if log_directory:
            failure["log_directory_name"] = Path(log_directory).name
        failures.append(failure)
    return failures


def _folder_run_stop_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    """List every folder run that ended early, with the exception that ended it.

    A stop is logged at info with its traceback as continuation lines, so it
    never reaches the error groups.
    """

    stops: list[dict[str, object]] = []
    for record in records:
        first_line, _, traceback = record.message.partition("\n")
        if first_line.strip() != "folder run stopped":
            continue
        stops.append(
            {
                "source": _source_ref(record),
                "timestamp": record.timestamp,
                "error": traceback.rstrip().rpartition("\n")[2] or None,
            }
        )
    return stops


def _measurement_failure_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    """List every field a folder measurement could not measure, with its run.

    A folder measure logs one ``folder-measure-field-failed`` line per field
    and one ``folder-measure-end`` line that names the run directory and
    how the run settled. The end line belongs to the failures logged since
    the previous end line; a run that never reached its end line leaves
    its failures without a run directory.
    """

    failures: list[dict[str, object]] = []
    pending: list[dict[str, object]] = []
    for record in records:
        event, fields = _event_and_fields(record.message)
        if event == "folder-measure-field-failed":
            pending.append(
                {
                    "source": _source_ref(record),
                    "sample_id": fields.get("sample_id"),
                    "error_code": _none_if_absent(fields.get("error_code")),
                    "message": _none_if_absent(fields.get("message")),
                    "run_dir": None,
                    "terminal_status": None,
                }
            )
            continue
        if event != "folder-measure-end":
            continue
        for failure in pending:
            failure["run_dir"] = _none_if_absent(fields.get("run_dir"))
            failure["terminal_status"] = fields.get("terminal_status")
        failures.extend(pending)
        pending = []
    failures.extend(pending)
    return failures


def _none_if_absent(value: str | None) -> str | None:
    # The log writes an absent value as the literal ``None``.
    if value is None or value == "None":
        return None
    return value


def _matching_run_begin(
    failure_record: LogRecord,
    failure_fields: dict[str, str],
    begins: list[tuple[LogRecord, dict[str, str]]],
) -> tuple[LogRecord, dict[str, str]] | None:
    for begin_record, begin_fields in reversed(begins):
        if _timestamp_sort_key(begin_record.timestamp) > _timestamp_sort_key(
            failure_record.timestamp
        ):
            continue
        if begin_record.path != failure_record.path:
            continue
        if not _compatible_field("target", failure_fields, begin_fields):
            continue
        if not _compatible_field("sample_id", failure_fields, begin_fields):
            continue
        if not _compatible_field("runner_id", failure_fields, begin_fields):
            continue
        if not _compatible_field("profile_id", failure_fields, begin_fields):
            continue
        return begin_record, begin_fields
    return None


def _compatible_field(
    key: str,
    left: dict[str, str],
    right: dict[str, str],
) -> bool:
    if key not in left or key not in right:
        return True
    return left[key] == right[key]


def _failure_elapsed_seconds(
    *,
    failure_record: LogRecord,
    failure_fields: dict[str, str],
    begin_record: LogRecord | None,
) -> float | None:
    for key in ("elapsed_s", "elapsed_seconds"):
        value = _to_float(failure_fields.get(key))
        if value is not None:
            return value
    if begin_record is None:
        return None
    begin_timestamp = _parse_timestamp(begin_record.timestamp)
    failure_timestamp = _parse_timestamp(failure_record.timestamp)
    if begin_timestamp is None or failure_timestamp is None:
        return None
    return (failure_timestamp - begin_timestamp).total_seconds()


def _workflow_for_fields(fields: dict[str, str]) -> str | None:
    explicit = fields.get("workflow")
    if explicit:
        return explicit
    runner_id = fields.get("runner_id")
    if runner_id and runner_id.startswith("conditioned-cilium"):
        return "conditioned-cilium"
    target = fields.get("target")
    if target:
        return target
    return runner_id


def _slow_operation_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    slow: list[dict[str, object]] = []
    begins: dict[tuple[Path, str], LogRecord] = {}
    previous_phase_by_path: dict[Path, LogRecord] = {}
    seen_phase_edges: set[tuple[str, str, int, int]] = set()

    for record in records:
        span = _operation_span_marker(record.message)
        if span is not None:
            operation, marker = span
            key = (record.path, operation)
            if marker == "begin":
                begins[key] = record
            elif marker == "end" and key in begins:
                begin_record = begins.pop(key)
                _append_slow_if_needed(
                    slow,
                    operation=operation,
                    start=begin_record,
                    end=record,
                )

        end_label = _phase_label(record.message)
        previous_phase = previous_phase_by_path.get(record.path)
        if end_label is not None:
            if previous_phase is not None:
                start_label = _phase_label(previous_phase.message)
                if start_label is None:
                    continue
                edge_key = (
                    previous_phase.path.name,
                    f"{start_label}->{end_label}",
                    previous_phase.line_number,
                    record.line_number,
                )
                if edge_key not in seen_phase_edges:
                    seen_phase_edges.add(edge_key)
                    _append_slow_if_needed(
                        slow,
                        operation=f"{start_label} -> {end_label}",
                        start=previous_phase,
                        end=record,
                    )
            previous_phase_by_path[record.path] = record

    slow.sort(
        key=lambda entry: float(entry.get("elapsed_seconds_approx") or 0.0),
        reverse=True,
    )
    return slow


def _append_slow_if_needed(
    slow: list[dict[str, object]],
    *,
    operation: str,
    start: LogRecord,
    end: LogRecord,
) -> None:
    elapsed = _elapsed_between(start, end)
    if elapsed is None or elapsed < _SLOW_OPERATION_THRESHOLD_SECONDS:
        return
    slow.append(
        {
            "operation": operation,
            "elapsed_seconds_approx": elapsed,
            "source": f"{start.path.name}:{start.line_number}-{end.line_number}",
        }
    )


def _operation_span_marker(message: str) -> tuple[str, str] | None:
    tokens = message.split()
    if len(tokens) < 2:
        return None
    if tokens[1] in {"begin", "end"}:
        return tokens[0], tokens[1]
    if tokens[-1] in {"begin", "end"} and tokens[0] in {
        "sample-load-layers",
        "layer-inventory",
    }:
        fields = _parse_fields_from_tokens(tokens[1:-1])
        context = fields.get("context")
        operation = tokens[0] if context is None else f"{tokens[0]} context={context}"
        return operation, tokens[-1]
    return None


def _phase_label(message: str) -> str | None:
    event, fields = _event_and_fields(message)
    if event in {"dock-construction", "sample-load"}:
        tokens = message.split()
        if len(tokens) >= 3 and tokens[1] in {"before", "after"}:
            return f"{event} {tokens[1]} {tokens[2]}"
        if len(tokens) >= 2:
            return f"{event} {tokens[1]}"
    if event == "sample-load-semantic":
        stage = fields.get("stage")
        return f"{event} stage={stage}" if stage else event
    if event == "sample-load-phase":
        tokens = message.split()
        if len(tokens) >= 3:
            return f"{event} {tokens[1]} {tokens[2]}"
    if event == "sample-load-layers":
        context = fields.get("context")
        return f"{event} context={context}" if context else event
    return None


_TRACEBACK_FRAME_RE = re.compile(
    r'''^\s*File ["']?(?P<file>[^"',]+)["']?, line (?P<line>\d+), in (?P<function>\S+)'''
)


def _error_group_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    """Group every ERROR record by the exception it ended in.

    The first line of the message is the action that failed, in the words
    the user saw; the last line of an attached traceback is the exception
    with its text. Numbers and quoted values are normalized in the grouping
    key so one failure repeated across many objects or files counts as one
    kind of failure, while the first example keeps its exact text.
    """

    groups: dict[tuple[str, str | None], dict[str, object]] = {}
    for record in records:
        if record.level not in {"ERROR", "CRITICAL"}:
            continue
        lines = record.message.splitlines() or [""]
        action = lines[0].strip()
        exception: str | None = None
        raised_at: str | None = None
        if len(lines) > 1 and lines[1].startswith("Traceback"):
            exception = lines[-1].strip()
            for line in reversed(lines[1:-1]):
                frame = _TRACEBACK_FRAME_RE.match(line)
                if frame is not None:
                    raised_at = (
                        f"{Path(frame.group('file')).name}:{frame.group('line')} "
                        f"in {frame.group('function')}"
                    )
                    break
        signature = (
            _error_signature(action),
            None if exception is None else _error_signature(exception),
        )
        group = groups.setdefault(
            signature,
            {
                "exception": signature[1],
                "action": action,
                "raised_at": raised_at,
                "count": 0,
                "first_seen": record.timestamp,
                "last_seen": record.timestamp,
                "example": exception if exception is not None else action,
                "sources": [],
            },
        )
        group["count"] = int(group["count"]) + 1
        group["last_seen"] = record.timestamp
        sources = group["sources"]
        if isinstance(sources, list) and len(sources) < _EXAMPLE_LIMIT:
            sources.append(_source_ref(record))
    return sorted(
        groups.values(),
        key=lambda entry: (-int(entry["count"]), str(entry["first_seen"])),
    )


def _warning_group_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    groups: dict[str, dict[str, object]] = {}
    for record in records:
        if record.level != "WARNING":
            continue
        signature = _warning_signature(record.message)
        group = groups.setdefault(
            signature,
            {"signature": signature, "count": 0, "examples": [], "sources": []},
        )
        group["count"] = int(group["count"]) + 1
        examples = group["examples"]
        if isinstance(examples, list) and len(examples) < _EXAMPLE_LIMIT:
            examples.append(_compact_example(record.message))
        sources = group["sources"]
        if isinstance(sources, list) and len(sources) < _EXAMPLE_LIMIT:
            sources.append(_source_ref(record))
    return sorted(
        groups.values(),
        key=lambda entry: (-int(entry["count"]), str(entry["signature"])),
    )


def _error_signature(message: str) -> str:
    """The grouping key for an error line: values normalized, text kept long
    enough that two exceptions differing only past a warning's short limit
    still count separately."""

    message = re.sub(r"'[^']*'", "'<value>'", message)
    message = re.sub(r"\b0x[0-9a-fA-F]+\b", "<hex>", message)
    message = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", message)
    # A list of per-object items ("<number>:unreviewed, <number>:unreviewed,
    # ...") is the same failure whatever its length.
    message = re.sub(r"(?P<item>[^,;:]+:[^,;]+)(?:, (?P=item))+", r"\g<item>", message)
    return _compact_example(message, limit=240)


def _warning_signature(message: str) -> str:
    # A warning logged with its traceback groups by its first line; the
    # frames below it vary with the call site and would split one warning
    # into as many groups as places it was raised from.
    message = message.splitlines()[0] if message else ""
    if "InteractionController re-pinned active layer" in message:
        return "interaction-controller re-pinned active layer"
    if "Window.qt_viewer" in message:
        return "napari Window.qt_viewer deprecation"
    message = re.sub(r"'[^']*'", "'<value>'", message)
    message = re.sub(r"\b0x[0-9a-fA-F]+\b", "<hex>", message)
    message = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", message)
    return _compact_example(message, limit=120)


def _update_event_summaries(records: list[LogRecord]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for record in records:
        event, fields = _event_and_fields(record.message)
        if event == "update-banner":
            entry: dict[str, object] = {
                "source": _source_ref(record),
                "state": fields.get("state"),
                "action": fields.get("action"),
                "current_version": fields.get("current_version"),
                "latest_version": fields.get("latest_version"),
            }
            if fields.get("reason") is not None:
                entry["reason"] = fields["reason"]
            if fields.get("target") is not None:
                entry["target"] = fields["target"]
            events.append({key: value for key, value in entry.items() if value is not None})
            continue
        marker = "annotator update:"
        if marker in record.message:
            _before, _sep, reason = record.message.partition(marker)
            events.append(
                {
                    "source": _source_ref(record),
                    "state": "unavailable",
                    "reason": reason.strip(),
                }
            )
    return events


def _event_and_fields(message: str) -> tuple[str | None, dict[str, str]]:
    # An event and its key=value fields live on the record's first line; any
    # attached continuation (a traceback) is not part of the field list.
    first_line = message.splitlines()[0] if message else ""
    try:
        tokens = shlex.split(first_line)
    except ValueError:
        tokens = first_line.split()
    if not tokens:
        return None, {}
    return tokens[0], _parse_fields_from_tokens(tokens[1:])


def _parse_fields_from_tokens(tokens: Iterable[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key] = value
    return fields


def _message_without_event(message: str) -> str:
    _event, _sep, rest = message.partition(" ")
    return rest.strip() or message


def _elapsed_between(start: LogRecord, end: LogRecord) -> float | None:
    start_timestamp = _parse_timestamp(start.timestamp)
    end_timestamp = _parse_timestamp(end.timestamp)
    if start_timestamp is None or end_timestamp is None:
        return None
    return (end_timestamp - start_timestamp).total_seconds()


def _parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def _timestamp_sort_key(value: str) -> datetime:
    return _parse_timestamp(value) or datetime.min.replace(tzinfo=UTC)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _source_ref(record: LogRecord | None) -> str | None:
    if record is None:
        return None
    return f"{record.path.name}:{record.line_number}"


def _compact_example(value: str, *, limit: int = 240) -> str:
    compact = " ".join(str(value).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


__all__ = ["LogRecord", "parse_session_log", "summarize_session_logs"]
