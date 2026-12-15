"""Bug-report bundle: session logs, environment, and recent run records.

The bundle is the archive a user attaches to a bug report. It carries the
plugin's per-session log and the most recent earlier logs, the installed
versions and platform, the install and workspace layout, a parsed summary of
the logs, and the records of the most recent inference and folder
measurement runs the logs name. Images, model weights, measurement tables,
and paths that identify the user's data are left out or redacted, and every
omission is listed in the archive.
"""

from __future__ import annotations

import importlib.metadata
import platform as platform_module
import re
import shlex
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from ciliascope.distribution.diagnostics.session_log_summary import summarize_session_logs
from ciliascope.io.yaml_files import parse_yaml

_ENVIRONMENT_PACKAGES: tuple[str, ...] = (
    "ciliascope",
    "numba",
    "napari",
    "qtpy",
    "numpy",
    "torch",
    "cellpose",
)


def _lookup_distribution_version(name: str) -> str:
    """Return the installed version of ``name`` or a missing-package marker.

    Test seam: bundle assembly monkeypatches this to exercise the
    not-installed path without uninstalling real dependencies.
    """
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "(not installed)"


def _collect_environment_text() -> str:
    """Compose the ``environment.txt`` body for a bug-report bundle.

    Carries the values a bug triager needs to reproduce: plugin and numba
    versions, Python build, OS/arch, and the heavier
    optional dependencies that drive divergent behavior across machines
    (napari, torch, cellpose).
    """
    lines: list[str] = []
    for package in _ENVIRONMENT_PACKAGES:
        lines.append(f"{package}={_lookup_distribution_version(package)}")
    lines.append("")
    lines.append(f"python_version={sys.version.splitlines()[0]}")
    lines.append(f"python_executable={sys.executable}")
    lines.append(f"platform_system={platform_module.system()}")
    lines.append(f"platform_release={platform_module.release()}")
    lines.append(f"platform_machine={platform_module.machine()}")
    lines.append(f"sys_platform={sys.platform}")
    return "\n".join(lines) + "\n"


_NO_SESSION_LOG_NOTE = (
    "The session logger had not opened a file when this bundle was created. "
    "This usually means the plugin was bundled before any dock interaction "
    "triggered logging, or the per-session log file was rotated or removed "
    "before the bundle ran. The environment.txt file still describes the "
    "installation that produced this bundle.\n"
)

_INFERENCE_BUNDLE_MAX_RUNS = 5
_INFERENCE_BUNDLE_MAX_FILE_BYTES = 32 * 1024
_RECENT_SESSION_LOG_MAX_COUNT = 10
_RECENT_SESSION_LOG_MAX_BYTES = 256 * 1024
_INFERENCE_BUNDLE_ALLOWED_RUN_FILES = frozenset(
    {
        "request.yaml",
        "child_result.yaml",
        "parent_result.yaml",
        "summary.yaml",
        "runner_kwargs.yaml",
        "cellpose_stage_status.yaml",
    }
)
# A folder measurement's record names each field that failed and why; its
# manifest names what the run produced. The measurement tables stay out of
# a bug report; the record's per-field object counts travel because a
# measurement that failed on a field is diagnosed from them. The record's
# annotator, source folder paths, and model path are stripped before it is
# written into the bundle.
_MEASUREMENT_BUNDLE_RUN_FILES = frozenset({"batch_run.yaml", "measurement_run.yaml"})
_MEASUREMENT_RECORD_DROPPED_KEYS = frozenset({"annotator", "sources"})
# A long run's record is megabytes and travels cut short, which can lose every
# failed field. Those travel on their own, up to this many.
_FAILED_FIELDS_BUNDLE_MAX = 500
_INFERENCE_BUNDLE_MODEL_WEIGHT_SUFFIXES = (
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
)


def _safe_resolved_path(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _shallow_tree_names(root: Path, *, limit: int = 200) -> list[str]:
    if not root.is_dir():
        return []
    try:
        children = sorted(root.iterdir(), key=lambda child: child.name)
    except OSError as exc:
        return [f"<unreadable: {exc}>"]
    names = [child.name for child in children[:limit]]
    if len(children) > limit:
        names.append(f"<{len(children) - limit} more entries>")
    return names


def _existing_child_names(root: Path, names: set[str] | frozenset[str]) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(name for name in names if (root / name).exists())


def _workspace_root_for_diagnostics(
    install_root: Path,
    explicit_workspace_root: Path | str | None,
    persisted_workspace_root: Path | str | None,
) -> Path:
    if explicit_workspace_root is not None:
        return Path(explicit_workspace_root)
    if persisted_workspace_root is not None:
        return Path(persisted_workspace_root)

    from ciliascope.preferences.workspace_layout import (
        is_install_root,
        preferred_workspace_root,
    )

    install = install_root if is_install_root(install_root) else None
    return preferred_workspace_root(install, Path.home())


def _workspace_metadata_temp_names(workspace_root: Path) -> list[str]:
    if not workspace_root.is_dir():
        return []
    try:
        children = sorted(workspace_root.iterdir(), key=lambda child: child.name)
    except OSError as exc:
        return [f"<unreadable: {exc}>"]
    return sorted(
        child.name
        for child in children
        if ".yaml.tmp-" in child.name
    )


def _set_aside_file_names(workspace_root: Path) -> list[str]:
    """Names of what an earlier release set aside under ``migration-conflicts/``.

    Earlier releases moved working files from the CiliaSCOPE home folder
    into the workspace and, where a name was already taken there, kept the
    incoming file in a dated folder under ``migration-conflicts/``. Nothing
    writes that folder now; it holds the person's files, so the report names
    each dated folder and its direct children.
    """
    conflicts_root = workspace_root / "migration-conflicts"
    if not conflicts_root.is_dir():
        return []
    names: list[str] = []
    try:
        batches = sorted(conflicts_root.iterdir(), key=lambda child: child.name)
    except OSError as exc:
        return [f"<unreadable: {exc}>"]
    for batch in batches:
        names.append(batch.name)
        if not batch.is_dir():
            continue
        try:
            children = sorted(batch.iterdir(), key=lambda child: child.name)
        except OSError:
            continue
        names.extend(f"{batch.name}/{child.name}" for child in children)
    return names


def _preserved_workspace_names(workspace_root: Path) -> dict[str, list[str]]:
    top_level = _shallow_tree_names(workspace_root)
    return {
        "broken": sorted(
            name
            for name in top_level
            if name.startswith(".broken-") or ".broken" in name
        ),
        "corrupt": sorted(
            name
            for name in top_level
            if name.startswith(".corrupt") or ".corrupt" in name
        ),
        "metadata_temporary": _workspace_metadata_temp_names(workspace_root),
        "migration_receipts": _shallow_tree_names(
            workspace_root / "migration-receipts"
        ),
        "migration_conflicts": _set_aside_file_names(workspace_root),
    }


def _layout_diagnostics_payload(
    workspace_root: Path | str | None,
    persisted_workspace_root: Path | str | None,
) -> dict[str, Any]:
    from ciliascope.distribution.update.updater import resolve_install_root
    from ciliascope.preferences.workspace_layout import (
        INSTALL_OWNED_NAMES,
        is_install_root,
    )

    install_root = _safe_resolved_path(resolve_install_root())
    workspace = _workspace_root_for_diagnostics(
        install_root,
        workspace_root,
        persisted_workspace_root,
    )
    classification = (
        "annotator_install_root"
        if is_install_root(install_root)
        else "directory"
        if install_root.exists()
        else "missing"
    )
    return {
        "diagnostic_version": 1,
        "install_root": {
            "path": str(install_root),
            "classification": classification,
            "markers_present": _existing_child_names(install_root, INSTALL_OWNED_NAMES),
            "shallow_tree": _shallow_tree_names(install_root),
        },
        "workspace": {
            "path": str(workspace),
            "ciliascope_home": str(workspace.parent),
            "install_markers_present": _existing_child_names(
                workspace,
                INSTALL_OWNED_NAMES,
            ),
            "shallow_tree": _shallow_tree_names(workspace),
            "preserved_names": _preserved_workspace_names(workspace),
        },
    }


def _collect_layout_diagnostics_text(
    workspace_root: Path | str | None,
    persisted_workspace_root: Path | str | None,
) -> str:
    try:
        payload = _layout_diagnostics_payload(workspace_root, persisted_workspace_root)
    except Exception as exc:
        payload = {
            "diagnostic_version": 1,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return yaml.safe_dump(payload, default_flow_style=False, sort_keys=False)


def _recent_session_log_paths(
    log_path: Path | None,
    log_directory: Path | None,
) -> tuple[Path, ...]:
    if log_directory is None:
        return ()
    try:
        candidates = [p for p in log_directory.glob("*.log") if p.is_file()]
    except OSError:
        return ()
    current_key = str(_safe_resolved_path(log_path)) if log_path is not None else None
    recent: list[Path] = []
    for candidate in candidates:
        candidate_key = str(_safe_resolved_path(candidate))
        if current_key is not None and candidate_key == current_key:
            continue
        recent.append(candidate)
    recent.sort(key=lambda path: _file_mtime_or_zero(path), reverse=True)
    return tuple(recent[:_RECENT_SESSION_LOG_MAX_COUNT])


def _file_mtime_or_zero(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _bounded_recent_session_log_text(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return f"<unreadable session log: {type(exc).__name__}: {exc}>\n"
    if len(data) <= _RECENT_SESSION_LOG_MAX_BYTES:
        return data.decode("utf-8", errors="replace")
    retained = data[-_RECENT_SESSION_LOG_MAX_BYTES:]
    return (
        f"<session log truncated to last {_RECENT_SESSION_LOG_MAX_BYTES} bytes "
        f"from {len(data)} total bytes>\n"
        + retained.decode("utf-8", errors="replace")
    )


def _recent_run_dirs_from_log(
    log_path: Path | None,
    *,
    event: str,
    field: str,
) -> tuple[Path, ...]:
    """Return the run directories named by ``field`` on recent ``event`` lines.

    Newest first, each directory once, at most the bundle's run limit.
    """

    if log_path is None or not log_path.is_file():
        return ()
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    marker = f"{event} "
    run_dirs: list[Path] = []
    seen: set[str] = set()
    for line in reversed(lines):
        index = line.find(marker)
        if index < 0:
            continue
        fields = _parse_log_fields(line[index:])
        raw = fields.get(field)
        if raw in {None, "", "None", "''"}:
            continue
        path = Path(str(raw))
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        run_dirs.append(path)
        if len(run_dirs) >= _INFERENCE_BUNDLE_MAX_RUNS:
            break
    return tuple(run_dirs)


def _recent_run_dirs_from_logs(
    log_paths: Sequence[Path | None],
    *,
    event: str,
    field: str,
) -> tuple[Path, ...]:
    run_dirs: list[Path] = []
    seen: set[str] = set()
    for log_path in log_paths:
        for run_dir in _recent_run_dirs_from_log(log_path, event=event, field=field):
            key = str(run_dir)
            if key in seen:
                continue
            seen.add(key)
            run_dirs.append(run_dir)
            if len(run_dirs) >= _INFERENCE_BUNDLE_MAX_RUNS:
                return tuple(run_dirs)
    return tuple(run_dirs)


def _recent_inference_run_dirs_from_logs(
    log_paths: Sequence[Path | None],
) -> tuple[Path, ...]:
    return _recent_run_dirs_from_logs(
        log_paths, event="run-failure", field="log_directory"
    )


def _recent_measurement_run_dirs_from_logs(
    log_paths: Sequence[Path | None],
) -> tuple[Path, ...]:
    measured = _recent_run_dirs_from_logs(log_paths, event="folder-measure-end", field="run_dir")
    predicted = _recent_run_dirs_from_logs(log_paths, event="folder-predict-end", field="run_dir")
    return tuple(dict.fromkeys((*measured, *predicted)))


def _measurement_run_archive_roots(
    log_paths: Sequence[Path | None],
) -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = []
    used_roots: set[str] = set()
    for run_dir in _recent_measurement_run_dirs_from_logs(log_paths):
        if not run_dir.is_dir():
            continue
        token = _archive_token(run_dir.name)
        root = f"measurement-runs/{token}"
        suffix = 2
        while root in used_roots:
            root = f"measurement-runs/{token}-{suffix}"
            suffix += 1
        used_roots.add(root)
        roots.append((run_dir, root))
    return roots


def _add_measurement_run_diagnostics(
    zf: zipfile.ZipFile,
    *,
    log_paths: Sequence[Path | None],
) -> None:
    for run_dir, root in _measurement_run_archive_roots(log_paths):
        omissions: list[dict[str, object]] = []
        for name in sorted(_MEASUREMENT_BUNDLE_RUN_FILES):
            source = run_dir / name
            if not source.is_file():
                continue
            text = _bounded_diagnostic_file_text(
                source,
                omissions=omissions,
                logical_path=name,
            )
            if name == "batch_run.yaml":
                text = _strip_measurement_record_identity(text, source=source)
            zf.writestr(f"{root}/{name}", text)
        failed_fields = _failed_fields_text(run_dir / "batch_run.yaml")
        if failed_fields is not None:
            zf.writestr(f"{root}/failed_fields.yaml", failed_fields)
        if omissions:
            zf.writestr(
                f"{root}/omissions.yaml",
                yaml.safe_dump(
                    {"run_dir": str(run_dir), "omissions": omissions},
                    default_flow_style=False,
                    sort_keys=False,
                ),
            )


def _failed_fields_text(record_path: Path) -> str | None:
    """Every failed field of a run record, read whole, without image paths."""

    if not record_path.is_file():
        return None
    try:
        loaded = parse_yaml(
            record_path.read_text(encoding="utf-8", errors="replace"),
            source=record_path,
            last_repeated_key_wins=True,
        )
    except (OSError, yaml.YAMLError):
        return None
    fields = loaded.get("fields") if isinstance(loaded, dict) else None
    if not isinstance(fields, list):
        return None
    failed = [
        field for field in fields if isinstance(field, dict) and field.get("status") == "failed"
    ]
    if not failed:
        return None

    def text_of(value: object) -> str | None:
        return None if value is None else _redact_inference_diagnostic_text(str(value))

    return yaml.safe_dump(
        {
            "failed_count": len(failed),
            "failed_fields": [
                {
                    "sample_id": field.get("sample_id"),
                    "error_code": field.get("error_code"),
                    "error_message": text_of(field.get("error_message")),
                    "error_detail": text_of(field.get("error_detail")),
                }
                for field in failed[:_FAILED_FIELDS_BUNDLE_MAX]
            ],
        },
        default_flow_style=False,
        sort_keys=False,
    )


def _strip_measurement_record_identity(text: str, *, source: Path) -> str:
    """Drop who measured and where the images live from a run record's text.

    The record keeps the annotator, every source folder as an absolute path
    with its unclassified files, the model root, and each field's source
    folder. None of that diagnoses a failed field; the field's status, error,
    and counts do. Folder names are kept in place of paths so fields from
    two folders can still be told apart. Failure text is stripped of paths. A
    key written twice is read as its last value, so a hand-edited record is
    still redacted. The whole file is parsed, because ``text`` may have been cut
    to the size limit and a cut record would not parse; the redacted record is
    cut to that limit afterwards. A file that does not parse is written with
    only its paths redacted, so the recipient still sees the bytes.
    """

    try:
        loaded = parse_yaml(
            source.read_text(encoding="utf-8", errors="replace"),
            source=source,
            last_repeated_key_wins=True,
        )
    except (OSError, yaml.YAMLError):
        return _redact_inference_diagnostic_text(text)
    if not isinstance(loaded, dict):
        return _redact_inference_diagnostic_text(text)
    record = {
        key: value for key, value in loaded.items() if key not in _MEASUREMENT_RECORD_DROPPED_KEYS
    }
    for key in ("run_error", "run_error_detail"):
        if record.get(key) is not None:
            record[key] = _redact_inference_diagnostic_text(str(record[key]))
    models = record.get("models")
    if isinstance(models, dict) and models.get("model_root") is not None:
        record["models"] = {**models, "model_root": "<redacted-model-path>"}
    fields = record.get("fields")
    if isinstance(fields, list):
        record["fields"] = [_redacted_field_entry(field) for field in fields]
    redacted = yaml.safe_dump(record, default_flow_style=False, sort_keys=False)
    return redacted[:_INFERENCE_BUNDLE_MAX_FILE_BYTES]


def _redacted_field_entry(field: object) -> object:
    if not isinstance(field, dict):
        return field
    entry = dict(field)
    if entry.get("source_folder") is not None:
        entry["source_folder"] = Path(str(entry["source_folder"])).name
    for key in ("error_message", "error_detail"):
        if entry.get(key) is not None:
            entry[key] = _redact_inference_diagnostic_text(str(entry[key]))
    return entry


def _recorded_terminal_status(run_dir: Path) -> str | None:
    record = run_dir / "batch_run.yaml"
    if not record.is_file():
        return None
    try:
        loaded = parse_yaml(record.read_text(encoding="utf-8", errors="replace"), source=record)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(loaded, dict):
        return None
    status = loaded.get("terminal_status")
    return str(status) if status is not None else None


def _parse_log_fields(message: str) -> dict[str, str]:
    try:
        tokens = shlex.split(message)
    except ValueError:
        return {}
    fields: dict[str, str] = {}
    for token in tokens[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key] = value
    return fields


def _add_inference_run_diagnostics(
    zf: zipfile.ZipFile,
    *,
    log_paths: Sequence[Path | None],
) -> None:
    used_roots: set[str] = set()
    for run_dir in _recent_inference_run_dirs_from_logs(log_paths):
        if not run_dir.is_dir():
            continue
        token = _archive_token(run_dir.name)
        root = f"inference-runs/{token}"
        suffix = 2
        while root in used_roots:
            root = f"inference-runs/{token}-{suffix}"
            suffix += 1
        used_roots.add(root)
        _write_one_inference_run_diagnostics(zf, run_dir=run_dir, archive_root=root)


def _write_one_inference_run_diagnostics(
    zf: zipfile.ZipFile,
    *,
    run_dir: Path,
    archive_root: str,
) -> None:
    omissions: list[dict[str, object]] = []
    for name in sorted(_INFERENCE_BUNDLE_ALLOWED_RUN_FILES):
        source = run_dir / name
        if not source.is_file():
            continue
        zf.writestr(
            f"{archive_root}/{name}",
            _bounded_diagnostic_file_text(
                source,
                omissions=omissions,
                logical_path=name,
            ),
        )

    _record_unbundled_run_artifacts(run_dir, omissions)
    for source_name, archive_name in (
        ("stdout.txt", "worker-stdout.txt"),
        ("stderr.txt", "worker-stderr.txt"),
    ):
        source = _worker_log_path_for_run(run_dir, source_name)
        if source is None:
            continue
        zf.writestr(
            f"{archive_root}/{archive_name}",
            _bounded_diagnostic_file_text(
                source,
                omissions=omissions,
                logical_path=archive_name,
            ),
        )
    # A child that supervises a worker of its own (the nnU-Net predict) logs
    # that worker's run directory underneath this one. Those files are the
    # only record of what the model process printed, so they travel too.
    for nested in _nested_worker_run_dirs(run_dir):
        nested_root = f"{archive_root}/{_archive_token(nested.name)}"
        for name in ("summary.yaml", "stdout.txt", "stderr.txt"):
            source = nested / name
            if not source.is_file():
                continue
            logical_path = f"{nested.name}/{name}"
            zf.writestr(
                f"{nested_root}/{name}",
                _bounded_diagnostic_file_text(
                    source,
                    omissions=omissions,
                    logical_path=logical_path,
                ),
            )

    omissions_payload = {
        "limits": {
            "max_runs": _INFERENCE_BUNDLE_MAX_RUNS,
            "max_file_bytes": _INFERENCE_BUNDLE_MAX_FILE_BYTES,
        },
        "run_dir": str(run_dir),
        "omissions": omissions,
    }
    zf.writestr(
        f"{archive_root}/omissions.yaml",
        yaml.safe_dump(omissions_payload, default_flow_style=False, sort_keys=False),
    )


def _bounded_diagnostic_file_text(
    path: Path,
    *,
    omissions: list[dict[str, object]],
    logical_path: str,
) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        omissions.append(
            {
                "path": logical_path,
                "reason": "unreadable",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return ""
    truncated = len(data) > _INFERENCE_BUNDLE_MAX_FILE_BYTES
    if truncated:
        omissions.append(
            {
                "path": logical_path,
                "reason": "truncated_to_limit",
                "original_size_bytes": len(data),
                "included_size_bytes": _INFERENCE_BUNDLE_MAX_FILE_BYTES,
            }
        )
        data = data[:_INFERENCE_BUNDLE_MAX_FILE_BYTES]
    text = data.decode("utf-8", errors="replace")
    if path.suffix in {".yaml", ".yml"} and not truncated:
        try:
            loaded = parse_yaml(text, source=path)
        except yaml.YAMLError:
            return _redact_inference_diagnostic_text(text)
        sanitized = _sanitize_inference_yaml_payload(loaded, key=None)
        text = yaml.safe_dump(
            sanitized,
            default_flow_style=False,
            sort_keys=False,
        )
    return _redact_inference_diagnostic_text(text)


def _sanitize_inference_yaml_payload(value: object, *, key: str | None) -> object:
    if key == "input_image_paths":
        if isinstance(value, (list, tuple)):
            return ["<redacted-input-image-path>" for _item in value]
        return "<redacted-input-image-path>"
    if key == "output_labels_path":
        return "<redacted-output-labels-path>"
    if isinstance(value, dict):
        return {
            str(child_key): _sanitize_inference_yaml_payload(
                child_value,
                key=str(child_key),
            )
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [
            _sanitize_inference_yaml_payload(item, key=None)
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            _sanitize_inference_yaml_payload(item, key=None)
            for item in value
        ]
    if isinstance(value, str):
        return _redact_inference_diagnostic_text(value)
    return value


# A rooted POSIX, drive-letter or UNC path running to an image extension. Spaces
# are allowed because a real image path has them ("Mobile Documents"), so the
# match is lazy, stopping at the first extension, and never crosses a line or
# quote.
_ROOTED_IMAGE_PATH = re.compile(
    r"(?<![\w.~])(?:[A-Za-z]:[\\/]|\\\\|/)[^\n'\"|]*?"
    r"\.(?:ome\.)?(?:tiff?|nd2|czi|lif|lsm|oib|oif|oir|ims|png|jpe?g)(?!\w)",
    re.IGNORECASE,
)


def _redact_inference_diagnostic_text(text: str) -> str:
    redacted = re.sub(
        r"CILIASCOPE_NUCLEUS_CHECKPOINT_PATH=[^|\s,'\"]+",
        "CILIASCOPE_NUCLEUS_CHECKPOINT_PATH=<redacted-model-path>",
        text,
    )
    redacted = redacted.replace("labels.ome.tif", "<redacted-output-labels-path>")
    redacted = _ROOTED_IMAGE_PATH.sub("<redacted-input-image-path>", redacted)
    redacted = re.sub(
        r"input_image_\d+\.ome\.tif",
        "<redacted-input-image-path>",
        redacted,
    )
    # A folder has no extension to match, and the account name is in its home.
    home = str(Path.home())
    if len(home) > 1:
        redacted = redacted.replace(home, "<redacted-home>")
    return redacted


def _record_unbundled_run_artifacts(
    run_dir: Path,
    omissions: list[dict[str, object]],
) -> None:
    try:
        children = sorted(run_dir.iterdir(), key=lambda child: child.name)
    except OSError as exc:
        omissions.append(
            {
                "path": ".",
                "reason": "unreadable_run_dir",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return
    for child in children:
        if not child.is_file():
            continue
        name = child.name
        if name in _INFERENCE_BUNDLE_ALLOWED_RUN_FILES:
            continue
        reason: str
        if _is_raw_inference_artifact(name):
            reason = "raw_artifact_excluded"
        elif _is_model_weight_artifact(name):
            reason = "model_weight_excluded"
        else:
            reason = "not_allowlisted"
        omissions.append(
            {
                "path": name,
                "reason": reason,
                "size_bytes": _file_size_or_none(child),
            }
        )


def _is_raw_inference_artifact(name: str) -> bool:
    lowered = name.casefold()
    if lowered.startswith("input_image_") and lowered.endswith((".tif", ".tiff")):
        return True
    return lowered in {"labels.ome.tif", "labels.tif", "labels.tiff"}


def _is_model_weight_artifact(name: str) -> bool:
    return name.casefold().endswith(_INFERENCE_BUNDLE_MODEL_WEIGHT_SUFFIXES)


def _file_size_or_none(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _nested_worker_run_dirs(run_dir: Path) -> list[Path]:
    """Run directories a supervised child wrote for workers it launched."""
    try:
        children = sorted(run_dir.iterdir(), key=lambda child: child.name)
    except OSError:
        return []
    return [
        child
        for child in children
        if child.is_dir() and (child / "summary.yaml").is_file()
    ]


def _worker_log_path_for_run(run_dir: Path, name: str) -> Path | None:
    for root in (run_dir.parent, run_dir):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _archive_token(value: str) -> str:
    token = "".join(
        char if char.isalnum() or char in {"-", "_"} else "-"
        for char in value
    ).strip("-_")
    return token[:80] or "run"


def _session_log_summary_records(
    log_path: Path | None,
    recent_logs: Sequence[Path],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    if log_path is not None and log_path.is_file():
        records.append(_session_log_record(log_path, archive_name="session.log"))
    for recent in recent_logs:
        archive_name = f"recent-session-logs/{recent.name}"
        records.append(_session_log_record(recent, archive_name=archive_name))
    return records


def _session_log_record(path: Path, *, archive_name: str) -> dict[str, object]:
    return {
        "archive_name": archive_name,
        "source_name": path.name,
        "size_bytes": _file_size_or_none(path),
    }


def _report_summary_payload(
    log_path: Path | None,
    recent_logs: Sequence[Path],
) -> dict[str, object]:
    concrete_logs = tuple(
        path for path in (log_path, *recent_logs) if path is not None and path.is_file()
    )
    summary = summarize_session_logs(concrete_logs)
    summary["included_session_logs"] = _session_log_summary_records(
        log_path,
        recent_logs,
    )
    summary["included_inference_runs"] = _included_inference_run_summaries(
        concrete_logs,
    )
    summary["included_measurement_runs"] = _included_measurement_run_summaries(
        concrete_logs,
    )
    return summary


def _included_measurement_run_summaries(
    log_paths: Sequence[Path | None],
) -> list[dict[str, object]]:
    return [
        {
            "archive_name": root,
            "source_name": run_dir.name,
            "terminal_status": _recorded_terminal_status(run_dir),
            "included_files": _existing_child_names(
                run_dir,
                _MEASUREMENT_BUNDLE_RUN_FILES,
            ),
        }
        for run_dir, root in _measurement_run_archive_roots(log_paths)
    ]


def _included_inference_run_summaries(
    log_paths: Sequence[Path | None],
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    used_roots: set[str] = set()
    for run_dir in _recent_inference_run_dirs_from_logs(log_paths):
        if not run_dir.is_dir():
            continue
        token = _archive_token(run_dir.name)
        root = f"inference-runs/{token}"
        suffix = 2
        while root in used_roots:
            root = f"inference-runs/{token}-{suffix}"
            suffix += 1
        used_roots.add(root)
        entries.append(
            {
                "archive_name": root,
                "source_name": run_dir.name,
                "included_files": _existing_child_names(
                    run_dir,
                    _INFERENCE_BUNDLE_ALLOWED_RUN_FILES,
                ),
            }
        )
    return entries


def write_bug_report_bundle(
    target: Path,
    *,
    session_log: Path | None,
    session_log_directory: Path | None,
    workspace_root: Path | str | None = None,
    persisted_workspace_root: Path | str | None = None,
    dock_geometry: Callable[[], dict[str, Any]] | None = None,
) -> Path:
    """Write a zip with the current session log and environment info.

    Bug reports become tractable when the recipient has the per-session
    log file the plugin already writes plus a snapshot of the
    installation that produced it. Bundles overwrite ``target`` so a user
    who clicks twice does not end up with stale archives. When
    ``session_log`` is None or missing the bundle still writes,
    substituting ``no-session-log.txt`` for ``session.log`` so the
    recipient can tell the absence apart from a truncated archive. The
    other ``*.log`` files in ``session_log_directory`` travel as recent
    session logs, newest first and bounded in count and size.

    The workspace described in the layout diagnostics is ``workspace_root``
    when given, else ``persisted_workspace_root`` (the root saved in the
    user's preferences), else this installation's default workspace.

    ``dock_geometry`` reads the dock as the user sees it -- its width, the
    surface showing, the controls visible on it -- and is written as
    ``dock-geometry.yaml``. A report that says "the button is missing" is
    only answerable when the bundle records what was on screen.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    log_path = session_log
    recent_logs = _recent_session_log_paths(log_path, session_log_directory)
    env_text = _collect_environment_text()
    layout_text = _collect_layout_diagnostics_text(workspace_root, persisted_workspace_root)
    geometry_text = _collect_dock_geometry_text(dock_geometry)
    summary_text = yaml.safe_dump(
        _report_summary_payload(log_path, recent_logs),
        default_flow_style=False,
        sort_keys=False,
    )

    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if log_path is not None and log_path.exists():
            zf.write(log_path, arcname="session.log")
        else:
            zf.writestr("no-session-log.txt", _NO_SESSION_LOG_NOTE)
        for recent in recent_logs:
            zf.writestr(
                f"recent-session-logs/{recent.name}",
                _bounded_recent_session_log_text(recent),
            )
        zf.writestr("environment.txt", env_text)
        zf.writestr("layout-diagnostics.yaml", layout_text)
        zf.writestr("report-summary.yaml", summary_text)
        if geometry_text is not None:
            zf.writestr("dock-geometry.yaml", geometry_text)
        _add_inference_run_diagnostics(zf, log_paths=(log_path, *recent_logs))
        _add_measurement_run_diagnostics(zf, log_paths=(log_path, *recent_logs))
    return target


def _collect_dock_geometry_text(
    dock_geometry: Callable[[], dict[str, Any]] | None,
) -> str | None:
    if dock_geometry is None:
        return None
    try:
        payload = dict(dock_geometry())
    except Exception as exc:
        payload = {"error": f"{type(exc).__name__}: {exc}"}
    return yaml.safe_dump(payload, default_flow_style=False, sort_keys=False)
