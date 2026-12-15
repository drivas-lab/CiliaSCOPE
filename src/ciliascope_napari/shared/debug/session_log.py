"""Per-session operational log for the napari plugin.

One file per plugin launch, written to a platform-appropriate
application-data directory. Every line carries a UTC timestamp and a
resident-set-size reading taken at emission, so RSS deltas can be
attributed to the click, sample-load, or exception that produced the
preceding line. The file is the evidence a user attaches to a bug
report, and without it a memory leak cannot be attributed to any action.

Tests override the output directory with ``CILIASCOPE_SESSION_LOG_DIR``.
There is no level override: one level, everything goes, and rotation is one
file per launch that the user can delete.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
import traceback
import weakref
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from ciliascope.distribution.diagnostics.bug_report import write_bug_report_bundle

try:
    from qtpy.QtCore import QCoreApplication, QEvent, QObject
except ModuleNotFoundError:
    # The pure-Python modules that log through this module must be
    # importable without a Qt runtime. The click filter below is
    # only constructed by the napari widget path, which requires qtpy
    # anyway; stubbing QObject lets the module load when qtpy is absent
    # and lets the click-filter code defer to its `QCoreApplication.instance()`
    # null check at runtime.
    class _MissingQt:
        @staticmethod
        def instance() -> None:
            return None

        class Type:
            MouseButtonPress = None

    QObject = object  # type: ignore[misc,assignment]
    QEvent = _MissingQt  # type: ignore[misc,assignment]
    QCoreApplication = _MissingQt  # type: ignore[misc,assignment]

_LOGGER_NAME = "ciliascope_napari"
_CORE_LOGGER_NAME = "ciliascope"
_LOG_DIR_ENV = "CILIASCOPE_SESSION_LOG_DIR"

_logger: logging.Logger | None = None
_log_path: Path | None = None
_log_dir: Path | None = None
_excepthook_prior: Any = None
_click_filter: _ClickEventFilter | None = None
_notification_callback_installed: bool = False
_memory_snapshots_started_tracemalloc: bool = False


def _platform_default_log_dir() -> Path:
    """Resolve the per-user log directory for the current platform.

    macOS uses ``~/Library/Application Support`` (Apple's documented
    per-user app-data root). Linux uses ``$XDG_STATE_HOME`` with the
    standard ``~/.local/state`` fallback. Windows uses ``%LOCALAPPDATA%``
    with a ``~/AppData/Local`` fallback. The function does not create
    the directory; that happens at first log write.
    """
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ciliascope" / "sessions"
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "ciliascope" / "sessions"
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "ciliascope" / "sessions"


def _resolve_log_dir() -> Path:
    override = os.environ.get(_LOG_DIR_ENV)
    if override:
        return Path(override)
    return _platform_default_log_dir()


def _session_filename() -> str:
    # Microsecond resolution avoids collisions if two interpreters launch
    # in the same wall-clock second (rare during normal use; routine
    # during a test session that constructs the logger repeatedly).
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
    return f"{stamp}_pid{os.getpid()}.log"


def _process_identity_fields() -> str:
    try:
        cwd = str(Path.cwd())
    except OSError:
        cwd = "<unavailable>"
    argv = shlex.join(sys.argv) if sys.argv else ""
    fields = {
        "pid": str(os.getpid()),
        "ppid": str(os.getppid()),
        "executable": sys.executable,
        "cwd": cwd,
        "argv": argv,
    }
    return " ".join(f"{key}={shlex.quote(value)}" for key, value in fields.items())


class _RSSFormatter(logging.Formatter):
    """Format records with a UTC ISO timestamp and an RSS field.

    Reading RSS via ``psutil`` on every record is cheap (a single
    ``/proc`` read on Linux, a ``task_info`` Mach call on macOS). The
    cost matters less than the value of having a memory probe at every
    event boundary, so no separate periodic sampler is needed.
    """

    def __init__(self) -> None:
        super().__init__()
        self._process = psutil.Process()

    def format(self, record: logging.LogRecord) -> str:
        when = datetime.fromtimestamp(record.created, tz=UTC)
        # The trailing Z is the unambiguous UTC marker (RFC 3339).
        ts = when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"
        try:
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            rss_field = f"RSS={rss_mb:.1f}MB"
        except (psutil.Error, OSError):
            rss_field = "RSS=?"
        level = record.levelname.ljust(5)
        message = record.getMessage()
        if record.exc_info:
            message = message + "\n" + self.formatException(record.exc_info)
        return f"{ts} {rss_field} {level} {record.name} {message}"


def get_session_logger() -> logging.Logger:
    """Return the configured plugin logger, initializing on first call."""
    global _logger, _log_path, _log_dir
    if _logger is not None:
        return _logger

    _log_dir = _resolve_log_dir()
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_path = _log_dir / _session_filename()

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    # Strip stale handlers from a previous interpreter session (or a
    # prior test that left state behind). The handler list belongs to
    # this logger object; clearing it is safe.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    handler = logging.FileHandler(_log_path, mode="a", encoding="utf-8", delay=False)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_RSSFormatter())
    logger.addHandler(handler)

    # The headless core logs under its own "ciliascope" tree, which a
    # command-line or notebook caller configures as it likes. In the plugin
    # those records belong in the same file, from INFO up: the reasons
    # behind a note the dock shows (a workspace file set aside at start-up,
    # a folder run that stopped) are logged there by the core.
    core_logger = logging.getLogger(_CORE_LOGGER_NAME)
    for stale in list(core_logger.handlers):
        if isinstance(stale.formatter, _RSSFormatter):
            core_logger.removeHandler(stale)
    if core_logger.level == logging.NOTSET or core_logger.level > logging.INFO:
        core_logger.setLevel(logging.INFO)
    core_logger.addHandler(handler)

    _logger = logger
    logger.info(f"session-log-open path={_log_path} {_process_identity_fields()}")
    return logger


def session_log_path() -> Path | None:
    return _log_path


def session_log_directory() -> Path:
    if _log_dir is not None:
        return _log_dir
    return _resolve_log_dir()


def install_excepthook() -> None:
    """Install a ``sys.excepthook`` that logs the traceback before chaining.

    The prior hook is saved and invoked after we record the exception,
    so napari's, pytest's, or IPython's exception display stays
    functional. Multiple installs are a no-op after the first.
    """
    global _excepthook_prior
    if _excepthook_prior is not None:
        return
    _excepthook_prior = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        logger = get_session_logger()
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error(f"uncaught-exception\n{formatted}")
        if _excepthook_prior is not None:
            _excepthook_prior(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


class _ClickEventFilter(QObject):
    """Log ``MouseButtonPress`` events under any watched dock subtree.

    Installed on the ``QApplication`` instance because Qt only routes
    events to a filter installed on the precise object they target;
    installing on the dock itself misses every press on a child
    button. The application-level install sees every press in the
    process, and we filter to events whose receiver has one of our
    registered roots in its ancestry.
    """

    def __init__(self) -> None:
        super().__init__()
        self._roots: list[weakref.ReferenceType[QObject]] = []

    def add_root(self, root: QObject) -> None:
        roots = self._live_roots()
        if any(existing is root for existing in roots):
            return
        root_ref: weakref.ReferenceType[QObject]

        def _on_root_collected(ref: weakref.ReferenceType[QObject]) -> None:
            self._remove_root_ref(ref)

        root_ref = weakref.ref(root, _on_root_collected)
        self._roots.append(root_ref)
        try:
            root.destroyed.connect(
                lambda *_args, root_ref=root_ref: self._remove_root_ref(root_ref)
            )
        except (RuntimeError, SystemError):
            self._remove_root_ref(root_ref)

    def _live_roots(self) -> tuple[QObject, ...]:
        roots = []
        retained = []
        for root_ref in self._roots:
            root = root_ref()
            if root is not None:
                roots.append(root)
                retained.append(root_ref)
        if len(retained) != len(self._roots):
            self._roots = retained
            if not self._roots:
                _uninstall_click_filter_if_current(self)
        return tuple(roots)

    def _remove_root_ref(self, root_ref: weakref.ReferenceType[QObject]) -> None:
        self._roots = [
            existing
            for existing in self._roots
            if existing is not root_ref and existing() is not None
        ]
        if not self._roots:
            _uninstall_click_filter_if_current(self)

    def _is_under_watched_root(
        self,
        obj: QObject,
        roots: tuple[QObject, ...],
    ) -> bool:
        node = obj
        while node is not None:
            if any(node is root for root in roots):
                return True
            try:
                node = node.parent()
            except (RuntimeError, SystemError):
                return False
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        try:
            event_type = event.type()
        except (RuntimeError, SystemError):
            return False
        if event_type != QEvent.Type.MouseButtonPress:
            return False
        roots = self._live_roots()
        if not roots:
            return False
        if self._is_under_watched_root(watched, roots):
            try:
                name = watched.objectName() if hasattr(watched, "objectName") else ""
            except (RuntimeError, SystemError):
                return False
            identifier = name if name else type(watched).__name__
            get_session_logger().info(f"mouse-press receiver={identifier}")
        return False


_SEVERITY_TO_LEVEL = {
    "error": logging.ERROR,
    "warning": logging.WARNING,
    "info": logging.INFO,
    "debug": logging.DEBUG,
    "none": logging.INFO,
}


def _single_line_log_text(value: object) -> str:
    text = str(value)
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\n")


def _format_notification_log_message(severity: str, message: object) -> str:
    """Return a one-line log message for a napari notification object."""

    severity_text = _single_line_log_text(severity).lower()
    raw_message = getattr(message, "message", message)
    parts = [
        f"napari-notification severity={severity_text}",
        _single_line_log_text(raw_message),
    ]
    trace_text = _notification_traceback_text(message)
    if trace_text:
        parts.append(f"traceback={_single_line_log_text(trace_text)}")
    return " ".join(part for part in parts if part)


def _notification_traceback_text(notification: object) -> str | None:
    exc = getattr(notification, "exception", None)
    if exc is not None:
        return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    for attr in ("traceback", "traceback_text"):
        value = getattr(notification, attr, None)
        if value:
            return str(value)
    return None


def enable_memory_snapshots(
    threshold_mb: float = 50.0,
    rss_reader: Any = None,
    top_n: int = 10,
) -> None:
    """Bridge action attribution to object attribution.

    Starts ``tracemalloc`` at depth 3 (deeper traces inflate RSS ~10×;
    3 is enough to attribute to a callsite) and attaches a logging
    filter that watches the per-record RSS delta. When a record's RSS
    is more than ``threshold_mb`` above the previous record's, the
    filter takes a fresh snapshot, diffs it against the prior snapshot,
    and appends the top ``top_n`` allocator deltas to the log line.

    Opt-in because tracemalloc itself adds ~2× to baseline memory; we
    don't want it in normal sessions. Enable it only when investigating
    a leak, by setting ``CILIASCOPE_MEMORY_SNAPSHOTS=1`` or by calling
    this directly. ``rss_reader`` is a test seam.
    """
    global _memory_snapshots_started_tracemalloc
    import tracemalloc

    if rss_reader is None:
        process = psutil.Process()

        def _read_rss_mb() -> float:
            return process.memory_info().rss / (1024 * 1024)

        rss_reader = _read_rss_mb

    if not tracemalloc.is_tracing():
        tracemalloc.start(3)
        _memory_snapshots_started_tracemalloc = True

    logger = get_session_logger()
    state: dict[str, Any] = {"prior_rss": None, "prior_snapshot": None}

    def _filter(record: logging.LogRecord) -> bool:
        current = rss_reader()
        if state["prior_rss"] is None:
            state["prior_rss"] = current
            state["prior_snapshot"] = tracemalloc.take_snapshot()
            return True
        delta = current - state["prior_rss"]
        if delta > threshold_mb:
            new_snap = tracemalloc.take_snapshot()
            stats = new_snap.compare_to(state["prior_snapshot"], "lineno")[:top_n]
            lines = "\n".join(f"  #{i + 1} {s}" for i, s in enumerate(stats))
            record.msg = (
                str(record.msg)
                + f"\nmemory-snapshot delta-mb={delta:.0f} top-{top_n}:\n"
                + lines
            )
            state["prior_rss"] = current
            state["prior_snapshot"] = new_snap
        else:
            state["prior_rss"] = current
        return True

    snapshot_filter = logging.Filter()
    snapshot_filter.filter = _filter  # type: ignore[method-assign]
    logger.addFilter(snapshot_filter)


def install_notification_capture() -> None:
    """Route napari notifications through the session log.

    napari's event loop catches every exception its callbacks raise and
    dispatches it as an ``ErrorNotification``, which otherwise reaches only
    the launching terminal and a fading toast. Every notification (error,
    warning or info) is written to the session log at the matching level,
    with the full traceback for exception-derived ones.

    Idempotent: a second call is a no-op.
    """
    global _notification_callback_installed
    if _notification_callback_installed:
        return
    try:
        from napari.utils.notifications import notification_manager
    except ModuleNotFoundError:
        return

    def _on_notification_ready(notification: Any) -> None:
        severity = getattr(notification, "severity", None)
        sev_key = (
            str(severity.value).lower()
            if hasattr(severity, "value")
            else str(severity).lower()
        )
        level = _SEVERITY_TO_LEVEL.get(sev_key, logging.INFO)
        logger = get_session_logger()
        logger.log(level, _format_notification_log_message(sev_key, notification))

    notification_manager.notification_ready.connect(_on_notification_ready)
    _notification_callback_installed = True


def install_click_filter(widget: QObject) -> None:
    """Register ``widget`` as a dock subtree whose clicks should be logged."""
    global _click_filter
    app = QCoreApplication.instance()
    if app is None:
        return
    if _click_filter is None:
        _click_filter = _ClickEventFilter()
        app.installEventFilter(_click_filter)
    _click_filter.add_root(widget)


def _uninstall_click_filter_if_current(click_filter: _ClickEventFilter) -> None:
    global _click_filter
    if _click_filter is not click_filter:
        return
    app = QCoreApplication.instance()
    if app is not None:
        try:
            app.removeEventFilter(click_filter)
        except (RuntimeError, SystemError):
            pass
    _click_filter = None


def reveal_session_log_command(target: Path) -> list[str]:
    """Return the platform-native argv that reveals ``target`` in a file browser.

    macOS uses ``open -R`` (Finder reveals the file with it selected).
    Windows uses ``explorer /select,"<path>"``; Explorer assembles its command
    line by joining argv with spaces, so the path must carry its own quoting or
    a path containing spaces misparses. Linux opens the parent directory with
    ``xdg-open`` because no portable file-manager primitive selects a file.
    """
    target = Path(target)
    if sys.platform == "darwin":
        return ["open", "-R", str(target)]
    if sys.platform == "win32":
        return ["explorer", f'/select,"{target}"']
    return ["xdg-open", str(target.parent)]


def reveal_session_log(
    spawn: Callable[[Sequence[str]], Any] | None = None,
) -> Path | None:
    """Open the current session log in the platform file browser.

    Returns the log path that was revealed, or ``None`` if the logger
    has not initialized a path yet. ``spawn`` is a test seam; the
    default implementation uses :func:`subprocess.Popen` so the
    spawned file manager does not block the Qt event loop.
    """
    path = session_log_path()
    if path is None:
        return None
    argv = reveal_session_log_command(path)
    runner = spawn if spawn is not None else _default_reveal_spawn
    runner(argv)
    return path


def bundle_session_log_for_report(
    target: Path,
    *,
    workspace_root: Path | str | None = None,
    dock_geometry: Callable[[], dict[str, Any]] | None = None,
) -> Path:
    """Write the bug-report bundle for this plugin session.

    The bundle carries the current plugin run's log file, the earlier logs beside it,
    and the workspace saved in the user's preferences when no
    ``workspace_root`` is given. ``dock_geometry`` reads the dock as the
    user sees it (its width, the surface showing, the controls visible on
    it) and is written as ``dock-geometry.yaml``, because a report that says
    "the button is missing" is only answerable when the bundle records what
    was on screen.
    """

    persisted_workspace_root: Path | None = None
    try:
        from ciliascope.preferences.preferences_io import load_user_preferences

        prefs = load_user_preferences()
        if prefs.workspace_root:
            persisted_workspace_root = Path(prefs.workspace_root)
    except Exception:
        persisted_workspace_root = None
    try:
        log_directory: Path | None = session_log_directory()
    except OSError:
        log_directory = None
    return write_bug_report_bundle(
        target,
        session_log=session_log_path(),
        session_log_directory=log_directory,
        workspace_root=workspace_root,
        persisted_workspace_root=persisted_workspace_root,
        dock_geometry=dock_geometry,
    )


def _default_reveal_spawn(argv: Sequence[str]) -> None:
    # ``xdg-open`` and Explorer both emit progress to stdio on some
    # configurations; the napari host terminal should not see it.
    subprocess.Popen(
        list(argv),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _reset_for_testing() -> None:
    """Tear down module state so a fresh test fixture can rebuild it."""
    global _logger, _log_path, _log_dir, _excepthook_prior, _click_filter
    global _notification_callback_installed, _memory_snapshots_started_tracemalloc
    if _logger is not None:
        for handler in list(_logger.handlers):
            handler.close()
            _logger.removeHandler(handler)
        for f in list(_logger.filters):
            _logger.removeFilter(f)
        core_logger = logging.getLogger(_CORE_LOGGER_NAME)
        for handler in list(core_logger.handlers):
            if isinstance(handler.formatter, _RSSFormatter):
                core_logger.removeHandler(handler)
    _logger = None
    _log_path = None
    _log_dir = None
    if _excepthook_prior is not None:
        sys.excepthook = _excepthook_prior
        _excepthook_prior = None
    if _click_filter is not None:
        app = QCoreApplication.instance()
        if app is not None:
            app.removeEventFilter(_click_filter)
    _click_filter = None
    if _notification_callback_installed:
        try:
            from napari.utils.notifications import notification_manager

            notification_manager.notification_ready.disconnect()
        except (ModuleNotFoundError, RuntimeError):
            pass
        _notification_callback_installed = False
    if _memory_snapshots_started_tracemalloc:
        import tracemalloc

        if tracemalloc.is_tracing():
            tracemalloc.stop()
        _memory_snapshots_started_tracemalloc = False


__all__ = [
    "bundle_session_log_for_report",
    "get_session_logger",
    "session_log_path",
    "session_log_directory",
    "install_excepthook",
    "install_click_filter",
    "install_notification_capture",
    "log_folder_measure_end",
    "log_folder_measure_field_failed",
    "log_folder_predict_end",
    "log_layer_inventory",
    "log_loaded_sample_semantics",
    "log_retire_decision",
    "log_run_attempt",
    "log_run_begin",
    "log_run_cancel_requested",
    "log_run_failure",
    "log_run_stale_result",
    "log_run_success",
    "log_sample_load_layers",
    "log_sample_load_phase",
    "log_state_sample_semantics",
    "log_swallowed_exception",
    "reveal_session_log",
    "reveal_session_log_command",
]


# Workflow-step logging helpers live in the companion ``workflow_log``
# module. They are re-exported here so existing ``session_log.log_*`` call
# sites and the public ``__all__`` keep resolving unchanged. The import sits
# at the bottom because ``workflow_log`` imports ``get_session_logger`` from
# this module at load time, and that name is defined above.
from ciliascope_napari.shared.debug.workflow_log import (
    log_folder_measure_end,
    log_folder_measure_field_failed,
    log_folder_predict_end,
    log_layer_inventory,
    log_loaded_sample_semantics,
    log_retire_decision,
    log_run_attempt,
    log_run_begin,
    log_run_cancel_requested,
    log_run_failure,
    log_run_stale_result,
    log_run_success,
    log_sample_load_layers,
    log_sample_load_phase,
    log_state_sample_semantics,
    log_swallowed_exception,
)
