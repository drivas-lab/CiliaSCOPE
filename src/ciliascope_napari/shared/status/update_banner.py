"""Launch-time banner announcing that a newer annotator release exists.

On construction it probes the release repo on a worker thread (never
blocking the UI, never raising into it) and reveals itself only if a newer
release is available, pointing the annotator at Settings → Updates. It is
dismissible and starts hidden, so a current install or an unreachable server
leaves no banner at all.

Setting ``CILIASCOPE_DISABLE_UPDATE_CHECK`` to a truthy value suppresses the
launch-time probe entirely, which is useful for offline machines and for the test
suite, which builds the dock many times and must not phone home on each build.
"""
from __future__ import annotations

import os
import shlex

from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ciliascope.distribution.update.probe import probe_update_status
from ciliascope.distribution.update.release_check import UpdateStatus
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import set_button_role
from ciliascope_napari.shared.debug.session_log import get_session_logger
from ciliascope_napari.shared.workers import (
    run_in_background,
    stop_thread_on_close,
)

_DISABLE_ENV = "CILIASCOPE_DISABLE_UPDATE_CHECK"


def _update_check_disabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _log_value(value: object) -> str:
    if value is None:
        return "None"
    text = str(value)
    if text == "":
        return "''"
    return shlex.quote(text)


def _log_update_banner_state(
    state: str,
    *,
    current_version: object = None,
    latest_version: object = None,
    reason: object = None,
) -> None:
    parts = [
        f"update-banner state={_log_value(state)}",
        f"current_version={_log_value(current_version)}",
        f"latest_version={_log_value(latest_version)}",
    ]
    if reason is not None:
        parts.append(f"reason={_log_value(reason)}")
    get_session_logger().info(" ".join(parts))


def _log_update_banner_click(target: str) -> None:
    get_session_logger().info(
        "update-banner "
        f"action=clicked "
        f"target={_log_value(target)}"
    )


class UpdateBanner(QFrame):
    """A dismissible 'newer version available' strip shown at the top of the dock."""

    def __init__(
        self, *, parent: QWidget | None = None, auto_check: bool | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ciliascopeUpdateBanner")
        self.setStyleSheet(
            f"QFrame#ciliascopeUpdateBanner {{ background: {tokens.empty_state_banner_bg}; "
            f"border: 1px solid {tokens.empty_state_banner_border}; padding: 4px; }}"
        )
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        allow_narrow_width(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        self.message_label = QLabel("", self)
        self.message_label.setObjectName("ciliascopeUpdateBannerMessage")
        self.message_label.setWordWrap(True)
        allow_narrow_width(self.message_label)
        layout.addWidget(self.message_label, 1)

        self.dismiss_button = QPushButton("Dismiss", self)
        self.dismiss_button.setObjectName("ciliascopeUpdateBannerDismiss")
        self.dismiss_button.setToolTip("Hide this notice until the next launch.")
        set_button_role(self.dismiss_button, "secondary")
        self.dismiss_button.clicked.connect(self._on_dismiss_clicked)
        layout.addWidget(self.dismiss_button)

        self.setVisible(False)
        self._thread = None
        should_check = (
            (not _update_check_disabled()) if auto_check is None else auto_check
        )
        if should_check:
            self._thread = run_in_background(probe_update_status, self._on_probe_done)
            # The worker thread deletes itself on completion (the keep-alive
            # registry drops it and ``finished`` triggers ``deleteLater``), so
            # the reference held here would dangle. Drop it the moment the
            # thread signals completion, so nothing dereferences a freed
            # QThread.
            self._thread.finished.connect(self._forget_thread)
        elif auto_check is None and _update_check_disabled():
            _log_update_banner_state("unavailable", reason="disabled-by-env")

    def _forget_thread(self) -> None:
        self._thread = None

    def _on_probe_done(self, status: object) -> None:
        if not isinstance(status, UpdateStatus):
            _log_update_banner_state("unavailable", reason="probe-returned-no-status")
            return
        if not status.available:
            _log_update_banner_state(
                "current",
                current_version=status.current,
                latest_version=status.latest,
            )
            # current install, dev build, or unreachable server → no banner
            return
        _log_update_banner_state(
            "available",
            current_version=status.current,
            latest_version=status.latest,
        )
        self.message_label.setText(
            f"Version {status.latest} is available. Open Settings → Updates."
        )
        self.setVisible(True)

    def _on_dismiss_clicked(self) -> None:
        _log_update_banner_click("dismiss")
        self.hide()

    def closeEvent(self, event) -> None:
        stop_thread_on_close(self._thread)
        super().closeEvent(event)


__all__ = ["UpdateBanner"]
