"""Chronological undo across local edit histories.

Each history records its identifier after a successful edit and supplies
its own undo callback. The workspace tracks their order without copying
mask data or supporting redo.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

# Local histories limit their own arrays. Bound the workspace log separately
# because its tokens hold strong references to local edit data.
_MAX_LOG_ENTRIES = 512


@dataclass
class _RegisteredSection:
    undo_fn: Callable[..., object]
    undo_receives_token: bool = False
    can_undo_fn: Callable[..., object] | None = None


@dataclass(frozen=True)
class _WorkspaceAction:
    section_id: str
    token: object | None = None


@dataclass(frozen=True)
class _WorkspaceBoundary:
    label: str


@dataclass
class WorkspaceEditHistory:
    """Chronological workspace undo log (capped at 512 entries) coordinating registered
    local histories and optional ``on_record``, ``on_clear``, and ``on_change``
    callbacks.
    """
    on_record: Callable[[], None] | None = None
    on_clear: Callable[[], None] | None = None
    on_change: Callable[[], None] | None = None
    _sections: dict[str, _RegisteredSection] = field(default_factory=dict)
    _undo_log: deque[_WorkspaceAction | _WorkspaceBoundary] = field(
        default_factory=lambda: deque(maxlen=_MAX_LOG_ENTRIES)
    )

    def register(
        self,
        section_id: str,
        *,
        undo_fn: Callable[..., object],
        undo_receives_token: bool = False,
        can_undo_fn: Callable[..., object] | None = None,
    ) -> None:
        """Register a local edit history's ``undo_fn`` (where only explicit ``False``
        means failure) and optional ``can_undo_fn``, optionally forwarding recorded
        tokens. Raises ``ValueError`` if ``section_id`` is already registered.
        """
        if section_id in self._sections:
            raise ValueError(
                f"section_id {section_id!r} is already registered"
            )
        self._sections[section_id] = _RegisteredSection(
            undo_fn=undo_fn,
            undo_receives_token=undo_receives_token,
            can_undo_fn=can_undo_fn,
        )

    def registered_section_ids(self) -> tuple[str, ...]:
        """Registered workspace-history section ids in registration order."""
        return tuple(self._sections)

    def record(self, section_id: str, *, token: object | None = None) -> None:
        """Append an action with optional ``token`` for a registered ``section_id`` and
        invoke ``on_record`` and ``on_change``. Raises ``KeyError`` if ``section_id``
        is unregistered.
        """
        if section_id not in self._sections:
            raise KeyError(
                f"section_id {section_id!r} is not registered; "
                "register before recording"
            )
        self._undo_log.append(_WorkspaceAction(section_id, token))
        if self.on_record is not None:
            self.on_record()
        self._notify_change()

    def push_boundary_marker(self, *, label: str) -> None:
        """Insert a named undo boundary before the newest log entry (or append when
        empty). Raises ``IndexError`` if the bounded log is full.
        """
        marker = _WorkspaceBoundary(label=str(label))
        if self._undo_log:
            self._undo_log.insert(len(self._undo_log) - 1, marker)
        else:
            self._undo_log.append(marker)
        self._notify_change()

    def undo(self) -> bool:
        """Pop and invoke actions from newest to oldest until a registered ``undo_fn``
        returns anything other than ``False``. Leading boundaries are skipped. A
        boundary hit after an attempted action stops the search and returns
        ``False``.
        """
        changed = False
        attempted_action = False
        while self._undo_log:
            changed = True
            action = self._undo_log.pop()
            if isinstance(action, _WorkspaceBoundary):
                if attempted_action:
                    self._notify_change()
                    return False
                continue
            attempted_action = True
            section = self._sections.get(action.section_id)
            if section is None:
                continue
            if section.undo_receives_token:
                result = section.undo_fn(action.token)
            else:
                result = section.undo_fn()
            if result is False:
                continue
            self._notify_change()
            return True
        if changed:
            self._notify_change()
        return False

    def depth(self) -> int:
        """Number of logged actions, including stale entries and excluding boundaries."""
        return sum(
            1
            for action in self._undo_log
            if not isinstance(action, _WorkspaceBoundary)
        )

    def can_undo(self) -> bool:
        """Whether any logged action passes its local check, ignoring boundaries."""
        for action in reversed(self._undo_log):
            if isinstance(action, _WorkspaceBoundary):
                continue
            section = self._sections.get(action.section_id)
            if section is None:
                continue
            if section.can_undo_fn is None:
                return True
            if section.undo_receives_token:
                if section.can_undo_fn(action.token):
                    return True
            elif section.can_undo_fn():
                return True
        return False

    def last_action(self) -> tuple[str, int] | None:
        """Latest action’s history ID and log index, or ``None`` without actions."""
        for index in range(len(self._undo_log) - 1, -1, -1):
            action = self._undo_log[index]
            if isinstance(action, _WorkspaceBoundary):
                continue
            return (action.section_id, index)
        return None

    def last_action_token(self) -> object | None:
        """Token attached to the most recent undo-stack action, if any."""
        for action in reversed(self._undo_log):
            if isinstance(action, _WorkspaceBoundary):
                continue
            return action.token
        return None

    def boundary_markers(self) -> tuple[tuple[int, str], ...]:
        """Logical undo boundaries as ``(undo_log_index, label)`` pairs."""
        return tuple(
            (index, action.label)
            for index, action in enumerate(self._undo_log)
            if isinstance(action, _WorkspaceBoundary)
        )

    def discard_section_actions(self, section_id: str) -> None:
        """Remove all queued actions for ``section_id`` while preserving boundary
        markers and notify ``on_change``.
        """

        def _keep(entry: _WorkspaceAction | _WorkspaceBoundary) -> bool:
            return not (
                isinstance(entry, _WorkspaceAction) and entry.section_id == section_id
            )

        self._undo_log = deque(
            (entry for entry in self._undo_log if _keep(entry)),
            maxlen=_MAX_LOG_ENTRIES,
        )
        self._notify_change()

    def clear(self) -> None:
        """Drop timeline entries while keeping registered sections."""
        self._undo_log.clear()
        if self.on_clear is not None:
            self.on_clear()
        self._notify_change()

    def _notify_change(self) -> None:
        if self.on_change is not None:
            self.on_change()
