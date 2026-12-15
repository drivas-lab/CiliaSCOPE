"""Recover from an expected error inside a Qt slot instead of crashing it.

A slot that raises into Qt becomes an unhandled-slot console crash (on
Windows a ``__fastfail`` / ``STATUS_STACK_BUFFER_OVERRUN`` process abort
rather than a Python traceback), and any half-applied UI state is left
stranded. The export and annotate surfaces all face the same shape: an
expected failure (a benign no-op, a blocked precondition, a partially
started session) must surface inline and leave the UI usable, while an
unexpected fault must still propagate so a real bug is not masked.

:func:`recover_slot_error` is the one sequence those slots route a caught
exception through: log the fault with its traceback, surface a
human-readable message on the section's inline status, then run an
optional recovery step that returns the UI to a coherent state (re-enable
an action, reset a session to idle). It is called from inside each slot's
own narrow ``except`` clause, so the decision of which types are
recoverable, and the re-raise of everything else, stays explicit at the
call site rather than hidden behind a catch-all.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

__all__ = ["recover_slot_error"]


def recover_slot_error(
    exc: BaseException,
    *,
    surface: Callable[[BaseException], None],
    recover: Callable[[], None] | None = None,
    logger: logging.Logger | None = None,
    log_message: str = "Recovered from slot error",
) -> None:
    """Log, surface, and recover from an exception already caught in a slot.

    Parameters
    ----------
    exc:
        The exception caught by the slot's ``except`` clause.
    surface:
        Called with ``exc`` to render an inline status message. The caller
        owns the message text and which status surface receives it.
    recover:
        Optional no-argument step run after surfacing, to return the UI to a
        coherent state (re-enable a button, reset a session to idle). Skipped
        when ``None``.
    logger:
        Optional logger; when given, ``logger.exception(log_message)`` records
        the fault with its traceback before anything is surfaced.
    log_message:
        The message written to the log.
    """

    if logger is not None:
        logger.exception(log_message)
    surface(exc)
    if recover is not None:
        recover()
