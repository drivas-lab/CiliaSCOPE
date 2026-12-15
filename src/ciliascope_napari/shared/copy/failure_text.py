"""Translate a caught exception into one authored sentence for the status footer.

Raw ``str(exc)`` and ``{exc!r}`` interpolations put Python vocabulary in front
of a biologist. Every ``except`` block that renders into the UI routes its
exception through :func:`user_facing_failure`; the full detail goes to the
session log, never the label.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from yaml import YAMLError

from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.io.calibration.pixel_size_calibration import UnreadableImageFile
from ciliascope.io.workspace.durable_fs import (
    DurabilityCapabilityError,
    access_denied_sentence,
    rename_refused_sentence,
)
from ciliascope.io.workspace.recovery_store import RecoveryGenerationError

_LOG = logging.getLogger("ciliascope_napari")

_TRAINING_ENDINGS = "ciliascope.training.jobs.errors"


def _training_endings(*names: str) -> tuple[type[BaseException], ...]:
    """The named ways a training run ends without a model, once the trainers are loaded.

    An error of one of these kinds can only reach the dock after the module
    that defines it was imported, so it is looked up among the loaded
    modules. Importing it here would load the training code with the dock,
    which opens for annotation and measurement without it.
    """

    module = sys.modules.get(_TRAINING_ENDINGS)
    return () if module is None else tuple(getattr(module, name) for name in names)


def _authored() -> tuple[type[BaseException], ...]:
    """The error families whose message is a sentence written for the person.

    Besides ``CiliaScopeError`` and ``InputRefusal``: a training job its data
    cannot train, and a run that stopped (Stop, or its own time limit) and
    whether it resumes.
    """

    return (
        CiliaScopeError,
        InputRefusal,
        *_training_endings("TrainingRefused", "TrainingStopped"),
    )

DETAILS_IN_THE_SESSION_LOG = "details are in the session log"
"""What :func:`worker_failure_text` gives, followed by a full stop, for a
failure whose cause is only fit for the session log."""


def names_no_plain_cause(text: str) -> bool:
    """Whether ``text`` from :func:`worker_failure_text` only points to the session log.

    A caller that adds a sentence of its own ending in the same pointer
    checks this first, so the pointer is not said twice.
    """

    return text.strip().rstrip(".") == DETAILS_IN_THE_SESSION_LOG


def _yaml_where(error: YAMLError) -> str:
    problem = getattr(error, "problem_mark", None)
    context = getattr(error, "context_mark", None)
    if problem is None:
        return f" at line {context.line + 1}" if context is not None else ""
    where = f" at line {problem.line + 1}"
    if context is None or context.line == problem.line:
        return where
    construct = str(getattr(error, "context", None) or "")
    for lead in ("while parsing a ", "while scanning a "):
        if construct.startswith(lead):
            construct = construct[len(lead) :]
            break
    else:
        construct = "construct"
    return f"{where}, inside the {construct} that begins on line {context.line + 1}"


def refused_while_in_use(error: BaseException | None) -> DurabilityCapabilityError | None:
    """The rename Windows kept refusing behind ``error``, if that is its cause.

    A save reports the refusal wrapped in the error of the step that failed
    (a finalization phase, a package promotion), so the chain of causes is
    followed. Only causes are followed (``raise ... from``), not the error
    that was being handled when another one was raised: a failure in the
    cleanup after a refused rename is a failure of its own, and calling it
    "another program has the folder open" would send the person to look
    for a program that is not the reason.
    """

    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, DurabilityCapabilityError) and error.refused_while_in_use:
            return error
        error = error.__cause__
    return None


def _refused_for_good(error: BaseException | None) -> str | None:
    """The sentence for a rename Windows refused behind ``error`` for a cause waiting
    does not cure (a read-only drive, permissions), naming the entry by its name."""

    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, DurabilityCapabilityError) and error.refusal_cause:
            return access_denied_sentence(
                error.refusal_cause, Path(error.refusal_path.name), folder=error.folder
            )
        error = error.__cause__
    return None


def worker_failure_text(error: BaseException) -> str:
    """What a background worker's failure callback is given for ``error``.

    The same plain words :func:`user_facing_failure` gives after its
    "... failed:", for a caller that puts its own "... failed:" before
    them: never an internal name, a native error code or a path, which go
    to the session log.
    """

    _LOG.error("a background task failed", exc_info=error)
    error = _authored_cause(error) or error
    reason = _plain_reason(error, will_be_repeated=False)
    return f"{DETAILS_IN_THE_SESSION_LOG}." if reason is None else reason


def plain_failure_reason(error: BaseException) -> str | None:
    """The cause of ``error`` as a clause to fit inside a sentence, or ``None``.

    The same words :func:`user_facing_failure` gives, without the full stop
    that ends them there, for a caller that writes its own sentence around
    the cause ("… could not be opened (permission denied), so …"). ``None``
    when the cause is only fit for the session log. The caller logs the
    error.
    """

    reason = _plain_reason(_authored_cause(error) or error, will_be_repeated=False)
    return None if reason is None else reason.rstrip(".")


def user_facing_failure(
    action: str,
    error: BaseException,
    *,
    authored: tuple[type[BaseException], ...] = (),
    will_be_repeated: bool = False,
) -> str:
    """One sentence: what failed, in words the user can act on.

    ``CiliaScopeError`` and ``InputRefusal`` messages, and a training job's
    refusal or stop, are authored copy and pass through. A call site whose
    ``except`` block catches an exception type it knows carries an authored
    sentence (a malformed vendor
    sidecar) names that type in ``authored``; a bare ``ValueError`` is
    *not* assumed authored, because the same type also arrives from numpy
    and other dependencies with programmer vocabulary; refusals the
    engine writes for the user are raised as ``InputRefusal``.
    ``OSError`` keeps the file name (never the full path) and the reason
    the operating system gave, in its own words; a rename Windows kept
    refusing while another program had the workspace folder open (or
    likely so) says that and asks the person to try again, or with
    ``will_be_repeated`` says that it will be tried again; on a read-only
    drive or under permissions that refuse it, the sentence says that and
    what to do instead. Any other failure to change the workspace folder
    is said in those words. ``ImportError`` names the missing component.
    Everything else is a bug or third-party failure: the label says where
    to look and the log keeps the traceback. No sentence carries an
    internal name, a native error code or a path.
    """

    if isinstance(error, _authored()) or (authored and isinstance(error, authored)):
        _LOG.info("%s refused: %s", action, error, exc_info=error)
        return f"{action} failed: {_as_sentence(error)}"
    cause = _authored_cause(error)
    if cause is not None:
        # A step that wraps its failure (a finalization phase) keeps the
        # refusal it was given as its cause; that sentence is the one to show.
        _LOG.info("%s refused: %s", action, cause, exc_info=error)
        return f"{action} failed: {_as_sentence(cause)}"
    _LOG.error("%s failed", action, exc_info=error)
    reason = _plain_reason(error, will_be_repeated=will_be_repeated)
    if reason is None:
        # The same form as every other failure, "<action> failed: <why>.",
        # and as worker_failure_text gives after a caller's "... failed:".
        return f"{action} failed: details are in the session log."
    return f"{action} failed: {reason}"


def refusal_or_failure(
    action: str,
    error: BaseException,
    *,
    authored: tuple[type[BaseException], ...] = (),
) -> str:
    """A refusal written for the person, as written; any other failure as
    :func:`user_facing_failure` words it.

    For a tool whose refusals are instructions ("Closed contour needs at
    least 4 points."): prefixing them with "... failed:" would turn the
    instruction into a report of a fault. ``authored`` names the types the
    call site knows carry such a sentence, as for :func:`user_facing_failure`.
    """

    if isinstance(error, _authored()) or (
        authored and isinstance(error, authored)
    ):
        _LOG.info("%s refused: %s", action, error, exc_info=error)
        return _as_sentence(error)
    return user_facing_failure(action, error)


def _as_sentence(error: BaseException) -> str:
    """An authored message ending in exactly one full stop (or its own ? or !)."""

    text = str(error).strip()
    return text if text.endswith((".", "?", "!")) else f"{text}."


def _authored_cause(error: BaseException) -> BaseException | None:
    """The refusal written for the person that ``error`` was raised from, if any.

    Followed through explicit causes only, as :func:`refused_while_in_use` is.
    """

    seen: set[int] = set()
    cause = error.__cause__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, _authored()):
            return cause
        cause = cause.__cause__
    return None


def _os_reason(error: OSError) -> str | None:
    """The reason the operating system gave, lower-cased, when it holds no path."""

    text = error.strerror
    if not text and len(error.args) == 1 and isinstance(error.args[0], str):
        text = error.args[0]
    return _without_path((text or "").strip())


def _without_path(text: str) -> str | None:
    """``text`` lower-cased and without its full stop, or ``None`` when empty or naming a path."""

    text = text.rstrip(".")
    if not text or any(mark in text for mark in ("/", "\\", ":")):
        return None
    return text[:1].lower() + text[1:]


def _plain_reason(error: BaseException, *, will_be_repeated: bool) -> str | None:
    """The cause of ``error`` in plain words, ending in a full stop; ``None`` for the session log."""

    if isinstance(error, _authored()):
        return _as_sentence(error)
    if isinstance(error, _training_endings("TrainingFailed")):
        # Its message carries the exit code, the error output and the log's
        # path for the command line; ``reason`` is the same cause in words.
        return None if error.reason is None else f"{error.reason.rstrip('.')}."
    if isinstance(error, UnreadableImageFile):
        # An image file that cannot be opened at all (gone, not a TIFF, a
        # folder, a refused read). Its reason is written for the person as
        # what became of the file; its text holds the full path, so the
        # file is named by its name alone.
        return f"{error.path.name} {error.reason}."
    if isinstance(error, YAMLError):
        # Metadata YAML files are hand-editable, so the label points at the
        # broken line; the parser's multi-line diagnostic stays in the log.
        # The problem mark is the line to fix. When the parser also knows
        # which construct the problem sits in and that construct opened on
        # an earlier line, that line is named too: for a list that is never
        # closed both parsers put the problem mark after the last line, and
        # the line a person edits is where the list opened.
        return f"the file is not valid YAML{_yaml_where(error)}."
    if isinstance(error, ImportError):
        # A missing optional dependency (PyTorch, a runner's runtime) is a
        # user-fixable install state, not a bug; name the module so the
        # user knows what to install.
        if error.name:
            return f"the optional dependency {error.name} is not installed."
        return "a required package is not installed."
    refused = refused_while_in_use(error)
    if refused is not None:
        # Windows kept refusing a rename because another program had the
        # folder open. The person can act on that, so the label says so; the
        # path and the native code stay in the log.
        return rename_refused_sentence(
            state_left=refused.state_left,
            will_be_repeated=will_be_repeated,
            in_use_known=refused.in_use_known,
            folder=refused.folder,
        )
    for_good = _refused_for_good(error)
    if for_good is not None:
        # Windows refused a rename for good: a read-only drive, or
        # permissions that do not let this account move or add the entry.
        return for_good
    if isinstance(error, RecoveryGenerationError):
        # A saved working copy that cannot be read back whole (a manifest
        # cut short, a digest or inventory that no longer matches what was
        # recorded, a copy the records name that is missing): its own text
        # names internal records, but the person can act on knowing the
        # copy is damaged and was not used.
        return (
            "the draft saved for this image is damaged or incomplete, "
            "so it was not used."
        )
    if isinstance(error, DurabilityCapabilityError):
        # Its text names the capability, the native code and a path that is
        # often a temporary folder; none of that helps the person. The
        # reason the operating system gave does.
        reason = _without_path((error.detail or "").strip())
        if reason is None:
            return "a file could not be accessed."
        return f"a file could not be accessed ({reason})."
    if isinstance(error, OSError):
        name = Path(error.filename).name if error.filename else None
        subject = name or "a file"
        if isinstance(error, FileNotFoundError):
            return f"{subject} could not be read (file not found)."
        if isinstance(error, PermissionError):
            # Raised for a refused read as well as a refused write, so the
            # sentence names neither.
            return f"{subject} could not be accessed (permission denied)."
        reason = _os_reason(error)
        if reason is None:
            return f"{subject} could not be accessed."
        if name is None:
            # The reason is the whole message ("disk unavailable"): say it.
            return f"{reason}."
        return f"{subject} could not be accessed ({reason})."
    return None
