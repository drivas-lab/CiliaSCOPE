"""A folder run that stops part way, said in plain words.

A prediction, measurement or one-pass run can stop after it has worked on
some images: a results table cannot be written, a model fails to load. The
run record then says how far it got and why, and the caller (the command
line, the plugin) is given the summary of what was done together with one
plain sentence, never the raw exception: the exception's class, the
operating system's own text and temporary file names go to the record's
``run_error_detail`` and to the log.

A stopped run's ``terminal_status`` is ``failed`` (``BatchRunSummary`` gives
``failed`` whenever ``run_error`` is set), even when every image was
measured and only the joined tables, their manifest or the record could not
be written. Each image's own measurement stays in its folder and a later run
reuses it, but the run's output is the joined tables and the manifest that
vouches for them; a run whose output is missing or not vouched for has no
result to read or compare. ``partial`` would have it registered for Compare
as a measurement of the images it names, over tables that are not there.
"""

from __future__ import annotations

import errno
import logging
from pathlib import Path

from ciliascope.batch.records import BatchRunSummary
from ciliascope.errors import (
    CiliaScopeError,
    CiliaScopeErrorCode,
    InputRefusal,
    code_for_exception,
)
from ciliascope.io.folder_run_layout import (
    FIELDS_DIRNAME,
    INCOMING_PACKAGE_DIRNAME,
    OUTGOING_PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    SUPERSEDED_PACKAGE_DIRNAME,
)
from ciliascope.io.workspace.durable_fs import DurabilityCapabilityError

_LOG = logging.getLogger(__name__)

# ``context.failure_kind`` of every refusal a stopped run ends with.
RUN_STOPPED_FAILURE_KIND = "run_stopped"

# Atomic writes go through ``.<name>.tmp-<pid>-<random>`` beside the file.
_TEMPORARY_MARK = ".tmp-"


class RunStopped(CiliaScopeError):
    """A folder run stopped part way; ``summary`` holds what it did.

    The message says how many images were done and why the run stopped, in
    one sentence.

    Attributes
    ----------
    code : CiliaScopeErrorCode
        The code of the coded refusal that stopped the run when that was
        one; otherwise ``output_path_unavailable`` when the run's output
        could not be written; otherwise the public code of the exception,
        if it has one, or the code the run's kind ends a failure with.
    summary : BatchRunSummary
        What the run did before it stopped, with ``run_error`` and
        ``run_error_detail`` set.
    record_written : bool
        False when the run record could not be written either, so the
        record on disk, if any, is an earlier run's.
    """

    def __init__(
        self,
        *,
        code: CiliaScopeErrorCode,
        message: str,
        summary: BatchRunSummary,
        context: dict[str, object] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, context=context)
        self.summary = summary
        self.record_written = True

    def record_not_written(self, error: BaseException) -> None:
        """Note that the run record could not be written; the log keeps why."""

        _LOG.info("the record of a stopped folder run could not be written", exc_info=error)
        self.record_written = False
        self.context["run_record"] = None


def _intended_name(name: str) -> str:
    """The file an atomic write's temporary stands for, or ``name`` itself."""

    if name.startswith(".") and _TEMPORARY_MARK in name:
        return name[1 : name.index(_TEMPORARY_MARK)]
    return name


def _written_target(error: OSError) -> Path | None:
    """The file a failed write was for: the destination of a rename, else the file."""

    if isinstance(error, DurabilityCapabilityError):
        return error.refusal_path
    for name in (error.filename2, error.filename):
        if name:
            return Path(str(name))
    return None


def _write_cause(error: OSError, target: Path | None) -> str:
    if target is not None and (isinstance(error, IsADirectoryError) or target.is_dir()):
        return "a folder of that name is in the way"
    if isinstance(error, DurabilityCapabilityError):
        if error.refused_while_in_use:
            return "another program has the folder open"
        if error.refusal_cause == "read_only_volume":
            return "the drive is read-only"
        if error.refusal_cause:
            return "this account may not write there"
    if isinstance(error, PermissionError):
        return "another program has it open or the folder is read-only"
    if isinstance(error, FileNotFoundError):
        return "its folder no longer exists"
    if error.errno == errno.ENOSPC:
        return "the disk is full"
    return "the system refused the write"


def _read_cause(error: OSError) -> str:
    if isinstance(error, PermissionError):
        return "another program has it open or this account may not read it"
    if isinstance(error, IsADirectoryError):
        return "a folder of that name is in its place"
    return "the system refused the read"


def _inside(target: Path, output_roots: tuple[Path, ...]) -> bool:
    """Whether ``target`` is in one of the folders the run writes its output in."""

    resolved = target.resolve(strict=False)
    return any(
        resolved.is_relative_to(root.resolve(strict=False)) for root in output_roots
    )


def _place(target: Path, output_roots: tuple[Path, ...]) -> str:
    """Where ``target`` is, in words the person knows.

    The run's own output folders are named for the person by what they
    hold ("this folder's results"): their names are generated ids that
    mean nothing to whoever reads the sentence. Anything else sits in a
    folder the person chose, named by its own name.
    """

    if _inside(target, output_roots):
        return "this folder's results"
    return target.parent.name or str(target.parent)


# The hidden folders a run moves an image's package and tables through, by
# what they hold for the person: the package folders of
# ``ciliascope.io.folder_run_layout`` and the measure pass's own
# ``.measure.incoming`` (``ciliascope.batch.measure``, which imports this
# module, so its name is repeated here).
_STAGED_CONTENTS = {
    INCOMING_PACKAGE_DIRNAME: "the new package",
    OUTGOING_PACKAGE_DIRNAME: "the earlier package",
    SUPERSEDED_PACKAGE_DIRNAME: "the earlier package",
    ".measure.incoming": "the new measurements",
}

# What the operating system reports when the file or folder named is not
# there: ENOENT, and on Windows ERROR_FILE_NOT_FOUND (2) and
# ERROR_PATH_NOT_FOUND (3), which a durable rename keeps as its native code.
_NOT_FOUND_NATIVE_CODES = frozenset({errno.ENOENT, 2, 3})


def _not_found(error: OSError) -> bool:
    if isinstance(error, FileNotFoundError) or error.errno == errno.ENOENT:
        return True
    if getattr(error, "winerror", None) in _NOT_FOUND_NATIVE_CODES:
        return True
    return (
        isinstance(error, DurabilityCapabilityError)
        and error.native_error_code in _NOT_FOUND_NATIVE_CODES
    )


def _named(target: Path, output_roots: tuple[Path, ...]) -> str:
    """``target`` as the sentence names it: the file and its place.

    A run's hidden folder of not-yet-placed files in an image's folder of the run's output
    means nothing to the person; it is named by what it holds and the image
    it belongs to (``fields/<sample_id>/``).
    """

    staged = _STAGED_CONTENTS.get(target.name)
    if (
        staged is not None
        and target.parent.parent.name == FIELDS_DIRNAME
        and _inside(target, output_roots)
    ):
        return f"{staged} of image {target.parent.name}"
    return f"{_intended_name(target.name)} in {_place(target, output_roots)}"


def stop_reason(
    error: BaseException, *, output_roots: tuple[Path, ...] = ()
) -> tuple[str, bool]:
    """Return a plain explanation and flag unwritable output. Distinguish failed writes
    from external read errors and missing rename sources.
    """

    if isinstance(error, (CiliaScopeError, InputRefusal)):
        text = (
            error.message if isinstance(error, CiliaScopeError) else str(error)
        ).strip().rstrip(".")
        if text:
            return f"{text}.", False
    if isinstance(error, OSError):
        target = _written_target(error)
        renamed = bool(error.filename2) or isinstance(error, DurabilityCapabilityError)
        if target is not None and renamed and _not_found(error):
            # What was to be moved into place is not there: the run's own
            # step lost it, not a write the folder refused.
            return f"{_named(target, output_roots)} could not be put in place: it was missing.", False
        if target is not None and not renamed:
            name = _intended_name(target.name)
            place = _place(target, output_roots)
            if not _inside(target, output_roots):
                if isinstance(error, FileNotFoundError):
                    return f"{name} in {place} could not be read: it is no longer there.", False
                return f"{name} in {place} could not be read: {_read_cause(error)}.", False
            if isinstance(error, FileNotFoundError):
                if not target.parent.is_dir():
                    # The folder the run was writing in is gone (a drive
                    # removed, a folder deleted while the run went on).
                    return (
                        f"{name} could not be written in {place}: its folder "
                        "no longer exists.",
                        True,
                    )
                # A file of the run's own output that it went to read is gone.
                return f"{name} in {place} is missing.", False
        cause = _write_cause(error, target)
        if target is None:
            return f"a file of the run could not be written: {cause}.", True
        return f"{_named(target, output_roots)} could not be written: {cause}.", True
    if isinstance(error, ImportError) and error.name:
        return f"the optional dependency {error.name} is not installed.", False
    return "an unexpected error occurred, which the run record names.", False


def _detail(error: BaseException) -> str:
    """The exception that started the stop, as its class and text.

    A refusal raised from another error (a profile the contract refused)
    is followed to that error, whose own words are what someone looking
    into the stop needs.
    """

    seen: set[int] = set()
    while error.__cause__ is not None and id(error) not in seen:
        seen.add(id(error))
        error = error.__cause__
    return f"{type(error).__name__}: {error}"


def stop_run(
    summary: BatchRunSummary,
    error: BaseException,
    *,
    participle: str,
    planned_count: int,
    failure_code: CiliaScopeErrorCode,
    record_dir: Path | None = None,
) -> RunStopped:
    """Record the stop reason and chained detail. Return RunStopped for the caller to
    raise after attempting to save the run record. Preserve an existing
    CiliaScopeError code.
    """

    # At info, not error: with no handler configured (the command line) an
    # error would reach stderr through logging's last-resort handler, ahead
    # of the one refusal document stderr carries. The plugin's own log
    # records the stop with its cause when it shows the stop to the person.
    _LOG.info("folder run stopped", exc_info=error)
    output_roots = tuple(
        Path(root) for root in dict.fromkeys((summary.output_dir, record_dir)) if root
    )
    reason, output_unwritable = stop_reason(error, output_roots=output_roots)
    summary.run_error = reason
    summary.run_error_detail = _detail(error)
    done = len(summary.predicted) + len(summary.measured) + len(summary.reused)
    planned = max(int(planned_count), done)
    if isinstance(error, CiliaScopeError):
        code = error.code
    elif output_unwritable:
        code = CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE
    else:
        # A refusal written for the person, or an engine error with a
        # public code of its own, ends with that code.
        code = code_for_exception(error) or failure_code
    noun = "image" if planned == 1 else "images"
    return RunStopped(
        code=code,
        message=f"the run stopped after {participle} {done} of {planned} {noun}; {reason}",
        summary=summary,
        context={
            # Whatever the code, a stop says it is one, so a caller tells it
            # from a run that settled with no image done (no_image_predicted,
            # no_image_measured) without reading the message.
            "failure_kind": RUN_STOPPED_FAILURE_KIND,
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "run_record": str(Path(record_dir or summary.output_dir) / RUN_RECORD_NAME),
        },
    )


__all__ = ("RUN_STOPPED_FAILURE_KIND", "RunStopped", "stop_reason", "stop_run")
