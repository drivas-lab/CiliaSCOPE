"""Stable error codes and exit-code mapping for the ciliascope command line.

This module is the single source of truth for the error vocabulary
every ``ciliascope`` verb emits. A batch script, cluster job, or notebook
dispatches on the string values defined here rather than matching
against message prose, which is free text; the ``ciliascope errors list``
verb publishes the same list so a caller can build its handling from
the engine's own answer.

Exit codes are grouped into four categories so that a caller that does
not parse the YAML body still receives a coarse signal:

* ``0``: success
* ``2``: refused input (caller-fixable argv or files)
* ``3``: on-disk integrity mismatch (data the engine cannot trust)
* ``4``: runtime failure inside an estimator or backend
* ``5``: internal error, including the catch-all wrapping uncaught
  exceptions
"""

from __future__ import annotations

import enum
import errno
from collections.abc import Mapping
from typing import Any

EXIT_SUCCESS: int = 0
EXIT_VALIDATION: int = 2
EXIT_INTEGRITY: int = 3
EXIT_RUNTIME: int = 4
EXIT_INTERNAL: int = 5


class CiliaScopeErrorCode(str, enum.Enum):
    """Stable error codes for every ciliascope verb.

    A caller reads ``ciliascope errors list`` once at startup and
    dispatches its error handling on the string values defined here.

    **Catch-all.** ``INTERNAL_ERROR`` is the code emitted when a
    verb raises an exception that has not been mapped to a specific
    code. The dispatcher wraps the exception with
    :func:`internal_error_for_uncaught`, which sets
    ``context["uncaught"] = True`` to distinguish a catch-all from an
    explicitly raised internal error. New error categories that
    consumers should distinguish from a generic crash must be added as
    their own enum members rather than being left to this catch-all.
    """

    # Validation and contract errors (exit 2).
    PACKAGE_SCHEMA_PREDATES_VERSIONING = "package_schema_predates_versioning"
    PIXEL_SIZE_UNAVAILABLE = "pixel_size_unavailable"
    NO_BUILTIN_PROFILES = "no_builtin_profiles"
    UNSUPPORTED_MEASUREMENT_QUANTITY = "unsupported_measurement_quantity"
    MISSING_MEASUREMENT_INPUT = "missing_measurement_input"
    MEASUREMENT_ENDPOINT = "measurement_endpoint"
    MEASUREMENT_ESTIMATOR_CONFIG = "measurement_estimator_config"
    INVALID_COMPANION_MASK_SPEC = "invalid_companion_mask_spec"
    INVALID_REGISTRY_ENTRY = "invalid_registry_entry"
    PLACEHOLDER_ANNOTATOR_REJECTED = "placeholder_annotator_rejected"
    PIXEL_SIZE_CONFLICT = "pixel_size_conflict"
    CONVENTION_PATTERN_AMBIGUOUS = "convention_pattern_ambiguous"
    UNASSIGNED_CHANNEL_BLOCKED_EXPORT = "unassigned_channel_blocked_export"
    INTRA_CHANNEL_CALIBRATION_DISAGREEMENT = "intra_channel_calibration_disagreement"
    SAMPLE_MANIFEST_NOT_FOUND = "sample_manifest_not_found"
    LOADER_NOT_RECOGNIZED = "loader_not_recognized"
    LOADER_VALIDATION_FAILED = "loader_validation_failed"
    SUBCOMMAND_REQUIRED = "subcommand_required"
    INVALID_CLI_ARGUMENT = "invalid_cli_argument"
    BACKEND_NOT_RUNNABLE = "backend_not_runnable"
    MODEL_ARTIFACT_INVALID = "model_artifact_invalid"
    OUTPUT_PATH_UNAVAILABLE = "output_path_unavailable"
    MEASUREMENT_INPUT_VIOLATION = "measurement_input_violation"
    TRAINING_JOB_REFUSED = "training_job_refused"

    # On-disk integrity (exit 3).
    SAMPLE_PACKAGE_INTEGRITY = "sample_package_integrity"
    WORKSPACE_LEDGER_UNREADABLE = "workspace_ledger_unreadable"
    EXPORT_LEDGER_INCOMPLETE = "export_ledger_incomplete"

    # Runtime failures inside an estimator or backend (exit 4).
    MEASUREMENT_BOOTSTRAP = "measurement_bootstrap"
    MEASUREMENT_EXECUTION_FAILURE = "measurement_execution_failure"
    MODEL_OUTPUT_INVALID = "model_output_invalid"
    TRAINING_STOPPED = "training_stopped"
    TRAINING_FAILED = "training_failed"

    # Internal, including the uncaught-exception catch-all (exit 5).
    INTERNAL_ERROR = "internal_error"


EXIT_CODE_FOR_ERROR: Mapping[CiliaScopeErrorCode, int] = {
    CiliaScopeErrorCode.PACKAGE_SCHEMA_PREDATES_VERSIONING: EXIT_VALIDATION,
    CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE: EXIT_VALIDATION,
    CiliaScopeErrorCode.NO_BUILTIN_PROFILES: EXIT_VALIDATION,
    CiliaScopeErrorCode.UNSUPPORTED_MEASUREMENT_QUANTITY: EXIT_VALIDATION,
    CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT: EXIT_VALIDATION,
    CiliaScopeErrorCode.MEASUREMENT_ENDPOINT: EXIT_VALIDATION,
    CiliaScopeErrorCode.MEASUREMENT_ESTIMATOR_CONFIG: EXIT_VALIDATION,
    CiliaScopeErrorCode.INVALID_COMPANION_MASK_SPEC: EXIT_VALIDATION,
    CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY: EXIT_VALIDATION,
    CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED: EXIT_VALIDATION,
    CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT: EXIT_VALIDATION,
    CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS: EXIT_VALIDATION,
    CiliaScopeErrorCode.UNASSIGNED_CHANNEL_BLOCKED_EXPORT: EXIT_VALIDATION,
    CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT: EXIT_VALIDATION,
    CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND: EXIT_VALIDATION,
    CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED: EXIT_VALIDATION,
    CiliaScopeErrorCode.LOADER_VALIDATION_FAILED: EXIT_VALIDATION,
    CiliaScopeErrorCode.SUBCOMMAND_REQUIRED: EXIT_VALIDATION,
    CiliaScopeErrorCode.INVALID_CLI_ARGUMENT: EXIT_VALIDATION,
    CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE: EXIT_VALIDATION,
    CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID: EXIT_VALIDATION,
    CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE: EXIT_VALIDATION,
    CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION: EXIT_VALIDATION,
    CiliaScopeErrorCode.TRAINING_JOB_REFUSED: EXIT_VALIDATION,
    CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY: EXIT_INTEGRITY,
    CiliaScopeErrorCode.WORKSPACE_LEDGER_UNREADABLE: EXIT_INTEGRITY,
    CiliaScopeErrorCode.EXPORT_LEDGER_INCOMPLETE: EXIT_INTEGRITY,
    CiliaScopeErrorCode.MEASUREMENT_BOOTSTRAP: EXIT_RUNTIME,
    CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE: EXIT_RUNTIME,
    CiliaScopeErrorCode.MODEL_OUTPUT_INVALID: EXIT_RUNTIME,
    CiliaScopeErrorCode.TRAINING_STOPPED: EXIT_RUNTIME,
    CiliaScopeErrorCode.TRAINING_FAILED: EXIT_RUNTIME,
    CiliaScopeErrorCode.INTERNAL_ERROR: EXIT_INTERNAL,
}

_DESCRIPTIONS: Mapping[CiliaScopeErrorCode, str] = {
    CiliaScopeErrorCode.PACKAGE_SCHEMA_PREDATES_VERSIONING: (
        "The sample manifest's package_schema_version is not one this "
        "engine reads: absent, because the manifest was written before "
        "the field existed, older than every version this engine reads, "
        "or newer than this engine knows. Export the package again from "
        "its source annotations with this engine, or read a newer package "
        "with the engine that wrote it; the message names the version "
        "found."
    ),
    CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE: (
        "The requested pixel size source did not yield a calibration "
        "value in micrometres: no OME tag, no baseline TIFF tag, a "
        "TIFF resolution tag whose unit the engine cannot convert, or "
        "no user-supplied value. The engine refuses to synthesize a "
        "default; context.image names the file. A folder run in which "
        "planning left every image out ends with this code when a missing "
        "pixel size kept images out (pixel_size_conflict when only "
        "disagreeing sources did, missing_measurement_input when an image "
        "lacked a channel), with context.failure_kind no_image_planned; the "
        "run record names each image left out and why. A stored sample "
        "package whose recorded pixel size lies outside the accepted range "
        "is refused with this code by every verb that reads it (sample "
        "validate, measure run, link)."
    ),
    CiliaScopeErrorCode.NO_BUILTIN_PROFILES: (
        "ciliascope measure found no registered measurement-profile presets. "
        "Presets are installed with the package and overlay from "
        "~/.ciliascope/knowledge/measurement_profiles/ and from a lab pack; "
        "an empty list means every layer is absent or every preset in "
        "them is disabled. Read ciliascope measure list-profiles, or pass a "
        "profile path to --profile."
    ),
    CiliaScopeErrorCode.UNSUPPORTED_MEASUREMENT_QUANTITY: (
        "A measurement profile or argv requested a quantity that this "
        "engine build does not implement."
    ),
    CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT: (
        "A selected measurement quantity is missing a required runtime "
        "input (image, mask, calibration, or auxiliary array), or an image "
        "lacks a channel the model or the run needs (a nucleus or cilium "
        "channel for cilium inference, a channel of a field in a folder "
        "run)."
    ),
    CiliaScopeErrorCode.MEASUREMENT_ENDPOINT: (
        "An anchored measurement received an unusable endpoint "
        "(out of bounds, off the centerline, or otherwise not "
        "interpretable)."
    ),
    CiliaScopeErrorCode.MEASUREMENT_ESTIMATOR_CONFIG: (
        "An estimator received parameters that are invalid or "
        "inconsistent with its declared contract."
    ),
    CiliaScopeErrorCode.INVALID_COMPANION_MASK_SPEC: (
        "A --companion-mask argument did not match the required "
        "'role:path:schema_id' format. The consumer should re-emit "
        "the spec string with the colon-separated triple intact."
    ),
    CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY: (
        "An id supplied on argv is not present in the registry that "
        "owns it. context.kind names that registry: mask_schema, "
        "companion_role, marker_id, measurement_profile, or "
        "channel_convention, and context.value echoes the rejected "
        "id. ciliascope capabilities lists the valid mask schemas, "
        "companion roles, and measurement profiles; marker ids and "
        "channel conventions come from the installed knowledge pack, "
        "and the message names the registered set where it is short "
        "enough to quote. The same code with kind "
        "measurement_profile_preset and no value is the different "
        "failure of a preset in the knowledge pack that could not be "
        "read at all."
    ),
    CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED: (
        "The --annotator value, or the CILIASCOPE_ANNOTATOR_IDENTITY "
        "environment variable an export reads, matched the placeholder-text filter "
        "(unknown, n/a, none, ...) or was fewer than two non-whitespace "
        "characters. Provenance fields must carry real annotator "
        "identity or be left absent; placeholder tokens and one-letter "
        "stand-ins defeat annotator-disjoint splits and batch-effect "
        "tracking."
    ),
    CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT: (
        "Two or more pixel-size sources disagree beyond their parsed "
        "encoding precisions and tie for the tightest precision among "
        "the disagreeing set. No source can be chosen as the resolved "
        "value without arbitrary preference. context.calibrations "
        "lists every probe's source and value; context.tolerance "
        "carries the pair tolerance the loader used. The user must "
        "pick one source explicitly through the loader's conflict "
        "dialog."
    ),
    CiliaScopeErrorCode.CONVENTION_PATTERN_AMBIGUOUS: (
        "More than one registered channel-naming convention's "
        "sibling pattern matches the loaded file's stem. The selector "
        "refuses to pick silently. context.candidates lists the "
        "conflicting convention names; the operator must curate the "
        "registry by narrowing the conflicting patterns to "
        "non-overlapping stems."
    ),
    CiliaScopeErrorCode.UNASSIGNED_CHANNEL_BLOCKED_EXPORT: (
        "A channel file on disk has no role assignment (neither the "
        "annotation manifest's enumeration, a registered convention's "
        "index mapping, nor a user edit in the loader supplied one). "
        "The sample.yaml export refuses rather than writing a package "
        "whose channel order would be inferred at measurement time. "
        "context.unassigned lists the offending channel filenames."
    ),
    CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT: (
        "Two sibling channel TIFFs of the same image carry "
        "calibration values that disagree beyond the parsed encoding "
        "precision shared by their source format. The loader refuses "
        "rather than picking one channel's value silently, because "
        "the disagreement signals either a writer-pipeline bug or a "
        "mis-assembled sibling set. context.channels lists the two "
        "channel paths and the values they reported."
    ),
    CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND: (
        "The sample directory or manifest path supplied on argv "
        "does not exist on the filesystem."
    ),
    CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED: (
        "No registered SampleLoader recognizes the supplied path "
        "set. The napari sample loader pre-filters on file extension "
        "at its open dialog and routes the selected paths through the "
        "loader registry; a script reaches the same registry through "
        "ciliascope io probe. Receiving this code means the per-path "
        "probe found no match; the caller should surface the supplied "
        "paths to the user and ask for a different selection. "
        "context.paths echoes the rejected path set."
    ),
    CiliaScopeErrorCode.LOADER_VALIDATION_FAILED: (
        "A registered SampleLoader recognized the supplied path set, "
        "but rejected its metadata before reading pixels. This is a "
        "caller-fixable input problem such as mismatched sibling TIFF "
        "shapes, inconsistent channel metadata, or another loader "
        "contract violation. context.loader_id identifies the loader "
        "that rejected the paths. A folder prediction gives the same code "
        "to an image whose channel file could not be read (another program "
        "holds it open, this account may not read it, or it was moved "
        "away); that image is recorded as failed, context.image names the "
        "file, and the run goes on to the next image."
    ),
    CiliaScopeErrorCode.SUBCOMMAND_REQUIRED: (
        "A ciliascope verb that requires a sub-verb was invoked with "
        "none. context.verb names the verb; "
        "context.available_subcommands lists the sub-verbs the "
        "consumer can pick from."
    ),
    CiliaScopeErrorCode.INVALID_CLI_ARGUMENT: (
        "A CLI verb or sub-verb that does not exist was named "
        "(context.requested names it and context.available_subcommands "
        "lists those that do), or a selected CLI verb received argv it "
        "cannot act on: a missing required option, an unrecognized flag, a value the "
        "verb cannot interpret, or a named file whose contents "
        "disagree with the flags describing it, such as an image of "
        "the wrong shape, a mask off the image frame, or a file that "
        "is not a TIFF, or a path that does not exist, cannot be "
        "opened, or is not YAML. When the parser itself rejected argv, "
        "context.usage carries the selected surface's one-line usage "
        "string; otherwise the context names the flag, file, or "
        "value at fault and the message says what was expected."
    ),
    CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE: (
        "A model runner was invoked whose runtime is not available "
        "here, or a supervised inference run failed. Consumers should "
        "switch on capabilities.available_model_profiles[].runnable "
        "before submitting; receiving this code means the consumer "
        "submitted anyway. context.runnable_reason quotes the "
        "capabilities-side explanation when the runtime is missing, "
        "and context.failure_kind names the failure when a run "
        "started and did not finish. A folder prediction in which no "
        "image was predicted has failure_kind no_image_predicted and "
        "each image's own code under context.failed_fields. It ends with "
        "this code, or with the images' own code when every image failed "
        "with the same one. A folder prediction that stopped part way for "
        "a reason that is neither a refusal nor an output it could not "
        "write has failure_kind run_stopped and says why in "
        "context.run_error."
    ),
    CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID: (
        "A trained model artifact is missing required files or "
        "manifest provenance, or its files do not match the hashes "
        "recorded in its manifest. The engine rejects the artifact "
        "before running inference so output provenance stays truthful."
    ),
    CiliaScopeErrorCode.OUTPUT_PATH_UNAVAILABLE: (
        "An output path cannot be written because its parent directory "
        "does not exist or is not a directory. The engine rejects this "
        "before expensive work begins where it can. A folder run that "
        "stops part way because a file it writes (a joined table, the run "
        "record, a package) cannot be written also ends with this code: "
        "the result document on stdout and context.run_error say how far "
        "the run got and why, context.run_record names the record, and "
        "context.failure_kind is run_stopped."
    ),
    CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION: (
        "ciliascope measure run rejected an input the user supplied "
        "before any measurement work began (missing profile path, "
        "missing path-provider fixture, fixture missing rows for a "
        "requested sample_id, multi-sample invocation without a "
        "sample_id column, output directory collision, output "
        "already present without --force, malformed fixture, or "
        "any other input-validation failure). context.kind names "
        "the specific violation; additional context fields name "
        "the offending path, sample_id, or value when available."
    ),
    CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY: (
        "The sample package cannot be trusted as written: an on-disk "
        "array (image, mask, or companion mask) no longer matches the "
        "sha256 recorded in the manifest, or the manifest itself is not "
        "valid YAML, is missing a field, or holds a value the package "
        "contract refuses. The message names the fault; context carries "
        "the package path and, for a digest mismatch, the field and "
        "both digests. Re-export the package from its source rather "
        "than editing it by hand."
    ),
    CiliaScopeErrorCode.WORKSPACE_LEDGER_UNREADABLE: (
        "The workspace ledger that records which finalized samples "
        "were exported could not be read, so export cannot tell new "
        "samples from already-delivered ones. context.ledger_path "
        "names the file; repair or remove it before exporting again."
    ),
    CiliaScopeErrorCode.EXPORT_LEDGER_INCOMPLETE: (
        "The export ZIP was written in full but the workspace ledger "
        "did not record the export for every sample it holds. "
        "context.zip_path names the archive and "
        "context.unrecorded_sample_ids the samples the next export "
        "would package again unless the ledger is repaired."
    ),
    CiliaScopeErrorCode.MEASUREMENT_BOOTSTRAP: (
        "Built-in estimator registration is unavailable or "
        "inconsistent. The engine cannot run measurement until the "
        "registry is loadable."
    ),
    CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE: (
        "An estimator failed at execution time on input that was "
        "present and well-shaped. The failure is in the estimator, "
        "not in the input contract. A folder measurement in which no "
        "image was measured also ends with this code, with "
        "context.failure_kind no_image_measured and each image's own "
        "code under context.failed_fields, or with the images' own code "
        "when every image failed with the same one. So does a folder "
        "measurement that stops part way for a reason that is neither a "
        "refusal nor an output it could not write; context.run_error says "
        "why and context.failure_kind is run_stopped."
    ),
    CiliaScopeErrorCode.MODEL_OUTPUT_INVALID: (
        "A model ran and returned output that cannot be used: its result "
        "record lacks a field it must hold, holds a value of the wrong "
        "kind, or names a file that cannot be read. The model ran; the "
        "failure is in what it returned, not in the input or the program. "
        "context.field names the field at fault, context.result_record "
        "the record, and context.runner_id or context.profile_id the model."
    ),
    CiliaScopeErrorCode.TRAINING_JOB_REFUSED: (
        "A training job cannot run as written: the job file is incomplete "
        "or contradictory, a package is not ready to train or changed "
        "since the job was written, the model name is already installed, "
        "the base model is missing or holds other weights than the job "
        "names, or the run folder already holds files. Nothing was "
        "trained and no model was installed. The message lists every "
        "reason."
    ),
    CiliaScopeErrorCode.TRAINING_STOPPED: (
        "A training run was stopped before it finished (Stop, or an "
        "interrupt). context.run_dir names its folder, whose "
        "run_state.yaml says whether it can resume and from which epoch; "
        "context.resumable_from_epoch carries the same."
    ),
    CiliaScopeErrorCode.TRAINING_FAILED: (
        "A training run started and failed: the trainer exited with an "
        "error, wrote nothing for 30 minutes, reached the job's time "
        "limit, or the trained model could not be installed. The message "
        "names the cause and the log that shows it; context.run_dir "
        "names the run folder."
    ),
    CiliaScopeErrorCode.INTERNAL_ERROR: (
        "Catch-all for exceptions that have not been mapped to a "
        "specific code. context.uncaught is true when the dispatcher "
        "wrapped an unrecognized exception; consumers that observe "
        "this should report a bug rather than mask it as a recognized "
        "error category."
    ),
}


class CiliaScopeError(Exception):
    """Public error raised by the ciliascope dispatcher.

    The dispatcher catches this and emits ``code`` / ``message`` /
    ``context`` as YAML on stderr, with the exit code drawn from
    :data:`EXIT_CODE_FOR_ERROR`. Internal raises that should not be
    reported under a public error code keep their original exception
    types and let the dispatcher map them via
    :func:`code_for_exception`.
    """

    def __init__(
        self,
        *,
        code: CiliaScopeErrorCode,
        message: str,
        context: Mapping[str, object] | None = None,
    ) -> None:
        if not isinstance(code, CiliaScopeErrorCode):
            raise TypeError(
                f"code must be a CiliaScopeErrorCode, got {type(code).__name__}"
            )
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        self.code: CiliaScopeErrorCode = code
        self.message: str = message
        self.context: dict[str, Any] = dict(context or {})
        super().__init__(message)

    @property
    def exit_code(self) -> int:
        return EXIT_CODE_FOR_ERROR[self.code]

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "message": self.message,
            "context": dict(self.context),
        }


class InputRefusal(ValueError):
    """The engine refuses caller-fixable input with a sentence written for the user.

    Subclasses ``ValueError`` so existing callers that catch ``ValueError``
    keep working. The distinction matters at display surfaces: an
    ``InputRefusal`` message may be shown to the user verbatim, while a plain
    ``ValueError`` from a library (numpy, tifffile, zarr) carries programmer
    vocabulary and must be translated before display.
    """


def os_error_in_words(error: OSError) -> str:
    """Why the file system refused ``error``'s operation, in a few plain words.

    The system's own text carries a native code and the paths involved,
    and on Windows is in the language of the installation, so it is kept
    for a record or the log and not shown; this is the clause a sentence
    for the person puts in its place.
    """

    if isinstance(error, PermissionError):
        return "another program has it open, or this account may not change it"
    if isinstance(error, FileNotFoundError):
        return "it was no longer there"
    if error.errno == errno.ENOSPC:
        return "the disk is full"
    return "the system refused"


class NucleusRunnerError(RuntimeError):
    """Base class for nucleus-inference runner lookup failures."""


class NucleusRunnerNotInstalled(NucleusRunnerError):
    """A registered nucleus runner cannot be used because dependencies are absent."""

    def __init__(
        self,
        runner_id: str,
        *,
        missing_requirements: tuple[str, ...] = (),
        unavailable_reasons: tuple[str, ...] = (),
    ) -> None:
        self.runner_id = runner_id
        self.missing_requirements = tuple(missing_requirements)
        self.unavailable_reasons = tuple(unavailable_reasons)
        details: list[str] = []
        if self.missing_requirements:
            missing_text = ", ".join(self.missing_requirements)
            details.append(f"missing runtime dependencies: {missing_text}")
        details.extend(self.unavailable_reasons)
        detail_text = "; ".join(details) or "unavailable"
        super().__init__(f"nucleus runner {runner_id!r} is registered but {detail_text}")


class NucleusRunnerUnknown(NucleusRunnerError):
    """A requested nucleus runner id is not registered."""

    def __init__(
        self,
        runner_id: str,
        *,
        registered_runner_ids: tuple[str, ...],
    ) -> None:
        self.runner_id = runner_id
        self.registered_runner_ids = tuple(registered_runner_ids)
        alternatives = ", ".join(self.registered_runner_ids) or "none"
        super().__init__(
            f"nucleus runner {runner_id!r} is not registered; "
            f"registered alternatives: {alternatives}"
        )


def list_error_codes() -> list[dict[str, object]]:
    """Return a list of ``{code, exit_code, description}`` for every member.

    The ``ciliascope errors list`` verb emits this as YAML. A caller reads
    it once at startup and builds its error handling from the result;
    the listing is the single source of truth for which codes a caller
    can expect to see.
    """

    return [
        {
            "code": code.value,
            "exit_code": EXIT_CODE_FOR_ERROR[code],
            "description": _DESCRIPTIONS[code],
        }
        for code in CiliaScopeErrorCode
    ]


def internal_error_for_uncaught(exc: BaseException) -> CiliaScopeError:
    """Wrap an unrecognized exception as the catch-all ``INTERNAL_ERROR``.

    The dispatcher calls this for any exception raised by a verb that
    does not map to a more specific ``CiliaScopeErrorCode`` via
    :func:`code_for_exception`. The ``context.uncaught`` flag is the
    marker that distinguishes a catch-all from an explicitly raised
    ``CiliaScopeError`` whose code happens to be ``INTERNAL_ERROR``.
    """

    return CiliaScopeError(
        code=CiliaScopeErrorCode.INTERNAL_ERROR,
        message=f"unhandled {type(exc).__name__}: {exc}",
        context={
            "uncaught": True,
            "exception_type": type(exc).__name__,
        },
    )


def code_for_exception(exc: BaseException) -> CiliaScopeErrorCode | None:
    """Return the public code for a recognized internal exception, or ``None``.

    The dispatcher uses this to translate the project-internal typed
    exceptions raised by the engine into the public enum. ``None``
    means the exception is not recognized; the dispatcher should fall
    through to :func:`internal_error_for_uncaught`. Imports happen
    lazily so ``errors.py`` itself stays importable in environments
    that lack the heavy runtime dependencies (numpy, zarr, numba).
    """

    integrity_types: tuple[type[BaseException], ...] = ()
    measurement_map: dict[type[BaseException], CiliaScopeErrorCode] = {}
    try:
        from ciliascope.contracts.sample_package_errors import (
            SamplePackageIntegrityError,
        )

        integrity_types = (SamplePackageIntegrityError,)
    except ImportError:
        pass
    try:
        from ciliascope.measurement.estimator_execution import (
            MeasurementBootstrapError,
            MeasurementEndpointError,
            MeasurementEstimatorConfigError,
            MeasurementExecutionFailureError,
            MissingMeasurementInputError,
            UnsupportedMeasurementQuantityError,
        )

        # Order matters: subclasses must be checked before their
        # parents. ``MeasurementEndpointError`` inherits from
        # ``MeasurementRuntimeError`` *and* ``ValueError``; we map it
        # to its specific code rather than folding it into the runtime
        # base.
        measurement_map = {
            UnsupportedMeasurementQuantityError: (
                CiliaScopeErrorCode.UNSUPPORTED_MEASUREMENT_QUANTITY
            ),
            MissingMeasurementInputError: (
                CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT
            ),
            MeasurementEndpointError: CiliaScopeErrorCode.MEASUREMENT_ENDPOINT,
            MeasurementEstimatorConfigError: (
                CiliaScopeErrorCode.MEASUREMENT_ESTIMATOR_CONFIG
            ),
            MeasurementBootstrapError: CiliaScopeErrorCode.MEASUREMENT_BOOTSTRAP,
            MeasurementExecutionFailureError: (
                CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE
            ),
        }
    except ImportError:
        pass

    try:
        from ciliascope.inference.conditioned_cascade_result import CascadeResultInvalid

        if isinstance(exc, CascadeResultInvalid):
            # A model ran and returned a result record that cannot be used.
            return CiliaScopeErrorCode.MODEL_OUTPUT_INVALID
    except ImportError:
        pass

    if integrity_types and isinstance(exc, integrity_types):
        return CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY
    for exc_type, code in measurement_map.items():
        if isinstance(exc, exc_type):
            return code
    if isinstance(exc, InputRefusal):
        # Written for the user, about the user's input: the argv
        # refusal, not an engine failure to report. A bare reader
        # exception is not mapped here: only the verb that resolved a
        # path from argv knows whether the file was the caller's, so
        # each such verb guards its own reads.
        return CiliaScopeErrorCode.INVALID_CLI_ARGUMENT
    return None


__all__ = [
    "CiliaScopeError",
    "CiliaScopeErrorCode",
    "EXIT_CODE_FOR_ERROR",
    "EXIT_INTEGRITY",
    "EXIT_INTERNAL",
    "EXIT_RUNTIME",
    "EXIT_SUCCESS",
    "EXIT_VALIDATION",
    "InputRefusal",
    "NucleusRunnerError",
    "NucleusRunnerNotInstalled",
    "NucleusRunnerUnknown",
    "code_for_exception",
    "internal_error_for_uncaught",
    "list_error_codes",
    "os_error_in_words",
]
