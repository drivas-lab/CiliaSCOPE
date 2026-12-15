"""Prediction scope and measurement outcomes for a folder.

``"all"`` requests another prediction for every field. ``"remaining"``
selects missing or stale predictions, including those for an image
whose other object types are current.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ciliascope.batch.records import NO_PACKAGE_TO_MEASURE
from ciliascope.batch.object_scope import prediction_targets_for_status
from ciliascope.io.folder_run_layout import RUN_RECORD_NAME
from ciliascope.io.source.folder_survey import OME_MULTICHANNELS, PACKED_CHANNELS
from ciliascope.io.yaml_files import read_yaml
from ciliascope.measurement.results_view import record_is_a_prediction_pass

SCOPES = ("remaining", "all")
MEASUREMENT_TERMINAL_STATUSES = frozenset(
    {"complete", "partial", "failed", "cancelled"}
)


def validate_scope(scope: str) -> None:
    """Raise ``ValueError`` if ``scope`` is not in ``SCOPES`` (``"remaining"`` or
    ``"all"``).
    """
    if scope not in SCOPES:
        raise ValueError(
            f"scope must be one of {SCOPES!r}; the single-field path is the "
            f"live predict, not this controller (got {scope!r})"
        )


def prediction_statuses_for_scope(statuses, scope: str) -> tuple:
    """Return all ``statuses`` for ``"all"``, or only those with outstanding prediction
    targets for ``"remaining"``.
    """

    if scope == "all":
        return tuple(statuses)
    return tuple(
        status
        for status in statuses
        if prediction_targets_for_status(status, scope)
    )


def prediction_statuses_for_run(
    session, pairing, *, cilium_runner_kwargs, nucleus_filter, nucleus_inference,
    cilium_length_bounds, annotator, allow_multiple_cilia_per_nucleus=False,
    lookups=None,
) -> tuple:
    """Recompute field prediction completeness against ``pairing`` and the requested run
    parameters, storing the resulting prediction context on ``session.store``.

    Returns ``session.store.statuses()`` unchanged if ``pairing`` is not a
    ``ModelPairing``. Keeps each packaged image's own ``object_cardinality`` (using
    ``allow_multiple_cilia_per_nucleus`` only when unset), leaves unplanned fields to
    their own records, and reuses ``lookups`` when its pairing matches.
    """
    from dataclasses import replace
    from ciliascope.batch.model_pairing import ModelPairing
    from ciliascope.batch.predict import PairingLookups, prediction_settings_for_job
    from ciliascope.batch.records import _field_input_settings
    from ciliascope.contracts.sample_package import object_cardinality_for_multiciliated

    if not isinstance(pairing, ModelPairing):
        return session.store.statuses()
    parameters = dict(cilium_runner_kwargs=cilium_runner_kwargs,
        nucleus_filter=nucleus_filter, nucleus_inference=nucleus_inference,
        cilium_length_bounds=cilium_length_bounds)
    jobs = {job.sample_id: job for plan in (session.preflight or ()) for job in plan.jobs}
    requested = {}
    package_settings = {}
    if lookups is None or lookups.pairing != pairing:
        lookups = PairingLookups(pairing)
    with session.store.statuses_read_once():
        rows = session.store.statuses()
        for row in rows:
            job = jobs.get(row.sample_id)
            # An image the folder's plan does not hold has no requested
            # settings; it is decided on what its own record states.
            if job is not None:
                requested[row.sample_id] = prediction_settings_for_job(
                    job, pairing, lookups=lookups, **parameters,
                )
                package_settings[row.sample_id] = {
                    'channels': _field_input_settings(job, hash_sources=False)['channels'],
                    # A found image keeps the type its package declares, as
                    # in the run; the folder setting applies to the rest.
                    'object_cardinality': (
                        session.store.package_object_cardinality(row.sample_id)
                        or object_cardinality_for_multiciliated(allow_multiple_cilia_per_nucleus)
                    ),
                }
        for row in rows:
            settings = requested.get(row.sample_id)
            if settings and settings['cilium'].get('depends_on_nuclei') and not pairing.uses_conditioned_cascade:
                settings['cilium']['nucleus_prior_revision'] = row.nucleus_revision
        session.store.set_prediction_context(
            requested, cilium_depends_on_nuclei=lookups.depends_on_nuclei(),
            coupled=pairing.uses_conditioned_cascade,
            package_settings_by_id=package_settings,
        )
        result = []
        for row in session.store.statuses():
            result.append(replace(row, prediction_complete=not prediction_targets_for_status(row)))
        return tuple(result)


def prediction_skip_sample_ids(statuses, scope: str) -> list:
    """Return ``sample_id`` values with no outstanding prediction targets when ``scope
    == "remaining"``, or ``[]`` for ``"all"``.
    """

    return (
        [
            status.sample_id
            for status in statuses
            if not prediction_targets_for_status(status, scope)
        ]
        if scope == "remaining"
        else []
    )


def is_packed_cohort(session: object) -> bool:
    """Return ``True`` when ``session.survey.convention`` is ``PACKED_CHANNELS``."""
    survey = getattr(session, "survey", None)
    return getattr(survey, "convention", None) is PACKED_CHANNELS


def uses_declared_plane_bindings(session: object) -> bool:
    """Return ``True`` when ``session.survey.convention`` is ``PACKED_CHANNELS`` or
    ``OME_MULTICHANNELS``.
    """
    survey = getattr(session, "survey", None)
    return getattr(survey, "convention", None) in (
        PACKED_CHANNELS,
        OME_MULTICHANNELS,
    )


def recorded_measurement_terminal_status(result_dir: Path) -> str | None:
    """Return the recognised measurement ``terminal_status`` from
    ``result_dir/batch_run.yaml``, or ``None`` if absent, unreadable or from a
    prediction pass.
    """

    record_path = result_dir / RUN_RECORD_NAME
    if not record_path.is_file():
        return None
    try:
        record = read_yaml(record_path)
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(record, dict) or record_is_a_prediction_pass(record):
        # The status of a prediction pass says nothing of a measurement.
        return None
    status = record.get("terminal_status")
    return status if status in MEASUREMENT_TERMINAL_STATUSES else None


def measurement_terminal_status(summary) -> str:
    """Return ``summary.terminal_status`` when it is in
    ``MEASUREMENT_TERMINAL_STATUSES``, otherwise ``"failed"``.
    """

    terminal_status = getattr(summary, "terminal_status", None)
    if terminal_status not in MEASUREMENT_TERMINAL_STATUSES:
        terminal_status = "failed"
    return terminal_status


def prediction_failure_message(summary) -> str | None:
    """Format the failure count and first failed field from a prediction summary, or
    return ``None`` when no field failed.
    """

    failed = tuple(getattr(summary, "failed", ()))
    if not failed:
        return None
    first = failed[0]
    count = len(failed)
    image_word = "image" if count == 1 else "images"
    sample_id = getattr(first, "sample_id", "unknown image")
    detail = getattr(first, "error_message", None) or "prediction failed"
    return (
        f"Prediction failed in {count} {image_word}. "
        f"First failure: {sample_id}: {detail}"
    )


def measurement_problem_message(terminal_status: str, summary) -> str | None:
    """Format a user-facing summary for a failed or partial measurement run, or return
    ``None`` for complete, cancelled, or mask-only partial runs.

    Reports the failure count and first failed field when present, otherwise directs
    the user to the result folder.
    """

    if terminal_status == "cancelled" or terminal_status == "complete":
        return None
    failed = tuple(getattr(summary, "failed", ()))
    if failed:
        first = failed[0]
        count = len(failed)
        image_word = "image" if count == 1 else "images"
        sample_id = getattr(first, "sample_id", "unknown image")
        detail = getattr(first, "error_message", None) or "measurement failed"
        return (
            f"Measurement failed in {count} {image_word}. "
            f"First failure: {sample_id}: {detail}"
        )
    if terminal_status == "failed":
        return "Measurement failed. The result folder says why; measure again after fixing it."
    if measurement_no_masks_count(terminal_status, summary):
        return None
    return "Measurement partly finished. The result folder names the images left out; measure again to retry them."


def measurement_no_masks_count(terminal_status: str, summary) -> int:
    """Return the number of skipped fields when ``terminal_status == "partial"`` and
    every gap is a missing package (``NO_PACKAGE_TO_MEASURE``), otherwise ``0``.
    """

    skipped = tuple(getattr(summary, "skipped", ()))
    only_skips_without_masks = (
        terminal_status == "partial"
        and bool(skipped)
        and not getattr(summary, "failed", ())
        and not getattr(summary, "incomplete_fields", ())
        and not getattr(summary, "unreadable_fields", ())
        and not getattr(summary, "uncalibrated_fields", ())
        and not getattr(summary, "calibration_conflict_fields", ())
        and all(
            getattr(outcome, "error_message", None) == NO_PACKAGE_TO_MEASURE
            for outcome in skipped
        )
    )
    return len(skipped) if only_skips_without_masks else 0


def measurement_problem_message_for_coverage(terminal_status: str, coverage) -> str | None:
    """Build a measurement problem message from recorded run coverage by adapting
    ``coverage.unmeasured`` into failed and skipped outcomes.
    """

    unmeasured = tuple(getattr(coverage, "unmeasured", ()))

    class _RecordedRun:
        failed = tuple(
            _RecordedOutcome(field.sample_id, field.reason)
            for field in unmeasured
            if field.status == "failed"
        )
        skipped = tuple(
            _RecordedOutcome(field.sample_id, field.reason)
            for field in unmeasured
            if field.status != "failed"
        )

    return measurement_problem_message(terminal_status, _RecordedRun())


class _RecordedOutcome:
    """A planned field the run record names as not measured, with its reason."""

    def __init__(self, sample_id: str, error_message: str | None) -> None:
        self.sample_id = sample_id
        self.error_message = error_message
