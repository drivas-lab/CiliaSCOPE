"""Execute held-out evaluation stages during a training run: ``baseline``, ``compare``,
and optional ``compare_control``.

Images whose model-input planes appear in the base model's training or selection
lineage are excluded (:func:`excluded_seen_by_base`). Scoring failures still install
the trained model but mark the comparison ``incomplete`` with the reason.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

from ciliascope.contracts.model_lineage import HeldOutSummary, TrainingLineage
from ciliascope.contracts.training_job import TrainingJob
from ciliascope.io.csv_tables import write_csv_rows
from ciliascope.io.yaml_files import read_yaml_document, write_yaml
from ciliascope.runtime.results import SupervisedInferenceError
from ciliascope.training.evaluation.comparison import COMPARISON_IOU, HeldOutComparison, compare_held_out
from ciliascope.training.evaluation.held_out_scoring import (
    ModelScores,
    ScoredModel,
    prediction_settings,
    run_scoring_child,
)
from ciliascope.training.jobs._common import CheckedPackages, ProgressCallback
from ciliascope.training.jobs.run_directory import RunDirectory, write_state
from ciliascope.training.jobs.supervision import TrainingProgress

COMPARISON_FILE = "comparison.yaml"
SCORES_FILE = "held_out_scores.csv"
PREDICTIONS_DIR = "held_out_predictions"
MATCHED_CONTROL_COMPARISON_FILE = "matched_control_comparison.yaml"
MATCHED_CONTROL_SCORES_FILE = "matched_control_held_out_scores.csv"
MATCHED_CONTROL_LABEL = "matched_control"
# The scoring stage's own folder name for the control; the student's is "new".
_CONTROL_SCORING = "control"
_SCORE_COLUMNS = ("sample_id", "image_key", "model", "profile_id", "objects", "annotated", "matched", "false_positives",
                  "false_negatives", "f1", "mask_dice", "mask_cl_dice")


def excluded_seen_by_base(checked: CheckedPackages, base_lineage: TrainingLineage | None) -> tuple[str, ...]:
    """Return held-out image keys, in job order, sharing any model-input plane SHA-256
    with ``base_lineage``'s training or selection planes.
    """

    if base_lineage is None:
        return ()
    seen = set(base_lineage.training_plane_sha256s) | set(base_lineage.selection_plane_sha256s)
    return tuple(s for s in checked.held_out_keys if set(checked.plane_sha256s[s]) & seen)


def _scored_packages(checked: CheckedPackages, excluded: tuple[str, ...]):
    held_out = [s for s in checked.held_out_keys if s not in set(excluded)]
    by_key = checked.by_key()
    return [(by_key[s][0], by_key[s][2]) for s in held_out]


def _scoring_dir(run: RunDirectory, label: str) -> Path:
    return run.work_dir / "held_out" / label


def _record_path(run: RunDirectory, label: str) -> Path:
    return run.work_dir / "held_out" / f"{label}.yaml"


def _score(run: RunDirectory, label: str, model: ScoredModel, packages, *, device: str,
           cancel: threading.Event | None) -> None:
    """Score ``model`` and record the scores, or why there are none, under the run's working tree."""

    record = _record_path(run, label)
    record.parent.mkdir(parents=True, exist_ok=True)
    try:
        scores = ModelScores((), None) if not packages else run_scoring_child(
            model, packages, device=device, work_dir=_scoring_dir(run, label), cancel=cancel)
    except SupervisedInferenceError as error:
        status = error.result.status
        reason = ("stopped before it finished" if status == "cancelled"
                  else f"failed ({status}; log: {error.result.stderr_log_path})")
        write_yaml(record, {"profile_id": model.profile_id, "error": f"scoring the {label} model {reason}"})
        return
    write_yaml(record, {"profile_id": model.profile_id, **scores.to_dict()})


def score_baseline(job: TrainingJob, run: RunDirectory, checked: CheckedPackages, base: ScoredModel | None,
                   excluded: tuple[str, ...], *, progress: ProgressCallback | None,
                   cancel: threading.Event | None) -> None:
    """Score the base model on held-out images once before training, writing
    ``work/held_out/base.yaml`` (or an ``error`` record if scoring stops or fails).

    No-op when nothing is held out, ``base`` is ``None``, or ``base.yaml`` already
    exists.
    """

    if not checked.held_out_keys or base is None or _record_path(run, "base").is_file():
        return
    if progress is not None:
        progress(TrainingProgress(phase="baseline", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="baseline")
    _score(run, "base", base, _scored_packages(checked, excluded), device=job.device, cancel=cancel)


def _read_scores(run: RunDirectory, label: str) -> tuple[ModelScores | None, str | None]:
    record = read_yaml_document(_record_path(run, label))
    if "error" in record:
        return None, record["error"]
    return ModelScores.from_dict(record), None


def _incomplete(detail: str, excluded: tuple[str, ...]) -> HeldOutSummary:
    return HeldOutSummary(status="incomplete", iou_threshold=COMPARISON_IOU,
                          images_excluded_seen_by_base=len(excluded), detail=detail)


def compare_new_model(job: TrainingJob, run: RunDirectory, checked: CheckedPackages, new: ScoredModel,
                      base: ScoredModel | None, excluded: tuple[str, ...], *,
                      progress: ProgressCallback | None, cancel: threading.Event | None) -> HeldOutSummary | None:
    """Score the packed trained model on held-out images, compare against ``base``, and
    write ``comparison.yaml``.

    Clears any prior ``work/held_out/new/`` first. When both sides succeed, writes
    ``held_out_scores.csv`` and copies ``held_out_predictions/<base|new>/``. Returns
    ``None`` if nothing was held out, or an ``incomplete`` summary on scoring error.
    """

    if not checked.held_out_keys:
        return None
    if progress is not None:
        progress(TrainingProgress(phase="compare", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="compare")
    packages = _scored_packages(checked, excluded)
    shutil.rmtree(_scoring_dir(run, "new"), ignore_errors=True)
    _score(run, "new", new, packages, device=job.device, cancel=cancel)
    new_scores, new_error = _read_scores(run, "new")
    base_scores, base_error = (None, None) if base is None else _read_scores(run, "base")
    error = new_error or base_error
    if error is not None:
        write_yaml(run.root / COMPARISON_FILE, {"status": "incomplete", "detail": error,
                                                "excluded_seen_by_base": list(excluded)})
        return _incomplete(error, excluded)
    comparison = compare_held_out(None if base_scores is None else base_scores.scores, new_scores.scores,
                                  base_profile_id=None if base is None else base.profile_id,
                                  excluded_seen_by_base=excluded,
                                  base_unfiltered=None if base_scores is None else base_scores.unfiltered,
                                  new_unfiltered=new_scores.unfiltered)
    _write_records(run, comparison, new, base)
    return comparison.summary()


def _write_records(run: RunDirectory, comparison: HeldOutComparison, new: ScoredModel,
                   base: ScoredModel | None) -> None:
    write_yaml(run.root / COMPARISON_FILE, {"status": "compared", "settings": prediction_settings(new.role),
                                            **comparison.to_dict()})
    rows = []
    for label, model, scores, unfiltered in (("base", base, comparison.base, comparison.base_unfiltered),
                                             ("new", new, comparison.new, comparison.new_unfiltered)):
        if scores is None:
            continue
        rows += _score_rows(label, model, scores, unfiltered)
        _copy_predictions(run, label, label)
    write_csv_rows(run.root / SCORES_FILE, _SCORE_COLUMNS, rows)


def _score_rows(label: str, model: ScoredModel, scores, unfiltered) -> list[dict[str, object]]:
    rows = []
    for objects, group in (("filtered", scores), ("unfiltered", unfiltered or ())):
        for score in group:
            rows.append({"sample_id": score.sample_id, "image_key": score.image_key, "model": label,
                         "profile_id": model.profile_id, "objects": objects, "annotated": score.annotated,
                         "matched": score.matched, "false_positives": score.false_positives,
                         "false_negatives": score.false_negatives,
                         **{name: "" if value is None else value
                            for name, value in (("f1", score.f1), ("mask_dice", score.mask_dice),
                                                ("mask_cl_dice", score.mask_cl_dice))}})
    return rows


def _copy_predictions(run: RunDirectory, scoring_label: str, published_label: str) -> None:
    predictions = _scoring_dir(run, scoring_label) / "predictions"
    destination = run.root / PREDICTIONS_DIR / published_label
    if destination.exists():
        shutil.rmtree(destination)
    if predictions.is_dir():
        shutil.copytree(predictions, destination)


def compare_with_matched_control(job: TrainingJob, run: RunDirectory, checked: CheckedPackages,
                                 student: ScoredModel, control: ScoredModel, excluded: tuple[str, ...], *,
                                 progress: ProgressCallback | None,
                                 cancel: threading.Event | None) -> dict[str, object] | None:
    """Compare the student and matched control on the same held-out images. Record
    scores and predictions on success, an incomplete comparison on scoring failure,
    or return None without held-out images.
    """

    if not checked.held_out_keys:
        return None
    if progress is not None:
        progress(TrainingProgress(phase="compare_control", epoch=None, total_epochs=job.epochs))
    write_state(run, status="running", phase="compare_control")
    shutil.rmtree(_scoring_dir(run, _CONTROL_SCORING), ignore_errors=True)
    _score(run, _CONTROL_SCORING, control, _scored_packages(checked, excluded), device=job.device, cancel=cancel)
    control_scores, control_error = _read_scores(run, _CONTROL_SCORING)
    student_scores, student_error = _read_scores(run, "new")
    error = student_error or control_error
    if error is not None:
        write_yaml(run.root / MATCHED_CONTROL_COMPARISON_FILE, {"status": "incomplete", "detail": error})
        return {"status": "incomplete", "detail": error, "control_profile_id": control.profile_id}
    comparison = compare_held_out(control_scores.scores, student_scores.scores, base_profile_id=control.profile_id,
                                  excluded_seen_by_base=excluded, base_unfiltered=control_scores.unfiltered,
                                  new_unfiltered=student_scores.unfiltered)
    write_yaml(run.root / MATCHED_CONTROL_COMPARISON_FILE, {
        "status": "compared", "settings": prediction_settings(student.role),
        "base_is": "the matched control", "new_is": "the student", **comparison.to_dict()})
    write_csv_rows(run.root / MATCHED_CONTROL_SCORES_FILE, _SCORE_COLUMNS,
                   _score_rows("student", student, comparison.new, comparison.new_unfiltered)
                   + _score_rows(MATCHED_CONTROL_LABEL, control, comparison.base, comparison.base_unfiltered))
    _copy_predictions(run, _CONTROL_SCORING, MATCHED_CONTROL_LABEL)
    summary = comparison.summary()
    interval = summary.f1_difference_interval
    return {
        "status": "compared",
        "control_profile_id": control.profile_id,
        "iou_threshold": summary.iou_threshold,
        "images_scored": summary.images_scored,
        "annotated": summary.annotated,
        "student": {"matched": summary.new_matched, "false_positives": summary.new_false_positives},
        MATCHED_CONTROL_LABEL: {"matched": summary.base_matched, "false_positives": summary.base_false_positives},
        "student_minus_control_f1": summary.f1_difference,
        "student_minus_control_f1_interval": None if interval is None else list(interval),
        # better: the student's per-image F1 exceeds its control's beyond the interval.
        "verdict": summary.verdict,
    }


def read_comparison(run_dir: str | Path) -> dict | None:
    """The run's comparison record as written, or ``None`` when it has none."""

    path = Path(run_dir) / COMPARISON_FILE
    return read_yaml_document(path) if path.is_file() else None


def baseline_line(run_dir: str | Path) -> str | None:
    """The starting model's score on the held-out images, once the run has scored it; ``None`` before."""

    from ciliascope.training.evaluation.comparison import Pooled

    run = RunDirectory(Path(run_dir))
    path = _record_path(run, "base")
    if not path.is_file():
        return None
    scores, error = _read_scores(run, "base")
    if error is not None:
        return f"The starting model could not be scored on the held-out images: {error}"
    pooled = Pooled.of(scores.scores)
    return (f"Starting model on the {len(scores.scores)} held-out images: found {pooled.matched} of "
            f"{pooled.annotated} annotated objects")


def with_comparison(lineage: TrainingLineage, summary: HeldOutSummary | None) -> TrainingLineage:
    """``lineage`` carrying ``summary`` as its held-out comparison; unchanged when ``summary`` is ``None``."""
    from dataclasses import replace

    return lineage if summary is None else replace(lineage, held_out_comparison=summary)



__all__ = [
    "COMPARISON_FILE",
    "PREDICTIONS_DIR",
    "SCORES_FILE",
    "baseline_line",
    "MATCHED_CONTROL_COMPARISON_FILE",
    "MATCHED_CONTROL_LABEL",
    "MATCHED_CONTROL_SCORES_FILE",
    "compare_new_model",
    "compare_with_matched_control",
    "excluded_seen_by_base",
    "read_comparison",
    "score_baseline",
    "with_comparison",
]
