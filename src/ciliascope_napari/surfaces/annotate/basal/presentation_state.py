"""Qt-free basal-body review presentation state."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ciliascope.contracts.basal_body_prediction_recipes import (
    is_model_predicted_base_recipe,
)
from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope.name_lists import some_names
from ciliascope_napari.shared.overlays import review_overlay_primitives as review_overlay


class BasalBodyState(Enum):
    """Closed selected-cilium basal-body decision state."""

    NO_SELECTION = "no_selection"
    PENDING = "pending"
    PLACED = "placed"
    ABSENT = "absent"


@dataclass(frozen=True)
class BasalStatusLine:
    """Pure data for the selected-cilium status line."""

    state: BasalBodyState
    cilium_id_text: str = ""
    decision_text: str = ""
    next_action_text: str = ""
    headline: str = ""


@dataclass(frozen=True)
class BasalIdBadge:
    """Renderable state for one basal-body ID badge."""

    cilium_id: int
    point: tuple[float, ...]
    label: str
    basal_state: str
    badge_treatment: str


@dataclass(frozen=True)
class BasalReviewRow:
    """Renderable state for one basal-body review row."""

    cilium_id: int
    basal_state: str
    review_note: str


@dataclass(frozen=True)
class BasalReviewRowProvider:
    """Qt-free adapter for basal-body review row state."""

    basal_body_annotations: Mapping[int, BasalBodyAnnotation]
    cilium_ids: Iterable[int]
    review_filter: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "basal_body_annotations",
            {
                int(cilium_id): record
                for cilium_id, record in self.basal_body_annotations.items()
            },
        )
        object.__setattr__(
            self,
            "cilium_ids",
            tuple(sorted({int(cilium_id) for cilium_id in self.cilium_ids})),
        )

    def filtered_rows(self, *, sort_id: str | None) -> list[BasalReviewRow]:
        return present_basal_review_rows(
            basal_body_annotations=self.basal_body_annotations,
            cilium_ids=self.cilium_ids,
            review_filter=self.review_filter,
            sort_id=sort_id,
        )

    def needs_review_cilium_ids(self) -> list[int]:
        return [
            int(cilium_id)
            for cilium_id in self.cilium_ids
            if self.review_filter_accepts(self.basal_review_state(int(cilium_id)))
        ]

    def basal_review_state(self, cilium_id: int) -> str:
        return basal_review_state(self.basal_body_annotations.get(int(cilium_id)))

    def review_filter_accepts(self, state: str) -> bool:
        return review_filter_accepts(self.review_filter, state)

    @staticmethod
    def review_note_display(record: BasalBodyAnnotation | None) -> str:
        return review_note_display(record)

    @staticmethod
    def review_state_sort_rank(state: str) -> int:
        return review_state_sort_rank(state)


@dataclass(frozen=True)
class BasalReviewIdOverlayProvider:
    """Qt-free basal-body review ID overlay display state."""

    mask_layer: object | None
    cilium_ids: Iterable[int]
    annotations: Mapping[int, BasalBodyAnnotation]
    cilium_marker_id: str
    cilium_centroids: Mapping[int, Iterable[float]] | None = None
    marker_color_signature: tuple[object, ...] = field(kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "cilium_ids",
            tuple(int(cilium_id) for cilium_id in self.cilium_ids),
        )
        object.__setattr__(
            self,
            "annotations",
            {
                int(cilium_id): record
                for cilium_id, record in self.annotations.items()
            },
        )
        object.__setattr__(
            self,
            "cilium_centroids",
            None
            if self.cilium_centroids is None
            else {
                int(cilium_id): np.asarray(point, dtype=np.float64)
                for cilium_id, point in self.cilium_centroids.items()
            },
        )

    def id_overlay_signature(self) -> tuple[object, ...]:
        return basal_id_overlay_signature(
            mask_layer=self.mask_layer,
            cilium_ids=self.cilium_ids,
            annotations=self.annotations,
            cilium_marker_id=self.cilium_marker_id,
            marker_color_signature=self.marker_color_signature,
        )

    def overlay_points_labels_states(
        self,
    ) -> tuple[list[np.ndarray], list[str], list[str], list[str]]:
        if self.cilium_centroids is None:
            raise ValueError("cilium_centroids are required to build overlay points")
        badges = present_basal_id_badges(
            basal_body_annotations=self.annotations,
            centroids=self.cilium_centroids,
        )
        return (
            [np.asarray(badge.point, dtype=np.float64) for badge in badges],
            [badge.label for badge in badges],
            [badge.basal_state for badge in badges],
            [badge.badge_treatment for badge in badges],
        )

    @staticmethod
    def badge_label(cilium_id: int, state: str) -> str:
        return badge_label(cilium_id, state)

    @staticmethod
    def badge_treatment_for_state(state: str) -> str:
        return badge_treatment_for_state(state)


@dataclass(frozen=True)
class BasalCoverageSummary:
    """Qt-free basal-body review coverage counts."""

    total: int
    annotated: int
    suggested: int
    not_visible: int
    unannotated: int
    has_cilium_mask: bool
    # Of ``suggested``, how many a cilium model's base head predicted rather
    # than the centrosome-channel suggestion.
    model_predicted: int = 0


def is_model_predicted_record(record: BasalBodyAnnotation | None) -> bool:
    """Whether a record is a base point a cilium model predicted, awaiting review."""

    return (
        record is not None
        and record.status == "predicted"
        and is_model_predicted_base_recipe(record.source_recipe_id)
    )


def placing_model_name(profile_id: str) -> str:
    """A placing model's display name, or its recorded id when it is not installed here.

    Resolved on every call: the profile store caches its discovery and drops
    that cache when a trained model is registered, so a model installed or
    replaced while the image is open is named as it is installed now.
    """

    from ciliascope.inference.profiles.model_profile_store import (
        ProfileUnknown,
        resolve_profile,
    )

    try:
        return resolve_profile("cilium", profile_id, include_annotation_assist=True).display_name
    except ProfileUnknown:
        return f"{profile_id} (not installed here)"


def model_points_sentence(
    model_groups: Sequence[tuple[str | None, int]],
    *,
    stain_suggestions: int,
) -> str:
    """The sentence naming who placed the image's model points, or empty.

    It is added to the Suggested filter's tooltip, so whoever reviews the
    points can learn which model placed them. ``model_groups`` pairs each
    placing model's display name with its count, ``None`` standing for
    points a model placed before records named their model; that group is
    said to come from an unrecorded model rather than be credited to any.
    Centrosome-stain suggestions are counted apart.
    """

    groups = [(name, int(count)) for name, count in model_groups if count]
    total = sum(count for _name, count in groups)
    if total == 0:
        return ""

    def who(name: str | None) -> str:
        return name if name is not None else "an unrecorded model"

    noun = "point was" if total == 1 else "points were"
    if len(groups) == 1:
        placed = f"{total} base {noun} predicted by {who(groups[0][0])}"
    else:
        listed = some_names(f"{count} by {who(name)}" for name, count in groups)
        placed = f"{total} base {noun} predicted by cilium models: {listed}"
    sentence = f"{placed}."
    if stain_suggestions:
        more = "more was" if stain_suggestions == 1 else "more were"
        sentence = (
            f"{sentence} {stain_suggestions} {more} suggested from the centrosome channel."
        )
    return sentence


def basal_annotation_signature(
    annotations: Mapping[int, BasalBodyAnnotation],
) -> tuple[tuple[object, ...], ...]:
    """Return overlay-relevant basal annotation identity."""

    return tuple(
        (
            int(cilium_id),
            int(record.cilium_id),
            record.status,
            record.row_px,
            record.col_px,
            record.scope,
            record.source_recipe_id,
        )
        for cilium_id, record in sorted(annotations.items())
    )


def basal_id_overlay_signature(
    *,
    mask_layer: object | None,
    cilium_ids: Iterable[int],
    annotations: Mapping[int, BasalBodyAnnotation],
    cilium_marker_id: str,
    marker_color_signature: tuple[object, ...],
) -> tuple[object, ...]:
    """Return the cache signature for basal-body ID badge overlays.

    ``marker_color_signature`` is the cilium marker's resolved display colour
    from the session preferences, so a colour change re-renders the badges.
    """

    return (
        review_overlay.layer_data_identity(mask_layer),
        tuple(int(value) for value in cilium_ids),
        basal_annotation_signature(annotations),
        marker_color_signature,
    )


def next_basal_action_for(state: BasalBodyState) -> str:
    """Return the accepted next-action copy for a Masks › Basal bodies state."""

    actions = {
        BasalBodyState.NO_SELECTION: "Select a cilium",
        BasalBodyState.PENDING: "",
        BasalBodyState.PLACED: "",
        BasalBodyState.ABSENT: "",
    }
    return actions[state]


def basal_headline_for(
    *,
    state: BasalBodyState,
    cilium_id: int | None,
    record: BasalBodyAnnotation | None,
    has_prerequisites: bool,
) -> str:
    """Return the single-line selected-cilium headline."""

    if not has_prerequisites or state == BasalBodyState.NO_SELECTION:
        return "Select a cilium"
    if state == BasalBodyState.PENDING:
        if is_model_predicted_record(record):
            return f"Cilium {cilium_id} has a model-predicted basal body."
        if record is not None and record.status == "predicted":
            return f"Cilium {cilium_id} has a suggested basal body."
        return f"Cilium {cilium_id} needs a basal body."
    if state == BasalBodyState.PLACED:
        return f"Cilium {cilium_id}: basal body placed."
    if state == BasalBodyState.ABSENT:
        return f"Cilium {cilium_id}: basal body marked not visible."
    return ""


def basal_status_line_for(
    *,
    cilium_id: int | None,
    record: BasalBodyAnnotation | None,
    has_prerequisites: bool,
) -> BasalStatusLine:
    """Return the selected-cilium status-line presentation state."""

    if not has_prerequisites:
        return BasalStatusLine(
            state=BasalBodyState.NO_SELECTION,
            cilium_id_text="",
            decision_text="",
            next_action_text="Resolve prerequisites",
            headline=basal_headline_for(
                state=BasalBodyState.NO_SELECTION,
                cilium_id=cilium_id,
                record=record,
                has_prerequisites=has_prerequisites,
            ),
        )
    state = basal_state_for(cilium_id=cilium_id, record=record)
    if cilium_id is None:
        return BasalStatusLine(
            state=state,
            cilium_id_text="",
            decision_text="",
            next_action_text=next_basal_action_for(state),
            headline=basal_headline_for(
                state=state,
                cilium_id=cilium_id,
                record=record,
                has_prerequisites=has_prerequisites,
            ),
        )
    return BasalStatusLine(
        state=state,
        cilium_id_text=f"Cilium {cilium_id}",
        decision_text=record_status_label(record),
        next_action_text=next_basal_action_for(state),
        headline=basal_headline_for(
            state=state,
            cilium_id=cilium_id,
            record=record,
            has_prerequisites=has_prerequisites,
        ),
    )


def selected_cilium_context_text(status_line: BasalStatusLine) -> str:
    """Return compact selected-cilium copy for the Basal action row.

    Empty while no cilium is selected: the row then has nothing to name.
    """

    if not status_line.cilium_id_text:
        return ""
    state_ids = {
        "unannotated": "unannotated",
        "magenta predicted point": "predicted",
        "model-predicted point": "predicted",
        "annotated point": "annotated",
        "not visible": "not_visible",
    }
    state_id = state_ids.get(status_line.decision_text, status_line.decision_text)
    # The point itself is on the canvas, so the line names the state only.
    state_text = "No point" if state_id == "unannotated" else display_basal_review_state(state_id)
    if not state_text:
        return status_line.cilium_id_text
    return f"{status_line.cilium_id_text}: {state_text[:1].lower()}{state_text[1:]}"


def basal_coverage_summary_for(
    *,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    cilium_ids: Iterable[int],
    has_cilium_mask: bool,
) -> BasalCoverageSummary:
    """Return basal-body review coverage counts for the current mask."""

    if not has_cilium_mask:
        return BasalCoverageSummary(
            total=0,
            annotated=0,
            suggested=0,
            not_visible=0,
            unannotated=0,
            has_cilium_mask=False,
        )
    normalized_cilium_ids = {int(cilium_id) for cilium_id in cilium_ids}
    annotated = 0
    not_visible = 0
    suggested = 0
    model_predicted = 0
    for record in basal_body_annotations.values():
        if record.status == "annotated":
            annotated += 1
        elif record.status == "not_visible":
            not_visible += 1
        elif record.status == "predicted":
            suggested += 1
            if is_model_predicted_record(record):
                model_predicted += 1
    covered_ids = {int(cilium_id) for cilium_id in basal_body_annotations}
    return BasalCoverageSummary(
        total=len(normalized_cilium_ids),
        annotated=annotated,
        suggested=suggested,
        not_visible=not_visible,
        unannotated=max(0, len(normalized_cilium_ids - covered_ids)),
        has_cilium_mask=True,
        model_predicted=model_predicted,
    )


def _plural_points(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _pending_parts(summary: BasalCoverageSummary) -> list[str]:
    """The predicted records awaiting review, each kind named as what made it."""

    stain = summary.suggested - summary.model_predicted
    parts: list[str] = []
    if stain:
        parts.append(f"{stain} suggested")
    if summary.model_predicted:
        parts.append(_plural_points(summary.model_predicted, "model point"))
    return parts


def present_basal_coverage_status(summary: BasalCoverageSummary) -> str:
    """Return the long basal-body coverage status copy."""

    if not summary.has_cilium_mask:
        return "no cilium mask"
    pending = _pending_parts(summary) or ["0 suggested"]
    return (
        f"{summary.annotated} annotated, "
        f"{', '.join(pending)} (pending review), "
        f"{summary.not_visible} not visible, "
        f"{summary.unannotated} unannotated of {summary.total}"
    )


@dataclass(frozen=True)
class PredictedPointWording:
    """What the predicted-point controls are called on this image.

    A centrosome-channel suggestion and a cilium model's base point are
    both predicted records, but a person must be able to tell which they
    are reviewing, so the filter and the batch buttons name the kind
    present: suggestions, model points, or both.
    """

    filter_label: str
    filter_tooltip: str
    accept_label: str
    discard_label: str


def predicted_point_wording(
    *, stain_count: int, model_count: int, has_centrosome_channel: bool
) -> PredictedPointWording:
    """Name the predicted points by the kinds present.

    With no predicted record yet, the kind the image can produce is named:
    suggestions where a centrosome channel binds a recipe, model points
    where it does not.
    """

    stain = stain_count > 0 or (model_count == 0 and has_centrosome_channel)
    model = model_count > 0 or (stain_count == 0 and not has_centrosome_channel)
    if stain and model:
        return PredictedPointWording(
            filter_label="Suggested + model",
            filter_tooltip=(
                "Show cilia with a suggested basal-body point or a point the "
                "cilium model predicted."
            ),
            accept_label="Accept suggested and model points",
            discard_label="Discard suggestions and model points",
        )
    if model:
        return PredictedPointWording(
            filter_label="Model points",
            filter_tooltip="Show cilia with a basal-body point the cilium model predicted.",
            accept_label="Accept model points",
            discard_label="Discard model points",
        )
    return PredictedPointWording(
        filter_label="Suggested",
        filter_tooltip="Show cilia with suggested basal-body points.",
        accept_label="Accept suggested",
        discard_label="Discard suggestions",
    )


def present_basal_short_coverage_summary(summary: BasalCoverageSummary) -> str:
    """Return the compact basal-body review progress copy."""

    if not summary.has_cilium_mask:
        return "Done: 0"
    done = summary.annotated + summary.not_visible
    return f"Done: {done}/{summary.total}"


def basal_review_title_note(summary: BasalCoverageSummary) -> str:
    """The count the folded Basal bodies title carries: "5 to review", or "done".

    The cilia a person still has to look at, the review queue's Open:
    suggested points and cilia with no point. Empty while there are no
    cilia, so the title is the bare name.
    """

    if not summary.has_cilium_mask or summary.total == 0:
        return ""
    to_review = summary.suggested + summary.unannotated
    return f"{to_review} to review" if to_review else "done"


def present_basal_open_queue_summary(summary: BasalCoverageSummary) -> str:
    """Return compact open-queue copy for basal-body review."""

    if not summary.has_cilium_mask:
        return "Open: 0"
    open_count = summary.suggested + summary.unannotated
    if open_count == 0:
        return "Open: 0"
    details: list[str] = _pending_parts(summary)
    if summary.unannotated:
        details.append(f"{summary.unannotated} unassigned")
    return f"Open: {open_count} ({', '.join(details)})"


def basal_state_for(
    *,
    cilium_id: int | None,
    record: BasalBodyAnnotation | None,
) -> BasalBodyState:
    """Return the closed selected-cilium basal-body decision state."""

    if cilium_id is None:
        return BasalBodyState.NO_SELECTION
    if record is None or record.status == "predicted":
        return BasalBodyState.PENDING
    if (
        record.status == "annotated"
        and record.row_px is not None
        and record.col_px is not None
    ):
        return BasalBodyState.PLACED
    if record.status == "not_visible":
        return BasalBodyState.ABSENT
    return BasalBodyState.PENDING


def record_status_label(record: BasalBodyAnnotation | None) -> str:
    """Return the selected-cilium status label for one basal-body record."""

    if record is None:
        return "unannotated"
    if is_model_predicted_record(record):
        return "model-predicted point"
    if record.status == "predicted":
        return "magenta predicted point"
    if record.status == "annotated":
        return "annotated point"
    return record.status.replace("_", " ")


def present_basal_review_rows(
    *,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    cilium_ids: Iterable[int],
    review_filter: str,
    sort_id: str | None,
) -> list[BasalReviewRow]:
    """Return filtered basal-body review rows, optionally sorted."""

    records = {int(cilium_id): record for cilium_id, record in basal_body_annotations.items()}
    rows: list[BasalReviewRow] = []
    for cilium_id in sorted(int(value) for value in cilium_ids):
        record = records.get(cilium_id)
        state = basal_review_state(record)
        if not review_filter_accepts(review_filter, state):
            continue
        rows.append(
            BasalReviewRow(
                cilium_id=cilium_id,
                basal_state=state,
                review_note=review_note_display(record),
            )
        )
    if sort_id is None:
        return rows
    return sort_basal_review_rows(rows, sort_id=sort_id)


def id_label_anchors(labels: np.ndarray, *, margin_px: float = 3.0) -> dict[int, np.ndarray]:
    """Where each cilium's ID label is anchored: just above the cilium.

    The anchor is ``margin_px`` above the top row of the cilium's bounding
    box, at the box's middle column, and the label text rises from it, so the
    label never covers the cilium or a point on it. Display geometry only.
    """

    from scipy import ndimage

    data = np.asarray(labels)
    anchors: dict[int, np.ndarray] = {}
    if data.ndim != 2 or not np.any(data):
        return anchors
    boxes = ndimage.find_objects(data.astype(np.int64, copy=False))
    for index, box in enumerate(boxes, start=1):
        if box is None:
            continue
        rows, cols = box
        anchors[index] = np.array(
            [rows.start - float(margin_px), (cols.start + cols.stop - 1) / 2.0],
            dtype=np.float64,
        )
    return anchors


def present_basal_id_badges(
    *,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    centroids: Mapping[int, Iterable[float]],
) -> list[BasalIdBadge]:
    """Return ordered basal-body ID badge presentation rows."""

    records = {int(cilium_id): record for cilium_id, record in basal_body_annotations.items()}
    badges: list[BasalIdBadge] = []
    for cilium_id in sorted(int(value) for value in centroids):
        state = basal_review_state(records.get(cilium_id))
        badges.append(
            BasalIdBadge(
                cilium_id=cilium_id,
                point=tuple(float(value) for value in centroids[cilium_id]),
                label=badge_label(cilium_id, state),
                basal_state=state,
                badge_treatment=badge_treatment_for_state(state),
            )
        )
    return badges


def badge_label(cilium_id: int, state: str) -> str:
    """Return the visible ID badge label for one basal-body review state."""

    suffix = "✕" if state == "not_visible" else ""
    return f"C{int(cilium_id)}{suffix}"


def badge_treatment_for_state(state: str) -> str:
    """Return the badge treatment id for one basal-body review state."""

    _ = state
    return "text"


def sort_basal_review_rows(
    rows: Iterable[BasalReviewRow],
    *,
    sort_id: str,
) -> list[BasalReviewRow]:
    """Sort basal-body review rows by the requested widget sort id."""

    if sort_id == "id":
        return sorted(rows, key=lambda row: row.cilium_id)
    return sorted(
        rows,
        key=lambda row: (review_state_sort_rank(row.basal_state), row.cilium_id),
    )


def review_state_sort_rank(state: str) -> int:
    """Return the stable default review-row state rank."""

    order = {
        "unannotated": 0,
        "predicted": 1,
        "not_visible": 2,
        "annotated": 3,
    }
    return order.get(state, 99)


def review_filter_accepts(review_filter: str, state: str) -> bool:
    """Return whether a review row state is visible under the filter."""

    if review_filter == "all":
        return True
    if review_filter == "predicted":
        return state == "predicted"
    return state in {"unannotated", "predicted"}


def basal_review_state(record: BasalBodyAnnotation | None) -> str:
    """Return the review state id for one live cilium."""

    if record is None:
        return "unannotated"
    if record.status in {"annotated", "predicted", "not_visible"}:
        return str(record.status)
    return "unannotated"


def display_basal_review_state(state: str) -> str:
    """Return the user-facing review state label."""

    labels = {
        "unannotated": "Unassigned",
        "predicted": "Suggested point",
        "annotated": "Reviewed",
        "not_visible": "Not visible",
    }
    return labels.get(state, state.replace("_", " "))


def display_basal_review_note(note: str) -> str:
    """Return the user-facing secondary review row note.

    Every note :func:`review_note_display` gives is already said by the
    row's state ("Unassigned", "Suggested point", "Model point"), so the
    row carries no second line for it; any other note is shown as written.
    """

    known_notes = {
        "no prediction",
        "pending review",
        "model prediction",
        "not retained",
        "-",
    }
    return "" if note in known_notes else note


def review_note_display(record: BasalBodyAnnotation | None) -> str:
    """Return the secondary review-note text for one basal record."""

    if record is None:
        return "no prediction"
    if is_model_predicted_record(record):
        return "model prediction"
    if record.status == "predicted":
        return "pending review"
    if record.status == "annotated":
        return "-"
    return "-"
