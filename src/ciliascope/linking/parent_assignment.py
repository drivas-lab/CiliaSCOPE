"""Cilium-to-nucleus parent links: proximity assignment and its rules.

Each cilium instance is assigned the nucleus whose labelled support is
nearest to any pixel in the cilium's own labelled support; a cilium gets
``None`` as its parent when the image has no nucleus or, under an optional
distance cap, when every nucleus lies beyond it. The module also holds the
rules applied to those links: the confidence classifier that auto-confirms
or flags a predicted link, the one-cilium-per-nucleus cardinality policy
for predicted and manual links, and the single writer that turns the
rule's outcome into link records. A folder run and the napari link tool
both write their records through that writer.

The distance cap is applied to nearest mask support rather than to the
cilium centroid, so long cilia that visibly approach a nucleus are not
rejected merely because their centroid lies far away.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.errors import InputRefusal
from ciliascope.numerics.nucleus import proximity as _proximity

if TYPE_CHECKING:
    from ciliascope.contracts.sample_package import ParentLink


class NucleusOutlineUnusable(InputRefusal):
    """An accepted nucleus outline the proximity vote cannot measure distances to.

    ``nucleus_id`` names the nucleus; the message is one plain sentence a
    person can be shown as it stands. The subclasses tell the cases apart.
    """

    def __init__(self, nucleus_id: int, sentence: str) -> None:
        super().__init__(sentence)
        self.nucleus_id = int(nucleus_id)
        self.sentence = sentence


class NucleusOutlineEmpty(NucleusOutlineUnusable):
    """The outline holds no pixel, so there is no nucleus to measure a distance to."""

    def __init__(self, nucleus_id: int) -> None:
        super().__init__(
            nucleus_id, f"The outline of nucleus {int(nucleus_id)} is empty."
        )


class NucleusOutlineWrongSize(NucleusOutlineUnusable):
    """The outline is not drawn on a canvas the size of the image."""

    def __init__(
        self,
        nucleus_id: int,
        outline_shape: tuple[int, ...],
        image_shape: tuple[int, int],
    ) -> None:
        if len(outline_shape) == 2:
            outline = f"{outline_shape[0]} by {outline_shape[1]} pixels"
        else:
            outline = f"{len(outline_shape)}-dimensional"
        super().__init__(
            nucleus_id,
            f"The outline of nucleus {int(nucleus_id)} is {outline}, but the image "
            f"is {image_shape[0]} by {image_shape[1]} pixels.",
        )
        self.outline_shape = tuple(int(n) for n in outline_shape)
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))


class NucleusOutlineNotAMask(NucleusOutlineUnusable):
    """The outline holds values other than inside and outside the nucleus."""

    def __init__(self, nucleus_id: int) -> None:
        super().__init__(
            nucleus_id,
            f"The outline of nucleus {int(nucleus_id)} is not a mask: it holds values "
            "other than inside and outside the nucleus.",
        )


@dataclass(frozen=True)
class ProximityAssignmentDiagnostic:
    """Per-cilium proximity outcome with the two-nearest distances.

    ``parent_nucleus_id`` is the nucleus the cilium was assigned to, or
    ``None`` when no nucleus is within ``max_distance_px``.
    ``distance_best_px`` is the distance from the cilium footprint to
    the assigned nucleus (``None`` iff parent is ``None``).
    ``distance_second_best_px`` is the distance to the next-closest
    nucleus within the same cap; ``None`` when fewer than two nuclei
    are within the cap. The bootstrap classifier uses both distances
    to decide whether the proximity assignment is a clear winner
    (auto-confirmed) or ambiguous (flagged).
    """

    parent_nucleus_id: int | None
    distance_best_px: float | None
    distance_second_best_px: float | None


# Bootstrap-classifier constants. The best-vs-second-best distance ratio below
# tau_margin auto-confirms the predicted parent-link; above tau it flags.
# eps_cap reserves a 10% strip on the inside edge of the distance cap so
# candidates the cap would barely admit are surfaced for review rather than
# auto-confirmed.
BOOTSTRAP_TAU_MARGIN = 0.5
BOOTSTRAP_EPS_CAP = 0.1


@dataclass(frozen=True)
class BootstrapClassification:
    """Auto-confirmed vs flagged verdict for one bootstrap record."""

    parent_nucleus_id: int | None
    confidence: str  # "auto_confirmed" | "flagged"


def classify_bootstrap_record(
    diagnostic: ProximityAssignmentDiagnostic,
    *,
    distance_cap_px: float,
    tau_margin: float = BOOTSTRAP_TAU_MARGIN,
    eps_cap: float = BOOTSTRAP_EPS_CAP,
) -> BootstrapClassification:
    """Decide whether a proximity-bootstrap record is auto-confirmed or flagged.

    Auto-confirm requires three things: a candidate in cap, a clear
    second-best candidate also in cap with best-to-second-best distance
    ratio at or below ``tau_margin``, and the best candidate strictly
    inside the cap by at least ``eps_cap * distance_cap_px``. Any other
    case flags.

    Returns the parent nucleus id together with the verdict. When there
    is no candidate at all, the parent id is None (orphan-candidate
    suggestion); when there is a candidate but it is borderline by any
    rule, the parent id is preserved and the verdict is flagged.
    """

    parent = diagnostic.parent_nucleus_id
    d_best = diagnostic.distance_best_px
    d_second = diagnostic.distance_second_best_px
    cap = float(distance_cap_px)
    cap_cutoff = cap * (1.0 - float(eps_cap))

    if parent is None or d_best is None:
        return BootstrapClassification(None, "flagged")
    if d_best > cap_cutoff:
        return BootstrapClassification(parent, "flagged")
    if d_second is None:
        return BootstrapClassification(parent, "flagged")
    if d_second == 0.0:
        # d_best == d_second == 0: two candidates tied at distance 0
        # (cilium footprint overlapping or touching both, or both
        # nucleus masks coincident on the cilium pixel). Lowest id
        # wins the assignment but the classifier flags the record so
        # the annotator can resolve the tie. Non-zero d_best with
        # zero d_second cannot arise from a sorted ascending list.
        return BootstrapClassification(parent, "flagged")
    if d_best / d_second > float(tau_margin):
        return BootstrapClassification(parent, "flagged")
    return BootstrapClassification(parent, "auto_confirmed")


def nucleus_cardinality_losers(
    assignments: Mapping[int, int | None],
    distances_px: Mapping[int, float | None],
    *,
    allow_multiple: bool,
) -> set[int]:
    """Return the cilium ids to demote so each nucleus parents one cilium.

    Primary cilia are solitary, so by default a nucleus parents at most
    one cilium. When ``allow_multiple`` is ``True`` (a declared
    multiciliated object type) the constraint is lifted and the returned
    set is empty.

    Otherwise, cilia are grouped by the nucleus they are assigned to
    (cilia with no parent are ignored). For every nucleus claimed by more
    than one cilium, the nearest cilium keeps the parent and the rest are
    returned as losers. Nearness is the cilium's distance to that nucleus
    in ``distances_px``; ties (and cilia whose distance is unknown)
    break by lowest cilium id so the resolution is deterministic. A
    missing distance ranks after every known distance.
    """

    if allow_multiple:
        return set()

    by_nucleus: dict[int, list[int]] = {}
    for cilium_id, nucleus_id in assignments.items():
        if nucleus_id is None:
            continue
        by_nucleus.setdefault(int(nucleus_id), []).append(int(cilium_id))

    losers: set[int] = set()
    for cilium_ids in by_nucleus.values():
        if len(cilium_ids) < 2:
            continue

        def _rank(cilium_id: int) -> tuple[float, int]:
            distance = distances_px.get(cilium_id)
            distance = float("inf") if distance is None else float(distance)
            return (distance, cilium_id)

        winner = min(cilium_ids, key=_rank)
        losers.update(cid for cid in cilium_ids if cid != winner)
    return losers


def predicted_cardinality_demotions(
    assignments: Mapping[int, int | None],
    distances_px: Mapping[int, float | None],
    *,
    held_nuclei: Iterable[int],
    locked_cilium_ids: Iterable[int],
    allow_multiple: bool,
) -> set[int]:
    """Predicted cilia to demote so each nucleus parents one cilium.

    The proximity predictor votes each cilium to its nearest nucleus
    independently, so two cilia can claim the same nucleus. This resolves
    that against the records the run leaves in place rather than the raw
    geometric votes:

    - ``locked_cilium_ids`` are cilia whose record the run does not
      replace: always a human decision (an annotator link or an explicit
      orphan), and every existing record when the run only fills in
      cilia that have none. Their predicted vote is never written, so
      they never enter the contest and are never demoted.
    - ``held_nuclei`` are the nuclei those kept records name. A
      predicted cilium that votes for one of them is demoted outright,
      because the kept record holds the nucleus.
    - Among the remaining predicted votes, each nucleus keeps its nearest
      cilium (:func:`nucleus_cardinality_losers`) and the rest are demoted.

    Returns the cilium ids to demote (the positive vote is withdrawn).
    When ``allow_multiple`` is ``True`` (a declared multiciliated object
    type), the constraint is lifted and the set is empty.
    """

    if allow_multiple:
        return set()

    held = {int(nucleus_id) for nucleus_id in held_nuclei}
    locked = {int(cilium_id) for cilium_id in locked_cilium_ids}

    demotions: set[int] = set()
    contest: dict[int, int] = {}
    for cilium_id, nucleus_id in assignments.items():
        normalized_id = int(cilium_id)
        if normalized_id in locked or nucleus_id is None:
            continue
        if int(nucleus_id) in held:
            demotions.add(normalized_id)
            continue
        contest[normalized_id] = int(nucleus_id)

    contest_distances = {cilium_id: distances_px.get(cilium_id) for cilium_id in contest}
    demotions |= nucleus_cardinality_losers(
        contest, contest_distances, allow_multiple=False
    )
    return demotions


@dataclass(frozen=True)
class ManualParentLinkCardinality:
    """Outcome of a manual parent assignment under the one-per-nucleus policy.

    ``blocking_reviewed_holder`` is the cilium id whose human-reviewed link
    already holds the target nucleus and therefore refuses the new manual
    assignment (``None`` when nothing refuses it). ``displaced_predictions``
    are the cilium ids whose advisory machine links held the target nucleus
    and must give it up so the annotator's click takes the nucleus; each then
    gets the record the proximity rule writes for it with the annotator's
    link in place. The two outcomes are mutually exclusive: a reviewed holder
    refuses and nothing is displaced; otherwise the machine holders displace.
    """

    blocking_reviewed_holder: int | None
    displaced_predictions: tuple[int, ...]


def resolve_manual_parent_link_cardinality(
    links: Mapping[int, "ParentLink"],
    *,
    assigning_cilium_id: int,
    target_nucleus_id: int,
    allow_multiple: bool,
) -> ManualParentLinkCardinality:
    """Resolve a manual parent assignment against the one-per-nucleus policy.

    When a primary cilium is hand-linked to a nucleus, that nucleus may
    already be held by another cilium. Primary cilia are solitary, so by
    default a nucleus parents one cilium and the conflict must resolve in
    favour of committed annotator intent:

    - A *human-reviewed* holder (an annotator link or explicit orphan claim)
      keeps the nucleus: the new manual assignment is refused and the
      blocking holder is named (the lowest id when several qualify, for a
      deterministic message).
    - Otherwise the holders are advisory machine predictions; the annotator's
      click overrides them, so they are returned to have their link
      removed and derived again (normally a withdrawn parent, which the
      export gate treats as unresolved biology until a person decides).

    The assigning cilium itself is never treated as a holder. When
    ``allow_multiple`` is ``True`` (a declared multiciliated object type),
    the nucleus may parent many cilia, so nothing blocks and nothing is
    displaced.
    """

    from ciliascope.contracts.sample_package import is_human_reviewed_parent_link

    if allow_multiple:
        return ManualParentLinkCardinality(
            blocking_reviewed_holder=None, displaced_predictions=()
        )

    holders = [
        int(cilium_id)
        for cilium_id, held in links.items()
        if held.parent_nucleus_id is not None
        and int(held.parent_nucleus_id) == int(target_nucleus_id)
        and int(cilium_id) != int(assigning_cilium_id)
    ]
    reviewed_holders = [
        cilium_id
        for cilium_id in holders
        if is_human_reviewed_parent_link(links[cilium_id])
    ]
    if reviewed_holders:
        return ManualParentLinkCardinality(
            blocking_reviewed_holder=min(reviewed_holders),
            displaced_predictions=(),
        )
    return ManualParentLinkCardinality(
        blocking_reviewed_holder=None,
        displaced_predictions=tuple(sorted(holders)),
    )


def assign_parents_by_proximity(
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    *,
    max_distance_px: float | None = None,
) -> dict[int, int | None]:
    """Return {cilium_id: parent_nucleus_id or None} for each cilium.

    Cilium and nucleus ids are read from the non-zero labels of the
    two masks. Distance is Euclidean in pixel coordinates between the
    cilium footprint and the nearest labelled nucleus pixel. When
    multiple nuclei are exactly equidistant, the lowest nucleus id wins
    so the function is deterministic.

    When ``max_distance_px`` is set, cilia whose nearest nucleus
    support is farther than this threshold are assigned ``None``
    (orphan) instead of the distant nucleus.

    Thin wrapper over :func:`assign_parents_by_proximity_with_diagnostics`
    that drops the per-cilium best/second-best distance reporting.
    """

    return {
        cilium_id: record.parent_nucleus_id
        for cilium_id, record in assign_parents_by_proximity_with_diagnostics(
            cilium_mask, nucleus_mask, max_distance_px=max_distance_px
        ).items()
    }


def assign_parents_by_proximity_with_diagnostics(
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    *,
    max_distance_px: float | None = None,
) -> dict[int, ProximityAssignmentDiagnostic]:
    """Return per-cilium proximity records with best and second-best distances.

    For every cilium id in ``cilium_mask`` the returned record carries
    the assigned nucleus id (``None`` when no nucleus is in cap), the
    distance to that nucleus in pixels, and the distance to the
    next-closest nucleus also within ``max_distance_px``. The bootstrap
    classifier uses the ratio of best-to-second-best to decide between
    auto-confirmed and flagged predicted parent-links.

    When ``max_distance_px`` is ``None`` every nucleus is in scope, so
    ``distance_second_best_px`` is the distance to the second-closest
    nucleus in the image. With a cap, only nuclei whose minimum
    distance to the cilium footprint is at or below the cap count
    toward best and second-best; everything else is treated as outside
    the candidate set.

    Ties on the nearest distance are broken by lowest nucleus id, so
    the assignment is deterministic. The second-best slot is the next
    nucleus by distance (or the next id when distances tie further).
    """

    cilium_mask = np.asarray(cilium_mask)
    nucleus_mask = np.asarray(nucleus_mask)

    records = _proximity.assign_parents_by_proximity_with_diagnostics(
        cilium_mask.astype(np.int64, copy=False),
        nucleus_mask.astype(np.int64, copy=False),
        None if max_distance_px is None else float(max_distance_px),
    )
    return {
        int(record["cilium_id"]): ProximityAssignmentDiagnostic(
            parent_nucleus_id=(
                None
                if record["parent_nucleus_id"] is None
                else int(record["parent_nucleus_id"])
            ),
            distance_best_px=record["distance_best_px"],
            distance_second_best_px=record["distance_second_best_px"],
        )
        for record in records
    }


def assign_parents_by_proximity_to_nucleus_objects(
    cilium_mask: np.ndarray,
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    max_distance_px: float | None = None,
) -> dict[int, int | None]:
    """Assign cilia to accepted nucleus object masks by nearest support.

    ``nucleus_object_masks`` must already be filtered to accepted
    object records. Distance is computed against each stored boolean
    object mask, not against the lossy compatibility projection. Ties
    on the nearest distance are broken by lowest nucleus id, mirroring
    the flat-mask path; the resulting record carries ``d_best ==
    d_second_best`` so the bootstrap classifier flags it for review.

    Thin wrapper over
    :func:`assign_parents_by_proximity_to_nucleus_objects_with_diagnostics`
    that drops the per-cilium best/second-best distance reporting.
    """

    return {
        cilium_id: record.parent_nucleus_id
        for cilium_id, record in (
            assign_parents_by_proximity_to_nucleus_objects_with_diagnostics(
                cilium_mask, nucleus_object_masks, max_distance_px=max_distance_px,
            ).items()
        )
    }


def assign_parents_by_proximity_to_nucleus_objects_with_diagnostics(
    cilium_mask: np.ndarray,
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    max_distance_px: float | None = None,
) -> dict[int, ProximityAssignmentDiagnostic]:
    """Object-mask variant of the diagnostics function.

    Identical shape to :func:`assign_parents_by_proximity_with_diagnostics`
    except the candidate nuclei come from boolean object masks rather
    than a flat label image. The distance is the exact Euclidean
    separation between the cilium footprint and the nearest pixel of each
    nucleus object, computed by enumerating each object's inner
    boundary pixels and taking the minimum pairwise distance, with a
    bounding-box gap cull skipping nuclei that cannot fall within
    ``max_distance_px``. This reuses the same boundary-enumeration core as
    the flat-mask path, so the two paths agree on the same geometry.

    Input validation (dtype, shape, non-emptiness, and single-connected-
    component structure) stays in Python via
    :func:`_normalized_nucleus_object_masks`; the normalized masks are
    marshalled to ``(id, ndarray)`` pairs and handed to
    :func:`ciliascope.numerics.nucleus.proximity.assign_parents_by_proximity_to_objects_with_diagnostics`.

    Ties on the nearest distance are handled identically to the flat
    path: lowest nucleus id wins, the record carries ``d_best ==
    d_second_best``, and the bootstrap classifier flags it.
    """

    cilium_mask = np.asarray(cilium_mask)
    if cilium_mask.ndim != 2:
        raise ValueError(f"cilium mask must be 2-D, got {cilium_mask.shape}")

    canvas_shape = (int(cilium_mask.shape[0]), int(cilium_mask.shape[1]))
    normalized_masks = _normalized_nucleus_object_masks(
        nucleus_object_masks,
        expected_shape=canvas_shape,
    )
    nucleus_objects = [
        (int(nucleus_id), bbox.to_full_canvas())
        for nucleus_id, bbox in normalized_masks
    ]

    records = _proximity.assign_parents_by_proximity_to_objects_with_diagnostics(
        cilium_mask.astype(np.int64, copy=False),
        nucleus_objects,
        None if max_distance_px is None else float(max_distance_px),
    )
    return {
        int(record["cilium_id"]): ProximityAssignmentDiagnostic(
            parent_nucleus_id=(
                None
                if record["parent_nucleus_id"] is None
                else int(record["parent_nucleus_id"])
            ),
            distance_best_px=record["distance_best_px"],
            distance_second_best_px=record["distance_second_best_px"],
        )
        for record in records
    }


def _normalized_nucleus_object_masks(
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray],
    *,
    expected_shape: tuple[int, int],
) -> tuple[tuple[int, BBoxMask], ...]:
    """Return BBoxMask views of the nucleus object masks sorted by id.

    Accepts either ``BBoxMask`` (passed through after a canvas-shape
    check) or ``np.ndarray`` (converted via
    :meth:`BBoxMask.from_full_canvas`, which validates dtype, shape,
    non-emptiness, and single-connected-component structure).

    An outline that is not boolean raises :class:`NucleusOutlineNotAMask`,
    one of another size than the cilium mask (or not 2-D)
    :class:`NucleusOutlineWrongSize`, and one with no pixel
    :class:`NucleusOutlineEmpty`; each names the nucleus.
    """

    normalized: list[tuple[int, BBoxMask]] = []
    for raw_id, raw_mask in sorted(
        nucleus_object_masks.items(),
        key=lambda item: int(item[0]),
    ):
        nucleus_id = int(raw_id)
        if nucleus_id < 1:
            raise ValueError(f"nucleus object ids must be >= 1, got {nucleus_id}")
        if isinstance(raw_mask, BBoxMask):
            if raw_mask.canvas_shape != expected_shape:
                raise NucleusOutlineWrongSize(
                    nucleus_id, tuple(raw_mask.canvas_shape), expected_shape
                )
            normalized.append((nucleus_id, raw_mask))
            continue
        array = np.asarray(raw_mask)
        if array.dtype != np.bool_:
            raise NucleusOutlineNotAMask(nucleus_id)
        if array.ndim != 2 or tuple(array.shape) != expected_shape:
            raise NucleusOutlineWrongSize(nucleus_id, tuple(array.shape), expected_shape)
        if not np.any(array):
            raise NucleusOutlineEmpty(nucleus_id)
        bbox = BBoxMask.from_full_canvas(
            np.ascontiguousarray(array, dtype=np.bool_),
            canvas_shape=expected_shape,
        )
        normalized.append((nucleus_id, bbox))
    return tuple(normalized)


DEFAULT_MAX_PARENT_LINK_DISTANCE_UM = 10.0
"""Distance cap for proximity parent prediction, in micrometres.

The napari link tool and a folder run read the same value so a
field linked in the plugin and a field linked in a batch use one rule.
The distance is measured from a cilium's nearest pixel to the nearest
nucleus pixel; a cilium whose nearest nucleus lies farther than the cap
is recorded as a flagged orphan candidate rather than assigned a
distant parent.

The value is measured, not assumed. On 234 annotated fields (4138
person-checked cilia, 175 of them orphans) the F1 of calling a cilium an
orphan when its nearest nucleus lies beyond the cap is nearly flat
between about 6.5 um (0.660) and 10 um (0.623). 10 um is the end of that
range with the fewest wrong orphan proposals: 2 among the 3963 parented
cilia, while 80 of the 175 orphans are found. About half of the
annotated orphans lie within 10 um of a nucleus the annotator rejected
as their parent, so no distance cap finds them; they are left to the
annotator's review of the proposed links.
"""


def proximity_parent_link_records(
    diagnostics: Mapping[int, ProximityAssignmentDiagnostic],
    *,
    max_distance_px: float | None,
    allow_multiple_cilia_per_nucleus: bool = False,
    kept_links: Mapping[int, "ParentLink"] | None = None,
) -> tuple["ParentLink", ...]:
    """Turn per-cilium proximity results into the link records the rule writes.

    This is the one place the proximity rule's outcome becomes records.
    A folder run and the napari link tool both call it, so the same masks
    under the same distance cap and object type give the same records
    whichever of them proposed the links.

    Each cilium in ``diagnostics`` votes for its nearest nucleus within
    ``max_distance_px``, the vote is classified auto-confirmed or flagged
    by the bootstrap rule, and the one-cilium-per-nucleus constraint
    withdraws the parent from all but the nearest claimant of a contested
    nucleus. Three kinds of record come out, and they mean different
    things:

    - A cilium with a parent carries
      ``assignment_source="proximity_predicted"`` with its confidence.
    - A cilium whose search found no nucleus inside the cap carries the
      same source with no parent and ``flagged`` confidence: its
      parentage is still open, and measurement reports it as unresolved
      rather than as an orphan.
    - A cilium that was assigned a parent and lost it to the cardinality
      rule carries ``assignment_source="proximity_predicted_demoted"``
      with no parent and no confidence: its parentage is decided to be
      unavailable, so field summaries count it as accounted without a
      ciliated nucleus.

    Every record is ``scope="persistent"`` and names the recipe that
    produced it (``proximity_recipe_id`` for the object type). With
    ``allow_multiple_cilia_per_nucleus`` (a multiciliated object type) no
    parent is withdrawn.

    ``kept_links`` are the records already present that this run leaves
    as they are, keyed by cilium id: a person's link or orphan mark, and
    any other record the caller is not replacing. Their cilia get no new
    record and take no part in the contest, and a nucleus one of them
    names is held: a cilium voting for a held nucleus has its parent
    withdrawn outright.

    Returns the new records sorted by cilium id.
    """

    from ciliascope.contracts.parent_assignment_recipes import proximity_recipe_id
    from ciliascope.contracts.sample_package import ParentLink

    kept = (
        {}
        if kept_links is None
        else {int(cilium_id): link for cilium_id, link in kept_links.items()}
    )
    cap_px = float("inf") if max_distance_px is None else float(max_distance_px)
    assignments: dict[int, int | None] = {}
    confidence: dict[int, str] = {}
    distances: dict[int, float | None] = {}
    for raw_cilium_id, diagnostic in diagnostics.items():
        cilium_id = int(raw_cilium_id)
        if diagnostic.parent_nucleus_id is None:
            assignments[cilium_id] = None
            continue
        verdict = classify_bootstrap_record(diagnostic, distance_cap_px=cap_px)
        assignments[cilium_id] = verdict.parent_nucleus_id
        confidence[cilium_id] = verdict.confidence
        distances[cilium_id] = diagnostic.distance_best_px
    withdrawn = predicted_cardinality_demotions(
        assignments,
        distances,
        held_nuclei=[
            link.parent_nucleus_id
            for link in kept.values()
            if link.parent_nucleus_id is not None
        ],
        locked_cilium_ids=kept,
        allow_multiple=allow_multiple_cilia_per_nucleus,
    )
    recipe_id = proximity_recipe_id(
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus
    )
    links = []
    for cilium_id, parent in sorted(assignments.items()):
        if cilium_id in kept:
            continue
        if cilium_id in withdrawn:
            links.append(
                ParentLink(
                    cilium_id=cilium_id,
                    parent_nucleus_id=None,
                    scope="persistent",
                    base_inference_hash=None,
                    assignment_source="proximity_predicted_demoted",
                    parent_assignment_recipe_id=recipe_id,
                )
            )
            continue
        links.append(
            ParentLink(
                cilium_id=cilium_id,
                parent_nucleus_id=parent,
                scope="persistent",
                base_inference_hash=None,
                assignment_source="proximity_predicted",
                parent_assignment_recipe_id=recipe_id,
                predicted_confidence=confidence.get(cilium_id, "flagged"),
            )
        )
    return tuple(links)


def predict_parent_links_by_proximity(
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    *,
    max_distance_px: float | None,
    allow_multiple_cilia_per_nucleus: bool = False,
):
    """Predict parent links for every cilium from two label masks alone.

    The form a folder run uses, where no link record exists yet: the
    proximity results of the two masks go through
    :func:`proximity_parent_link_records` with nothing kept, so every
    cilium gets one of its three kinds of record. Returns the records
    sorted by cilium id.
    """

    return proximity_parent_link_records(
        assign_parents_by_proximity_with_diagnostics(
            cilium_mask, nucleus_mask, max_distance_px=max_distance_px
        ),
        max_distance_px=max_distance_px,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
    )


def parent_links_after_proximity_rule(
    links: Mapping[int, "ParentLink"],
    diagnostics: Mapping[int, ProximityAssignmentDiagnostic],
    *,
    max_distance_px: float | None,
    allow_multiple_cilia_per_nucleus: bool = False,
) -> dict[int, "ParentLink"]:
    """Apply the proximity rule to an image that may already hold link records.

    Returns the complete set of records the image holds afterwards, keyed
    by cilium id. The new records are exactly those
    :func:`proximity_parent_link_records` writes, so an image whose
    records all came from this function matches a folder run on the same
    masks record for record. The plugin's link tool and ``ciliascope
    link`` both store what this returns.

    Every suggestion is derived again from the masks as they are now: the
    records whose source is in ``REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES``
    are dropped and rewritten, and those of cilia no longer in the mask
    are dropped without a successor. A person's link or orphan mark is
    never replaced, and neither is a cascade model's link to a parent or
    its claim that a cilium has none, which a different rule produced. A
    parent the cascade model withdrew is in that set and is derived again
    (the set's own description says why).
    """

    from ciliascope.contracts.sample_package import (
        REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES,
    )

    updated = {
        int(cilium_id): link
        for cilium_id, link in links.items()
        if link.assignment_source not in REPLACEABLE_SUGGESTION_ASSIGNMENT_SOURCES
    }
    for record in proximity_parent_link_records(
        diagnostics,
        max_distance_px=max_distance_px,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        kept_links=updated,
    ):
        updated[int(record.cilium_id)] = record
    return updated


def parent_links_after_nucleus_split(
    links: Mapping[int, "ParentLink"],
    *,
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    pieces_by_nucleus: Mapping[int, Iterable[int]],
) -> tuple[dict[int, "ParentLink"], frozenset[int]]:
    """Decide which piece each link to a split nucleus goes to.

    When the disconnected pieces of a nucleus label are given labels of
    their own, a link that named the nucleus has to name one of the
    pieces. It goes to the piece the cilium is nearest, by the distance
    the proximity rule itself measures
    (:func:`assign_parents_by_proximity_with_diagnostics`, cilium
    footprint to nearest labelled nucleus pixel, here among the pieces of
    that one nucleus only). A cilium exactly as near to a second piece as
    to the nearest has no piece to prefer, and its link is cleared so a
    person decides.

    ``pieces_by_nucleus`` maps each split nucleus label to all the labels
    its pieces carry afterwards, the one that kept the label included;
    ``nucleus_mask`` is the nucleus label image after the split. Returns
    the links to rewrite, keyed by cilium id, each a copy of the original
    with only its nucleus changed, and the cilia whose link is cleared. A
    link whose cilium has no pixel in ``cilium_mask`` cannot be placed and
    is left as it is, as is every link to a nucleus that was not split.
    """

    cilia = np.asarray(cilium_mask)
    nuclei = np.asarray(nucleus_mask)
    rewritten: dict[int, ParentLink] = {}
    cleared: set[int] = set()
    for nucleus_id, piece_ids in pieces_by_nucleus.items():
        pieces = sorted({int(piece) for piece in piece_ids})
        linked = sorted(
            int(cilium_id)
            for cilium_id, link in links.items()
            if link.parent_nucleus_id is not None
            and int(link.parent_nucleus_id) == int(nucleus_id)
        )
        if not linked or len(pieces) < 2:
            continue
        diagnostics = assign_parents_by_proximity_with_diagnostics(
            np.where(np.isin(cilia, linked), cilia, 0),
            np.where(np.isin(nuclei, pieces), nuclei, 0),
        )
        for cilium_id in linked:
            record = diagnostics.get(cilium_id)
            if record is None or record.parent_nucleus_id is None:
                continue
            if (
                record.distance_second_best_px is not None
                and record.distance_second_best_px == record.distance_best_px
            ):
                cleared.add(cilium_id)
                continue
            if int(record.parent_nucleus_id) != int(nucleus_id):
                rewritten[cilium_id] = replace(
                    links[cilium_id], parent_nucleus_id=int(record.parent_nucleus_id)
                )
    return rewritten, frozenset(cleared)
