"""The conditioned cascade's own output, as data rather than a file path.

The nucleus-then-cilium cascade produces more than a cilium label array:
each cilium's parent nucleus (or an orphan claim), each cilium's base
coordinate, and the nucleus instance mask the cilium model was actually
conditioned on. The child process writes all of it to a YAML sidecar
beside the labels, and this module is where the parent turns that file
back into values.

Reading it matters, not merely for completeness. A caller that keeps
only the label array loses the parentage, and a package built from that
array alone reports no ciliation rate at all and falls back to a
lexicographic base designation. Both failures are silent: the CSV has
the columns, they are simply empty or arbitrary.

The parse lives here, in the headless core, so that every consumer gets
the same values from the same code: the plugin's run worker, a CLI verb,
and a notebook all read ``SupervisedInferenceResult.cascade`` instead of
each opening the sidecar with its own idea of the schema.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.parent_assignment_recipes import (
    CONDITIONED_CILIUM_CASCADE_RECIPE_ID,
    CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID,
)
from ciliascope.contracts.sample_package import ParentLink
from ciliascope.linking.parent_assignment import nucleus_cardinality_losers

CONDITIONED_CILIUM_RESULT_KIND = "conditioned_cilium_result"
"""The ``kind`` discriminator the cascade stamps into its sidecar."""


@dataclass(frozen=True)
class CascadeProvenance:
    """Provenance of one cascade run, complete or absent (never faked).

    Every field except ``cilium_length_bounds`` is read from the trained
    artifact's manifest and left ``None`` when the manifest does not carry
    it.

    Attributes
    ----------
    nucleus_model_id : str | None
        The nucleus model the cilium artifact records as its intended
        pairing, which is not necessarily the runner that ran: the runner is
        injected, so the caller owns that pairing.
    cilium_artifact_fingerprint : str | None
        Fingerprint of the cilium artifact.
    training_commit : str | None
        Commit the cilium model was trained at, as recorded at training
        time.
    prior_source : str | None
        How the nucleus prior the model was trained on was produced
        (``oof_predicted``, ``ground_truth_ablation`` or
        ``full_corpus_predicted``).
    nucleus_prior_source_model_id : str | None
        Nucleus model that produced that training prior.
    cilium_length_bounds : CiliumLengthBoundsReport | None
        What the detection-bound pass did to this cascade, stamped by
        :func:`ciliascope.inference.postprocess.cilium_detection_bounds.apply_cilium_length_bounds`
        on the way out of the inference harness. ``None`` means the cascade
        has not been through that pass (for example a result read straight
        from a sidecar), not that the pass dropped nothing.
    """

    nucleus_model_id: str | None
    cilium_artifact_fingerprint: str | None
    training_commit: str | None
    prior_source: str | None = None
    nucleus_prior_source_model_id: str | None = None
    cilium_length_bounds: CiliumLengthBoundsReport | None = None


@dataclass(frozen=True)
class ParentHeadEvidence:
    """What the cascade's parent head produced for one cilium.

    The parent head does not predict a nucleus identity. It regresses a
    dense offset field: every cilium pixel votes with an offset toward
    its parent, and those votes average into the voted point.

    Every field is what inference computed, not a re-derivation. A
    consumer that recomputes the voted point from the offset field would
    need the field itself, which no package carries.

    Attributes
    ----------
    voted_row, voted_col : float
        The voted point, in image pixel coordinates.
    centroid_distance_px : float | None
        Distance, in pixels, from the voted point to the centroid of the
        nucleus the cilium was assigned. This is the quantity the head was
        trained to minimise
        (:mod:`ciliascope.training.objectives.assignment_target` regresses
        each cilium pixel's offset to its parent nucleus *centroid*), so it
        is the direct measure of how well the prediction fits its
        assignment. ``None`` when the cilium has no assigned nucleus,
        because there is then no centroid to measure against.
    mean_orphan_probability : float
        Mean of the orphan head over the cilium's pixels, the value compared
        against the orphan threshold; kept so a reader can see how near a
        cilium sat to that boundary rather than only the boolean outcome.
    """

    voted_row: float
    voted_col: float
    centroid_distance_px: float | None
    mean_orphan_probability: float


@dataclass(frozen=True)
class ConditionedCascadeResult:
    """One cascade run's parentage, base points, and conditioned nuclei.

    Attributes
    ----------
    cilium_ids : tuple[int, ...]
        Cilium instance ids of the run.
    parent_assignments : Mapping[int, int | None]
        Parent nucleus id per cilium id, or ``None`` when the cascade
        recorded no parent (the orphan head's claim that there is no
        in-frame parent, or no nucleus to snap to). A cilium id absent
        from the mapping was never assigned. That is a gap, not an orphan.
    base_coordinates : Mapping[int, tuple[float, float]]
        ``(row, col)`` base point per cilium id, in image pixel
        coordinates. Artifacts trained without trustworthy base labels emit
        none, so the mapping can be empty while parentage is complete.
    nucleus_instances : np.ndarray
        The labelling the cilium model was conditioned on and the labelling
        ``parent_assignments`` indexes into. A nucleus mask obtained any
        other way, even from the same model on the same image, is a
        different array as far as those ids are concerned, so this is the
        one that must reach the package.
    provenance : CascadeProvenance
        Provenance of the run.
    phase_durations_s : Mapping[str, float]
        Wall-clock seconds per cascade phase.
    object_counts : Mapping[str, int]
        Object counts by kind; ``cilium_instances`` is the field's cilium
        count in the run record.
    sidecar_path : Path
        The on-disk record the values came from. It is provenance, not an
        instruction: consumers read the fields above.
    parent_head_evidence : Mapping[int, ParentHeadEvidence]
        What the parent head produced per cilium id. Keeping it is what lets
        two cilia competing for one nucleus be ranked by a quantity the
        model was trained on, rather than only by the label each snapped
        to. A cilium id may be absent when the evidence was not recorded,
        so consumers treat a missing entry as unknown rather than as zero.
    nucleus_stray_pieces_dropped : int
        Stray pieces of nucleus labels the cascade removed from its nucleus
        labelling; their pixels are not in ``nucleus_instances``. A sidecar
        with no ``nucleus_stray_pieces_dropped`` field reads as zero.
    """

    cilium_ids: tuple[int, ...]
    parent_assignments: Mapping[int, int | None]
    base_coordinates: Mapping[int, tuple[float, float]]
    nucleus_instances: np.ndarray
    provenance: CascadeProvenance
    phase_durations_s: Mapping[str, float]
    object_counts: Mapping[str, int]
    sidecar_path: Path
    parent_head_evidence: Mapping[int, ParentHeadEvidence] = field(
        default_factory=dict
    )
    nucleus_stray_pieces_dropped: int = 0

    def parent_links(
        self, *, enforce_solitary_cilium: bool = True
    ) -> tuple[ParentLink, ...]:
        """Return the assignments as sample-package parent-link records.

        A record carries ``assignment_source="model_cascade"`` and the
        cascade's recipe id, so a package built from them says on every
        row that a model assigned the parent and which rule it used.
        Nothing here is marked reviewed, and no base coordinates are
        written: the cascade's base points are available on this result,
        but the package's base-coordinate fields feed training targets and
        stay reserved for human designation.

        Parameters
        ----------
        enforce_solitary_cilium : bool
            Apply the one-cilium-per-nucleus constraint before the records
            are built (see Notes). ``False`` returns the raw per-cilium
            votes with the cascade's original recipe id, the accurate label
            for what they are: a diagnostic that wants to see what the model
            said before the constraint, such as measuring how often the
            constraint binds.

        Returns
        -------
        tuple[ParentLink, ...]
            One record per entry of ``parent_assignments``, orphans
            included, ordered by cilium id so a
            package written twice from one run is byte-identical.

        Notes
        -----
        A primary cilium is solitary, and the cascade votes each cilium
        independently, so nothing upstream stops two cilia claiming one
        nucleus; on the confluent fields measured, that happens on every
        field. Under the constraint the nearest claimant keeps the nucleus
        and the rest become ``model_cascade_demoted`` records with no
        parent. All records then carry the solitary recipe id, because the
        rule that produced them is a different rule.

        Nearness is the voted point's distance to the nucleus centroid,
        which is what the offset head was trained to minimise. Cilia whose
        evidence was not recorded rank behind every cilium that has it and
        break ties by lowest id, so a sidecar without evidence still
        resolves deterministically rather than raising.
        """

        if not enforce_solitary_cilium:
            return tuple(
                ParentLink(
                    cilium_id=int(cilium_id),
                    parent_nucleus_id=(
                        None if parent_id is None else int(parent_id)
                    ),
                    scope="persistent",
                    base_inference_hash=None,
                    assignment_source="model_cascade",
                    parent_assignment_recipe_id=CONDITIONED_CILIUM_CASCADE_RECIPE_ID,
                )
                for cilium_id, parent_id in sorted(self.parent_assignments.items())
            )

        withdrawn = nucleus_cardinality_losers(
            self.parent_assignments,
            self.centroid_distances_px(),
            allow_multiple=False,
        )
        links: list[ParentLink] = []
        for cilium_id, parent_id in sorted(self.parent_assignments.items()):
            cilium_id = int(cilium_id)
            if cilium_id in withdrawn:
                links.append(
                    ParentLink(
                        cilium_id=cilium_id,
                        parent_nucleus_id=None,
                        scope="persistent",
                        base_inference_hash=None,
                        assignment_source="model_cascade_demoted",
                        parent_assignment_recipe_id=(
                            CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID
                        ),
                    )
                )
                continue
            links.append(
                ParentLink(
                    cilium_id=cilium_id,
                    parent_nucleus_id=(
                        None if parent_id is None else int(parent_id)
                    ),
                    scope="persistent",
                    base_inference_hash=None,
                    assignment_source="model_cascade",
                    parent_assignment_recipe_id=(
                        CONDITIONED_CILIUM_CASCADE_SOLITARY_RECIPE_ID
                    ),
                )
            )
        return tuple(links)

    def with_cilium_ids_remapped(
        self, id_map: Mapping[int, int]
    ) -> ConditionedCascadeResult:
        """Return this result with cilium ids renumbered by ``id_map``.

        Filtering the cilium mask (dropping detections too short to be a
        cilium, say) renumbers its instances, and every mapping on this
        result is keyed by the old numbering.

        Parameters
        ----------
        id_map : Mapping[int, int]
            Old cilium id to new cilium id. A cilium absent from it was
            dropped and its entries are removed, which is the point:
            parentage for an object that is no longer a cilium must not
            survive into the package.

        Returns
        -------
        ConditionedCascadeResult
            ``cilium_ids``, ``parent_assignments``, ``base_coordinates`` and
            ``parent_head_evidence`` renumbered. When present,
            ``object_counts["cilium_instances"]`` becomes ``len(id_map)``:
            it is what a run record reports as the field's cilium count, so
            leaving it at the pre-filter number would have the record claim
            objects the package does not contain. ``nucleus_instances`` is
            untouched: cilium renumbering says nothing about nucleus labels,
            and the parent ids in ``parent_assignments`` index into this
            same array before and after.
        """

        remap = {int(old): int(new) for old, new in id_map.items()}
        counts = {str(name): int(count) for name, count in self.object_counts.items()}
        if "cilium_instances" in counts:
            counts["cilium_instances"] = len(remap)
        return replace(
            self,
            object_counts=counts,
            cilium_ids=tuple(
                sorted(remap[cid] for cid in self.cilium_ids if cid in remap)
            ),
            parent_assignments={
                remap[int(cid)]: parent
                for cid, parent in self.parent_assignments.items()
                if int(cid) in remap
            },
            base_coordinates={
                remap[int(cid)]: coord
                for cid, coord in self.base_coordinates.items()
                if int(cid) in remap
            },
            parent_head_evidence={
                remap[int(cid)]: evidence
                for cid, evidence in self.parent_head_evidence.items()
                if int(cid) in remap
            },
        )

    def centroid_distances_px(self) -> dict[int, float | None]:
        """Voted-point-to-centroid distance per cilium, for ranking.

        ``None`` where the evidence was not recorded, which
        :func:`~ciliascope.linking.parent_assignment.nucleus_cardinality_losers` ranks after
        every known distance.
        """

        return {
            int(cilium_id): evidence.centroid_distance_px
            for cilium_id, evidence in self.parent_head_evidence.items()
        }


class CascadeResultInvalid(ValueError):
    """A cascade run's result record cannot be made into a complete result.

    Raised by :func:`read_conditioned_cascade_result` for a record that is
    the cascade's but is malformed: a field it must hold is missing, holds
    a value of the wrong kind, or names a file that cannot be read. The
    model ran; what it returned cannot be used. ``field`` names the field
    at fault, ``sidecar_path`` the record, and the message says what is
    wrong in the record's own terms (its path and field names), for the run
    record and the log. A caller tells the person, in its own sentence,
    that the model's output could not be used, not that the program
    failed, and does not show this message.
    """

    def __init__(self, sidecar_path: Path, field: str, problem: str) -> None:
        super().__init__(f"its result record {sidecar_path} {problem}")
        self.sidecar_path = Path(sidecar_path)
        self.field = field
        self.problem = problem


def read_conditioned_cascade_result(
    sidecar_path: str | Path,
) -> ConditionedCascadeResult | None:
    """Read a cascade sidecar, or return ``None`` when it is not one.

    Parameters
    ----------
    sidecar_path : str | Path
        YAML sidecar written beside a runner's labels.

    Returns
    -------
    ConditionedCascadeResult | None
        The parsed result, with the nucleus labelling read from the TIFF
        at ``nucleus_instances_path``; ``None`` for a sidecar whose
        ``kind`` is not ``conditioned_cilium_result``, which is how a
        caller holding a path from some other runner finds out without
        branching on runner id.

    Raises
    ------
    CascadeResultInvalid
        If the sidecar *is* the cascade's but cannot be turned into a
        complete result: no ``nucleus_instances_path``, a nucleus file that
        is missing, unreadable or not a TIFF, or a field of the wrong kind.
        The error names the field at fault; a half-read cascade would hand
        back parentage indexed into a nucleus labelling nobody has.
    """

    path = Path(sidecar_path)
    payload = read_yaml(path)
    if payload.get("kind") != CONDITIONED_CILIUM_RESULT_KIND:
        return None
    return _cascade_result_from_payload(payload, path)


def _cascade_result_from_payload(
    payload: Mapping[str, object], path: Path
) -> ConditionedCascadeResult:
    """Build the result from a cascade sidecar's fields.

    The first field that cannot be used is named in the refusal.
    """

    import tifffile

    nucleus_path = payload.get("nucleus_instances_path")
    if nucleus_path is None:
        raise CascadeResultInvalid(
            path,
            "nucleus_instances_path",
            "records no nucleus_instances_path, so the nuclei its parent links name "
            "were not written",
        )
    try:
        nucleus_instances = np.asarray(tifffile.imread(str(nucleus_path)))
    except FileNotFoundError as err:
        raise CascadeResultInvalid(
            path,
            "nucleus_instances_path",
            f"names a nucleus labelling at {nucleus_path}, which does not exist",
        ) from err
    except PermissionError as err:
        raise CascadeResultInvalid(
            path,
            "nucleus_instances_path",
            f"names a nucleus labelling at {nucleus_path}, which this account may not read",
        ) from err
    except OSError as err:
        reason = (err.strerror or "the file system refused it").rstrip(".").lower()
        raise CascadeResultInvalid(
            path,
            "nucleus_instances_path",
            f"names a nucleus labelling at {nucleus_path}, which cannot be read ({reason})",
        ) from err
    except ValueError as err:
        raise CascadeResultInvalid(
            path,
            "nucleus_instances_path",
            f"names a nucleus labelling at {nucleus_path}, which is not a readable TIFF",
        ) from err
    return _cascade_result_fields(payload, path, nucleus_instances)


# What each field of a cascade sidecar must hold, said of the field when it
# holds something else.
_FIELD_SHAPES = {
    "provenance": "provenance must map each provenance field to its value",
    "cilium_ids": "cilium_ids must list whole-number cilium ids",
    "parent_assignments": (
        "parent_assignments must map each cilium id to a nucleus id, or to nothing for "
        "a cilium with no parent"
    ),
    "base_coordinates": "base_coordinates must map each cilium id to a row and a column",
    "phase_durations_s": "phase_durations_s must map each phase to a number of seconds",
    "object_counts": "object_counts must map each object kind to a count of zero or more",
    "nucleus_stray_pieces_dropped": (
        "nucleus_stray_pieces_dropped must be a whole number of zero or more"
    ),
}


def _field(payload: Mapping[str, object], path: Path, name: str, parse):
    """``parse`` applied to the sidecar's ``name`` field; a value it cannot take raises
    :class:`CascadeResultInvalid` saying what the field must hold."""

    try:
        return parse(payload.get(name))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as err:
        raise CascadeResultInvalid(path, name, f"is malformed: {_FIELD_SHAPES[name]}") from err


def _cascade_result_fields(
    payload: Mapping[str, object], path: Path, nucleus_instances: np.ndarray
) -> ConditionedCascadeResult:
    """The result the sidecar's fields hold; a field of the wrong kind raises
    :class:`CascadeResultInvalid` naming it."""

    parent_head_evidence = _read_parent_head_evidence(payload, path)

    def provenance_of(value) -> CascadeProvenance:
        raw_provenance = value or {}
        raw_bounds = raw_provenance.get("cilium_length_bounds")
        return CascadeProvenance(
            nucleus_model_id=raw_provenance.get("nucleus_model_id"),
            cilium_artifact_fingerprint=raw_provenance.get(
                "cilium_artifact_fingerprint"
            ),
            training_commit=raw_provenance.get("training_commit"),
            prior_source=raw_provenance.get("prior_source"),
            nucleus_prior_source_model_id=raw_provenance.get(
                "nucleus_prior_source_model_id"
            ),
            cilium_length_bounds=(
                None
                if raw_bounds is None
                else CiliumLengthBoundsReport.from_dict(raw_bounds)
            ),
        )

    def mapping_of(value) -> dict:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError(type(value).__name__)
        return dict(value)

    def sequence_of(value) -> tuple:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise TypeError(type(value).__name__)
        return tuple(value)

    # A value is taken as it is written, never converted into one it is not:
    # the text "12" is not a coordinate, and 3.7 is not cilium 3.
    def number(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise TypeError(type(value).__name__)
        if not math.isfinite(float(value)):
            raise ValueError(f"{value} is not a finite number")
        return float(value)

    def whole_number(value) -> int:
        if not number(value).is_integer():
            raise ValueError(f"{value} is not a whole number")
        return int(value)

    # A count is a whole number of zero or more. A null count is refused, not
    # read as zero: an ``object_counts`` entry of null would otherwise say a
    # field held no cilia when the cascade did not record how many it held.
    def count(value) -> int:
        counted = whole_number(value)
        if counted < 0:
            raise ValueError(f"{value} is negative")
        return counted

    def row_and_column(coord) -> tuple[float, float]:
        if not isinstance(coord, (list, tuple)) or len(coord) != 2:
            raise TypeError(type(coord).__name__)
        return number(coord[0]), number(coord[1])

    return ConditionedCascadeResult(
        cilium_ids=_field(
            payload, path, "cilium_ids",
            lambda value: tuple(whole_number(item) for item in sequence_of(value)),
        ),
        parent_assignments=_field(
            payload, path, "parent_assignments",
            lambda value: {
                whole_number(cilium_id): (
                    None if parent_id is None else whole_number(parent_id)
                )
                for cilium_id, parent_id in mapping_of(value).items()
            },
        ),
        base_coordinates=_field(
            payload, path, "base_coordinates",
            lambda value: {
                whole_number(cilium_id): row_and_column(coord)
                for cilium_id, coord in mapping_of(value).items()
            },
        ),
        nucleus_instances=nucleus_instances,
        provenance=_field(payload, path, "provenance", provenance_of),
        phase_durations_s=_field(
            payload, path, "phase_durations_s",
            lambda value: {
                str(name): float(seconds) for name, seconds in mapping_of(value).items()
            },
        ),
        object_counts=_field(
            payload, path, "object_counts",
            lambda value: {
                str(name): count(recorded) for name, recorded in mapping_of(value).items()
            },
        ),
        sidecar_path=path,
        parent_head_evidence=parent_head_evidence,
        # A sidecar without this field comes from a cascade that drops no
        # stray nucleus pieces, so absence reads as zero.
        nucleus_stray_pieces_dropped=_field(
            payload, path, "nucleus_stray_pieces_dropped",
            lambda value: 0 if value is None else count(value),
        ),
    )


def _joined(names: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""

    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _read_parent_head_evidence(
    payload: Mapping[str, object], path: Path
) -> dict[int, ParentHeadEvidence]:
    """Parse the per-cilium parent-head evidence, tolerating its absence.

    A sidecar with no ``parent_head_evidence`` key is a legitimate record,
    not a corrupt one: its parentage is still complete. An entry that is
    *present* but missing a required value raises
    :class:`CascadeResultInvalid` naming the record's fields it lacks,
    because a partially written evidence row would otherwise read as a
    real measurement.
    """

    raw = payload.get("parent_head_evidence")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise CascadeResultInvalid(
            path,
            "parent_head_evidence",
            "is malformed: parent_head_evidence must map each cilium id to its evidence",
        )

    evidence: dict[int, ParentHeadEvidence] = {}
    for cilium_id, entry in raw.items():
        if not isinstance(entry, Mapping):
            raise CascadeResultInvalid(
                path,
                "parent_head_evidence",
                f"is malformed: the parent_head_evidence entry for cilium {cilium_id} "
                "must map each evidence field to its value",
            )
        missing = sorted(
            key
            for key in ("voted_row", "voted_col", "mean_orphan_probability")
            if entry.get(key) is None
        )
        if missing:
            noun = "field" if len(missing) == 1 else "fields"
            raise CascadeResultInvalid(
                path,
                "parent_head_evidence",
                f"is incomplete: the parent_head_evidence entry for cilium {cilium_id} "
                f"lacks the {noun} {_joined(missing)}",
            )
        distance = entry.get("centroid_distance_px")
        try:
            evidence[int(cilium_id)] = ParentHeadEvidence(
                voted_row=float(entry["voted_row"]),
                voted_col=float(entry["voted_col"]),
                centroid_distance_px=(
                    None if distance is None else float(distance)
                ),
                mean_orphan_probability=float(entry["mean_orphan_probability"]),
            )
        except (TypeError, ValueError) as err:
            raise CascadeResultInvalid(
                path,
                "parent_head_evidence",
                f"is malformed: the parent_head_evidence entry for cilium {cilium_id} "
                "must hold numbers in voted_row, voted_col, mean_orphan_probability and "
                "centroid_distance_px",
            ) from err
    return evidence


__all__ = [
    "CONDITIONED_CILIUM_RESULT_KIND",
    "CascadeProvenance",
    "ConditionedCascadeResult",
    "ParentHeadEvidence",
    "read_conditioned_cascade_result",
]
