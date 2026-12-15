"""Whether a trained model finds objects better than the model it started from, on images neither trained on.

Each held-out image is scored once per model by :func:`score_image` (object
matching at IoU 0.5, and for cilia the foreground Dice and clDice).
:func:`compare_held_out` pairs the two models' scores by image and reads a
verdict from the Student-t interval of the per-image F1 difference
(:meth:`PairedDifference.of`).

Notes
-----
A cilium model's objects pass through the runner's instance filters and
detection bounds before they are scored; the same images are also scored on
the network's foreground split into connected components with no filter, so
the comparison shows how much of a difference the filter makes.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.detection_rates import detection_rates
from ciliascope.benchmarking.metrics.matching import hungarian_instance_matches
from ciliascope.contracts.model_lineage import HELD_OUT_VERDICTS, HeldOutSummary
from ciliascope.data.labels import label_ids

COMPARISON_IOU = 0.5
CONFIDENCE_LEVEL = 0.95
MIN_IMAGES_FOR_VERDICT = 6

VERDICTS = HELD_OUT_VERDICTS
(VERDICT_BETTER, VERDICT_WORSE, VERDICT_NO_CLEAR_DIFFERENCE, VERDICT_NOT_ENOUGH_IMAGES,
 VERDICT_NO_STARTING_MODEL) = HELD_OUT_VERDICTS


@dataclass(frozen=True)
class ImageScore:
    """Count detections at IoU 0.5 for one image, with optional foreground Dice and
    clDice in [0, 1].
    """

    sample_id: str
    annotated: int
    matched: int
    false_positives: int
    false_negatives: int
    mask_dice: float | None = None
    mask_cl_dice: float | None = None
    image_key: str | None = None

    def __post_init__(self) -> None:
        for name in ("annotated", "matched", "false_positives", "false_negatives"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.matched + self.false_negatives != self.annotated:
            raise ValueError(f"{self.sample_id}: matched plus missed objects must equal the annotated objects")
        for name in ("mask_dice", "mask_cl_dice"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value!r}")

    @property
    def identity(self) -> str:
        """The image key when pixels were supplied, otherwise the analytical example's label."""
        return self.image_key if self.image_key is not None else self.sample_id

    @property
    def found(self) -> int:
        """Predicted objects on the image, matched or not."""
        return self.matched + self.false_positives

    @property
    def f1(self) -> float:
        """The image's detection F1, ``2m / (2m + fp + fn)``; see :func:`score_image`."""
        return detection_rates(self.matched, self.false_positives, self.false_negatives).f1

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def score_image(sample_id: str, predicted: np.ndarray, annotated: np.ndarray, *,
                mask_pixel_size_um: float | None = None, image_key: str | None = None) -> ImageScore:
    """Match instances one-to-one at IoU 0.5 by Hungarian assignment. Under the Metrics
    Reloaded convention, F1 is 1 for two empty masks and 0 for one. Supplying
    mask_pixel_size_um also requests foreground Dice and clDice.
    """

    predicted = np.asarray(predicted)
    annotated = np.asarray(annotated)
    matching = hungarian_instance_matches(predicted, annotated, iou_threshold=COMPARISON_IOU)
    dice = cl_dice = None
    if mask_pixel_size_um is not None:
        from ciliascope.benchmarking.panels.cilium_mask import CiliumMaskField, CiliumMaskPanel

        field = CiliumMaskPanel().evaluate([CiliumMaskField(
            sample_id=sample_id, predicted_instances=predicted, annotated_instances=annotated,
            pixel_size_um=float(mask_pixel_size_um))]).fields[0]
        dice, cl_dice = field.dice, field.cl_dice
    return ImageScore(
        sample_id=sample_id,
        image_key=image_key,
        annotated=len(label_ids(annotated)),
        matched=int(matching.n_matched),
        false_positives=len(matching.unmatched_predictions),
        false_negatives=len(matching.unmatched_annotations),
        mask_dice=None if dice is None else float(dice),
        mask_cl_dice=None if cl_dice is None else float(cl_dice),
    )


@dataclass(frozen=True)
class PairedDifference:
    """The mean per-image difference (new minus starting model) and its Student-t interval over images.

    Attributes
    ----------
    mean : float | None
        Mean of the per-image differences; ``None`` with no images.
    ci_low, ci_high : float | None
        Bounds of the two-sided interval; ``None`` with fewer than two images.
    images : int
        Number of per-image differences.
    confidence_level : float
        Coverage of the interval, 0.95.
    """

    mean: float | None
    ci_low: float | None
    ci_high: float | None
    images: int
    confidence_level: float = CONFIDENCE_LEVEL

    @property
    def formed(self) -> bool:
        """Whether both interval bounds exist (two or more images)."""
        return self.ci_low is not None and self.ci_high is not None

    @classmethod
    def of(cls, differences: Sequence[float]) -> PairedDifference:
        """Average per-image differences and form their Student-t interval.

        Parameters
        ----------
        differences : Sequence[float]
            One difference per image, new minus starting model.

        Returns
        -------
        PairedDifference
            With no differences, every value ``None``; with one, the mean and
            no interval; with two or more, the mean and the interval.

        Notes
        -----
        The interval is ``mean ± t(0.975, n-1) · s / sqrt(n)``, with ``s`` the
        sample standard deviation (``ddof=1``) over ``n`` images. On a handful
        of images a bootstrap interval is far too narrow: with two models of
        equal quality, a 95% BCa interval over images excluded zero in about
        48% of simulated comparisons of 2 images, 30% of 3 and 15-18% of 5 or
        6, against the 5% it promises. The t-interval holds its level at any
        number of images when the per-image differences are roughly normal.
        """
        values = np.asarray(differences, dtype=np.float64)
        n = int(values.size)
        if n == 0:
            return cls(mean=None, ci_low=None, ci_high=None, images=0)
        mean = float(values.mean())
        if n < 2:
            return cls(mean=mean, ci_low=None, ci_high=None, images=n)
        from scipy.stats import t

        half_width = float(t.ppf(0.5 + CONFIDENCE_LEVEL / 2, n - 1)) * float(values.std(ddof=1)) / math.sqrt(n)
        return cls(mean=mean, ci_low=mean - half_width, ci_high=mean + half_width, images=n)


@dataclass(frozen=True)
class Pooled:
    """Counts summed over every scored image, with the pooled F1 and the mean mask scores.

    Attributes
    ----------
    annotated, matched, false_positives, false_negatives : int
        Sums of the per-image counts.
    mean_mask_dice, mean_mask_cl_dice : float | None
        Unweighted mean over the images that carry the score; ``None`` when
        none does.
    """

    annotated: int
    matched: int
    false_positives: int
    false_negatives: int
    mean_mask_dice: float | None
    mean_mask_cl_dice: float | None

    @classmethod
    def of(cls, scores: Sequence[ImageScore]) -> Pooled:
        """Pool a sequence of per-image scores."""
        def mean(name):
            values = [getattr(s, name) for s in scores if getattr(s, name) is not None]
            return float(np.mean(values)) if values else None

        return cls(annotated=sum(s.annotated for s in scores), matched=sum(s.matched for s in scores),
                   false_positives=sum(s.false_positives for s in scores),
                   false_negatives=sum(s.false_negatives for s in scores),
                   mean_mask_dice=mean("mask_dice"), mean_mask_cl_dice=mean("mask_cl_dice"))

    @property
    def f1(self) -> float:
        """F1 of the summed counts (not the mean of per-image F1)."""
        return detection_rates(self.matched, self.false_positives, self.false_negatives).f1

    def to_dict(self) -> dict[str, object]:
        return {**dataclasses.asdict(self), "f1": self.f1}


def _scores(rows) -> tuple[ImageScore, ...] | None:
    fields = {f.name for f in dataclasses.fields(ImageScore)}
    return None if rows is None else tuple(ImageScore(**{k: v for k, v in row.items() if k in fields})
                                           for row in rows)


def _rows(scores) -> list[dict[str, object]] | None:
    return None if scores is None else [{**score.to_dict(), "f1": score.f1} for score in scores]


@dataclass(frozen=True)
class HeldOutComparison:
    """Both models' scores on the held-out images and what they say together.

    Attributes
    ----------
    base_profile_id : str | None
        Profile of the starting model; ``None`` for a model trained from
        scratch.
    excluded_seen_by_base : tuple[str, ...]
        Held-out images left out because the starting model trained on them.
    base : tuple[ImageScore, ...] | None
        The starting model's scores, in the same image order as ``new``;
        ``None`` with no starting model.
    new : tuple[ImageScore, ...]
        The trained model's scores.
    paired_f1_difference : PairedDifference | None
        Per-image F1 difference, new minus starting model; ``None`` with no
        starting model.
    verdict : str
        One of ``VERDICTS``; see :func:`compare_held_out`.
    base_unfiltered, new_unfiltered : tuple[ImageScore, ...] | None
        The same predictions scored before the runner's object filter;
        ``None`` where the model's runner applies no filter (Cellpose-SAM
        nuclei).

    Raises
    ------
    ValueError
        If ``verdict`` is not one of ``VERDICTS``.
    """

    base_profile_id: str | None
    excluded_seen_by_base: tuple[str, ...]
    base: tuple[ImageScore, ...] | None
    new: tuple[ImageScore, ...]
    paired_f1_difference: PairedDifference | None
    verdict: str
    base_unfiltered: tuple[ImageScore, ...] | None = None
    new_unfiltered: tuple[ImageScore, ...] | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {list(VERDICTS)}, got {self.verdict!r}")

    @property
    def images(self) -> tuple[str, ...]:
        return tuple(score.identity for score in self.new)

    @property
    def new_pooled(self) -> Pooled:
        return Pooled.of(self.new)

    @property
    def base_pooled(self) -> Pooled | None:
        return None if self.base is None else Pooled.of(self.base)

    def summary_line(self) -> str:
        """The comparison in one sentence, as the command line and the Train tab state it."""

        new = self.new_pooled
        if not self.new:
            text = "no held-out image could be scored"
        elif self.base is None:
            text = f"found {new.matched} of {new.annotated} annotated objects on {len(self.new)} held-out images"
        else:
            text = (f"found {self.base_pooled.matched} of {new.annotated} annotated objects before, "
                    f"{new.matched} after, on {len(self.new)} held-out images")
        interval = self.paired_f1_difference
        if interval is not None and interval.formed:
            shortfall = (f"{interval.images} of the {MIN_IMAGES_FOR_VERDICT} needed; "
                         if self.verdict == VERDICT_NOT_ENOUGH_IMAGES else "")
            text += (f"; {self.verdict} ({shortfall}{interval.mean:+.2f} per-image F1, 95% interval "
                     f"{interval.ci_low:+.2f} to {interval.ci_high:+.2f})")
        elif self.base is not None or not self.new:
            text += f"; {self.verdict}"
        if self.excluded_seen_by_base:
            text += (f"; {len(self.excluded_seen_by_base)} held-out image(s) left out because the starting model "
                     "trained on them")
        return text

    def to_dict(self) -> dict[str, object]:
        def pooled(scores):
            return None if scores is None else Pooled.of(scores).to_dict()

        return {
            "iou_threshold": COMPARISON_IOU,
            "min_images_for_verdict": MIN_IMAGES_FOR_VERDICT,
            "verdict": self.verdict,
            "summary": self.summary_line(),
            "base_profile_id": self.base_profile_id,
            "excluded_seen_by_base": list(self.excluded_seen_by_base),
            "pooled": {"base": pooled(self.base), "new": pooled(self.new)},
            "paired_f1_difference": (None if self.paired_f1_difference is None
                                     else dataclasses.asdict(self.paired_f1_difference)),
            "images": {"base": _rows(self.base), "new": _rows(self.new)},
            # New minus starting model, per image.
            "f1_differences": None if self.base is None else {
                after.identity: after.f1 - before.f1 for before, after in zip(self.base, self.new, strict=True)},
            "unfiltered": None if self.new_unfiltered is None else {
                "pooled": {"base": pooled(self.base_unfiltered), "new": pooled(self.new_unfiltered)},
                "images": {"base": _rows(self.base_unfiltered), "new": _rows(self.new_unfiltered)},
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> HeldOutComparison:
        images = payload["images"]
        interval = payload["paired_f1_difference"]
        unfiltered = payload.get("unfiltered") or {"images": {"base": None, "new": None}}
        return cls(
            base_profile_id=payload["base_profile_id"],
            excluded_seen_by_base=tuple(payload["excluded_seen_by_base"]),
            base=_scores(images["base"]),
            new=_scores(images["new"]),
            paired_f1_difference=None if interval is None else PairedDifference(**interval),
            verdict=payload["verdict"],
            base_unfiltered=_scores(unfiltered["images"]["base"]),
            new_unfiltered=_scores(unfiltered["images"]["new"]),
        )

    def summary(self) -> HeldOutSummary:
        """The comparison as the trained model's lineage records it."""

        new = self.new_pooled
        base = self.base_pooled
        interval = self.paired_f1_difference
        return HeldOutSummary(
            status="compared",
            iou_threshold=COMPARISON_IOU,
            images_excluded_seen_by_base=len(self.excluded_seen_by_base),
            verdict=self.verdict,
            images_scored=len(self.new),
            annotated=new.annotated,
            new_matched=new.matched,
            new_false_positives=new.false_positives,
            base_matched=None if base is None else base.matched,
            base_false_positives=None if base is None else base.false_positives,
            f1_difference=None if interval is None else interval.mean,
            f1_difference_interval=(interval.ci_low, interval.ci_high) if interval and interval.formed else None,
        )


def _same_images(base: Sequence[ImageScore], new: Sequence[ImageScore]) -> None:
    if [s.identity for s in base] != [s.identity for s in new]:
        raise ValueError("the two models must be scored on the same held-out images, in the same order")
    for before, after in zip(base, new, strict=True):
        if before.annotated != after.annotated:
            raise ValueError(f"{before.sample_id}: the two scores count different annotated objects")


def compare_held_out(
    base: Sequence[ImageScore] | None,
    new: Sequence[ImageScore],
    *,
    base_profile_id: str | None = None,
    excluded_seen_by_base: Sequence[str] = (),
    base_unfiltered: Sequence[ImageScore] | None = None,
    new_unfiltered: Sequence[ImageScore] | None = None,
) -> HeldOutComparison:
    """Pair images in the same order with equal annotated counts. Claim a direction only
    if the paired 95% t interval for per-image F1 (new minus starting) excludes zero
    and at least six images were scored. Six is the smallest sample at which a
    two-sided exact sign test can reach 5%. Without a starting model there is no
    contrast.
    """

    new = tuple(new)
    new_unfiltered = None if new_unfiltered is None else tuple(new_unfiltered)
    if new_unfiltered is not None:
        _same_images(new, new_unfiltered)
    common = dict(excluded_seen_by_base=tuple(excluded_seen_by_base), new=new, new_unfiltered=new_unfiltered)
    if base is None:
        return HeldOutComparison(base_profile_id=None, base=None, paired_f1_difference=None,
                                 verdict=VERDICT_NO_STARTING_MODEL, **common)
    base = tuple(base)
    _same_images(base, new)
    base_unfiltered = None if base_unfiltered is None else tuple(base_unfiltered)
    if base_unfiltered is not None:
        _same_images(base, base_unfiltered)
    interval = PairedDifference.of(
        [after.f1 - before.f1 for before, after in zip(base, new, strict=True)]
    )
    if interval.images < MIN_IMAGES_FOR_VERDICT:
        verdict = VERDICT_NOT_ENOUGH_IMAGES
    elif interval.ci_low > 0:
        verdict = VERDICT_BETTER
    elif interval.ci_high < 0:
        verdict = VERDICT_WORSE
    else:
        verdict = VERDICT_NO_CLEAR_DIFFERENCE
    return HeldOutComparison(base_profile_id=base_profile_id, base=base, paired_f1_difference=interval,
                             verdict=verdict, base_unfiltered=base_unfiltered, **common)


__all__ = [
    "COMPARISON_IOU",
    "MIN_IMAGES_FOR_VERDICT",
    "HeldOutComparison",
    "ImageScore",
    "PairedDifference",
    "Pooled",
    "VERDICTS",
    "VERDICT_BETTER",
    "VERDICT_NOT_ENOUGH_IMAGES",
    "VERDICT_NO_CLEAR_DIFFERENCE",
    "VERDICT_NO_STARTING_MODEL",
    "VERDICT_WORSE",
    "compare_held_out",
    "score_image",
]
