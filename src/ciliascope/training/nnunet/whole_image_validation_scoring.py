"""Pooled whole-image validation scoring for multi-head cilium models.

The multi-head whole-image validation
(:mod:`ciliascope.training.nnunet.aux_heads_scoring`) feeds every held-out
whole image through one :class:`ConditionedValidationScorer`, so each field of
view is measured over the same spatial extent and reduced into the same pooled
quantities. The metric definitions are in the ``Notes`` of
:meth:`ConditionedValidationScorer.score_item` and
:meth:`ConditionedValidationScorer.summary`.

Notes
-----
Whole images rather than crops is what makes the measured-quantity panel
meaningful: a cilium clipped by a patch boundary would report the length of the
part that survived the crop, indistinguishable from a model that lost the tip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ciliascope.benchmarking.metrics.detection_rates import detection_rates
from ciliascope.benchmarking.metrics.matching import hungarian_instance_matches
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.inference.postprocess.cilium_detection_bounds import bound_cilium_labels
from ciliascope.data.labels import label_ids
from ciliascope.numerics.mask.surface_distance import surface_distance_summary
from ciliascope.inference.postprocess.cilium_instances import (
    CiliumInstanceFilter,
    cilium_instances_from_binary,
)
from ciliascope.benchmarking.metrics.cilium_instance_metrics import (
    average_precision_from_detections,
    base_endpoint_error_per_cilium,
    base_endpoint_side_decisions,
    component_mean_scores,
    connected_component_instances,
    mask_overlap_counts,
    match_detections,
)
from ciliascope.benchmarking.metrics.cilium_measurement_error import (
    PANEL_MEASUREMENT_COLUMNS,
    FieldMeasurementErrors,
    measure_field_pairs_at_thresholds,
    panel_metrics,
)

# The cilium foreground class index in the 2-class segmentation head.
_CILIUM_CLASS_INDEX = 1

# The overlap thresholds the instance panel reports. The relaxed threshold is
# reported alongside the strict one because a cilium is thin enough that a
# two-pixel lateral offset costs a large fraction of the overlap without
# meaning the object was missed.
_INSTANCE_IOU_THRESHOLDS = (0.5, 0.3)


def threshold_suffix(threshold: float) -> str:
    """Render an overlap threshold as the key suffix used in reported metrics.

    Parameters
    ----------
    threshold : float
        Overlap (IoU) threshold.

    Returns
    -------
    str
        ``"iou"`` followed by ``round(threshold * 100)`` with at least two
        digits, e.g. ``"iou50"`` for 0.5 and ``"iou30"`` for 0.3.
    """
    return f"iou{int(round(threshold * 100)):02d}"


@dataclass(frozen=True)
class MeasurementPanelSettings:
    """What the scorer needs in order to measure matched cilia, not just count them.

    Supplying this turns on the measured-quantity panel. Leaving it unset
    leaves the scorer reporting overlap and detection only, which is the right
    behaviour for a run whose corpus or profile cannot support a measurement:
    a panel of non-numbers reads as a model of zero quality rather than as a
    run that did not measure.

    Attributes
    ----------
    profile : MeasurementProfile
        The measurement profile matched pairs are measured under.
    columns : tuple[str, ...]
        The measured quantities the panel reports; defaults to
        ``PANEL_MEASUREMENT_COLUMNS``.

    Raises
    ------
    ValueError
        If ``columns`` is empty.
    """

    profile: MeasurementProfile
    columns: tuple[str, ...] = PANEL_MEASUREMENT_COLUMNS

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("the measured panel must report at least one column")


class ConditionedValidationScorer:
    """Accumulate per-item detections and base-head scores, reduce to fold metrics.

    Call :meth:`score_item` once per image and :meth:`summary` once at the end;
    :meth:`reset` clears the accumulators.

    Parameters
    ----------
    iou_threshold : float
        Overlap threshold of the confidence-ordered matching behind average
        precision. The reported key is ``val_cilium_ap50`` whatever this value.
    instance_iou_thresholds : tuple[float, ...]
        Overlap thresholds of the optimally assigned instance counts; stored
        distinct and in descending order. Defaults to 0.5 and 0.3.
    measurement_panel : MeasurementPanelSettings | None
        When given, matched cilia are measured and surface distances reported;
        every item then needs its sample id and pixel size.
    instance_filters : tuple[CiliumInstanceFilter, ...]
        Size and shape filters whose surviving instances are counted beside
        the raw ones; every item then needs its pixel size.

    Raises
    ------
    ValueError
        If two filters share a name, no instance threshold is given, a
        threshold lies outside ``(0, 1]``, or two thresholds render to the same
        key suffix (:func:`threshold_suffix`).

    Notes
    -----
    The scorer accumulates across items and reduces once: a single pooled
    precision-recall curve for cilium average precision (so cilium-free images
    neither inflate nor are averaged into the score), mask-level Dice and IoU in
    both their pooled and per-field-of-view reductions, optimally assigned
    instance precision/recall/F1 at each reported overlap threshold, the
    connected-component-count deviation, and either coordinate-localisation
    error or endpoint-side accuracy for the base head, depending on which base
    targets the items carry.

    Instance counting metrics come from the optimal assignment rather than from
    the confidence-ordered pass that produces average precision, because an
    assignment that maximises total agreement is the one that answers "how many
    cilia were found". The two protocols agree on easy images and diverge
    exactly where one prediction plausibly covers several annotations. Average
    precision keeps the confidence-ordered pass, which its definition requires.

    A scorer given a measurement panel also reports what the masks measure, not
    only how far apart they are: symmetric surface distances in micrometres, and
    the per-pair error in each measured quantity against the annotation the
    prediction was assigned to. Those carry micrometres, so such a scorer
    requires each item's sample identity and pixel size and refuses an item
    without them. Per-field measured records are kept, not running sums, so
    they can be resampled over fields of view (:attr:`measured_fields`).
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.5,
        instance_iou_thresholds: tuple[float, ...] = _INSTANCE_IOU_THRESHOLDS,
        measurement_panel: MeasurementPanelSettings | None = None,
        instance_filters: tuple[CiliumInstanceFilter, ...] = (),
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.measurement_panel = measurement_panel
        self.instance_filters = tuple(instance_filters)
        filter_names = [instance_filter.name for instance_filter in self.instance_filters]
        if len(set(filter_names)) != len(filter_names):
            raise ValueError("cilium instance filters must carry distinct names")
        self.instance_iou_thresholds = tuple(
            sorted({float(value) for value in instance_iou_thresholds}, reverse=True)
        )
        if not self.instance_iou_thresholds:
            raise ValueError("at least one instance overlap threshold must be reported")
        for value in self.instance_iou_thresholds:
            if not 0.0 < value <= 1.0:
                raise ValueError(f"instance overlap threshold must lie in (0, 1], got {value}")
        suffixes = {threshold_suffix(value) for value in self.instance_iou_thresholds}
        if len(suffixes) != len(self.instance_iou_thresholds):
            raise ValueError(
                "instance overlap thresholds must stay distinct to two decimal places"
            )
        self.reset()

    def reset(self) -> None:
        """Discard every accumulated item, as before the first :meth:`score_item`."""
        self._detections: list[tuple[float, bool]] = []
        self._gt_total = 0
        self._mask_intersection = 0
        self._mask_predicted = 0
        self._mask_annotated = 0
        self._fov_dice: list[float] = []
        self._fov_iou: list[float] = []
        self._betti0_deviation: list[int] = []
        self._matched: dict[float, list[int]] = {
            threshold: [0, 0, 0] for threshold in self.instance_iou_thresholds
        }
        # One parallel true-positive / false-positive / false-negative triple
        # per configured filter per overlap threshold, accumulated in the same
        # per-item pass as the raw counts above so the filtered figure is scored
        # on the identical predictions.
        self._matched_filtered: dict[str, dict[float, list[int]]] = {
            instance_filter.name: {
                threshold: [0, 0, 0] for threshold in self.instance_iou_thresholds
            }
            for instance_filter in self.instance_filters
        }

        self._base_error_sum = 0.0
        self._base_count = 0
        self._saw_base_coordinate = False
        self._base_side_correct = 0
        self._base_side_count = 0
        self._base_side_no_prediction = 0
        self._saw_base_side = False
        # Per-field measured records, one list per overlap threshold, kept as
        # records rather than running sums because the reported statistic
        # aggregates over fields and an interval resamples them by field.
        self._measured_fields: dict[float, list[FieldMeasurementErrors]] = {
            threshold: [] for threshold in self.instance_iou_thresholds
        }
        # Surface distances in micrometres, one entry per scored field that had
        # a surface on both sides. A field with nothing predicted has no
        # surface, and no distance stands in for a missing one, so it is
        # counted here rather than scored.
        self._surface_average_um: list[float] = []
        self._surface_percentile95_um: list[float] = []
        self._surface_maximum_um: list[float] = []
        self._surface_undefined_fovs = 0
        # Deciliation: a field with no annotated cilia is a fully deciliated
        # (ablated) sample, which the model handles correctly when it predicts
        # nothing there. Counted per field, threshold-independent, so a run that
        # includes ablated samples reports how often the model correctly leaves
        # them empty rather than hallucinating a cilium. The deciliated count is
        # filter-independent (it depends on the annotation); correctly-empty is
        # reported both raw and per configured filter, because a sub-threshold
        # speckle a filter removes is not a cilium the user sees.
        self._deciliated_fovs = 0
        self._correctly_empty_fovs = 0
        self._correctly_empty_filtered: dict[str, int] = {
            instance_filter.name: 0 for instance_filter in self.instance_filters
        }

    def score_item(
        self,
        seg_probs: np.ndarray,
        base_pred: np.ndarray,
        cilium_instances: np.ndarray,
        base_gt: np.ndarray | None = None,
        *,
        base_endpoint_candidates: np.ndarray | None = None,
        base_endpoint_target: np.ndarray | None = None,
        base_endpoint_valid: np.ndarray | None = None,
        sample_id: str | None = None,
        pixel_size_um: float | None = None,
    ) -> None:
        """Score one image's predicted heads against its ground-truth targets.

        The arrays may be a foreground patch or a whole image; the scorer is
        size-agnostic.

        Parameters
        ----------
        seg_probs : np.ndarray
            ``(C, H, W)`` softmax over the segmentation head; class 1 is cilium.
        base_pred : np.ndarray
            ``(H, W)`` base-endpoint logit plane.
        cilium_instances : np.ndarray
            ``(H, W)`` annotated cilium instance labels, 0 for background.
        base_gt : np.ndarray | None
            Base-coordinate target for the localisation error; read only when
            no endpoint-side target is given.
        base_endpoint_candidates, base_endpoint_target, base_endpoint_valid : np.ndarray | None
            The endpoint-side base target; all three or none.
        sample_id : str | None
            The field's identity; required with a measurement panel and refused
            without one.
        pixel_size_um : float | None
            The field's pixel size in micrometres; required with a measurement
            panel or instance filters and refused with neither.

        Raises
        ------
        ValueError
            If a measurement panel is set and ``sample_id`` or ``pixel_size_um``
            is missing; if ``sample_id`` is given without a panel, or
            ``pixel_size_um`` without a panel or filters; if filters are set and
            ``pixel_size_um`` is missing or a filter gates on mean intensity; if
            only some endpoint-side maps are given; and whatever the matching
            and metric functions raise on inconsistent inputs.

        Notes
        -----
        The predicted foreground is the argmax of ``seg_probs`` equal to the
        cilium class; predicted instances are its connected components, each
        scored by its mean cilium probability. For average precision every
        component is matched greedily by score against the annotations at
        ``iou_threshold`` and the ``(score, is_true_positive)`` records are
        pooled across items.

        Mask overlap pools intersection, predicted area and annotated area. Per
        field, Dice is ``2 * intersection / (predicted + annotated)`` and IoU is
        ``intersection / union``; a field with neither a prediction nor an
        annotation has no defined overlap and is left out of the per-field
        reduction rather than scored as agreement.

        The component-count deviation is the number of predicted components
        minus the number of annotated instances.

        A field with no annotated cilia is a deciliated (ablated) field. It is
        correctly empty, raw, when the argmax predicts no cilium component at
        all (the same raw connected-component floor ``val_pred_instances`` and
        the component-count deviation use); per filter, when no instance
        survives that filter (:meth:`_score_filtered_instances`).

        At each instance threshold the raw components are assigned optimally to
        the annotations (``hungarian_instance_matches``): matched pairs are true
        positives, unassigned predictions false positives and unassigned
        annotations false negatives.

        Base head: when the endpoint-side maps are given, correct and scored
        cilia, and scored cilia with no base call, are added from
        ``base_endpoint_side_decisions``; otherwise, when
        ``base_gt`` is given, the summed localisation error and the count of
        base-annotated cilia from ``base_endpoint_error_per_cilium``. With
        neither, the corpus carries no trustworthy base labels, the base head
        is untrained and no base metric accumulates.
        """
        cilium_prob = seg_probs[_CILIUM_CLASS_INDEX]
        pred_foreground = seg_probs.argmax(axis=0) == _CILIUM_CLASS_INDEX
        pred_instances = connected_component_instances(pred_foreground)
        scores = component_mean_scores(cilium_prob, pred_instances)
        detections, n_gt = match_detections(
            pred_instances,
            scores,
            cilium_instances,
            iou_threshold=self.iou_threshold,
        )
        self._detections.extend(detections)
        self._gt_total += n_gt

        intersection, predicted_area, annotated_area = mask_overlap_counts(
            pred_foreground, cilium_instances
        )
        self._mask_intersection += intersection
        self._mask_predicted += predicted_area
        self._mask_annotated += annotated_area
        union = predicted_area + annotated_area - intersection
        if union > 0:
            # An image with neither a prediction nor an annotation has no
            # defined overlap, so it is left out of the per-image reduction
            # rather than scored as agreement; summary() reports how many
            # images were scored.
            self._fov_dice.append(2.0 * intersection / (predicted_area + annotated_area))
            self._fov_iou.append(intersection / union)

        n_pred_components = len(label_ids(pred_instances))
        self._betti0_deviation.append(n_pred_components - n_gt)

        deciliated = n_gt == 0
        if deciliated:
            # A deciliated field. The raw count records the segmentation-head
            # floor (no cilium component at all); the per-filter counts,
            # accumulated in ``_score_filtered_instances``, record the cilia a
            # user sees after the cascade's size/shape gate.
            self._deciliated_fovs += 1
            if n_pred_components == 0:
                self._correctly_empty_fovs += 1

        for threshold in self.instance_iou_thresholds:
            matching = hungarian_instance_matches(
                pred_instances, cilium_instances, iou_threshold=threshold
            )
            counts = self._matched[threshold]
            counts[0] += matching.n_matched
            counts[1] += len(matching.unmatched_predictions)
            counts[2] += len(matching.unmatched_annotations)

        if self.instance_filters:
            self._score_filtered_instances(
                pred_foreground,
                cilium_instances,
                pixel_size_um=pixel_size_um,
                deciliated=deciliated,
            )

        if self.measurement_panel is not None:
            self._score_measurements(
                pred_instances,
                cilium_instances,
                pred_foreground,
                sample_id=sample_id,
                pixel_size_um=pixel_size_um,
            )
        elif sample_id is not None:
            raise ValueError(
                "a sample id was supplied to a scorer with no measurement panel, "
                "so nothing would measure with it; pass measurement_panel to the "
                "scorer or drop the argument"
            )
        elif pixel_size_um is not None and not self.instance_filters:
            raise ValueError(
                "a pixel size was supplied to a scorer with no measurement panel "
                "and no instance filters, so nothing would use it; pass "
                "measurement_panel or instance_filters to the scorer or drop the "
                "argument"
            )


        endpoint_args = (
            base_endpoint_candidates,
            base_endpoint_target,
            base_endpoint_valid,
        )
        if any(arg is not None for arg in endpoint_args):
            if not all(arg is not None for arg in endpoint_args):
                raise ValueError(
                    "endpoint-side scoring requires candidates, target, and valid maps"
                )
            decisions = base_endpoint_side_decisions(
                base_pred,
                base_endpoint_candidates,
                base_endpoint_target,
                base_endpoint_valid,
                cilium_instances,
            )
            self._base_side_correct += sum(int(decision.correct) for decision in decisions)
            self._base_side_count += len(decisions)
            self._base_side_no_prediction += sum(
                1 for decision in decisions if decision.no_prediction_reason is not None
            )
            self._saw_base_side = True
        elif base_gt is not None:
            # Base-endpoint localisation error over base-annotated cilia.
            error_sum, count = base_endpoint_error_per_cilium(base_pred, base_gt, cilium_instances)
            self._base_error_sum += error_sum
            self._base_count += count
            self._saw_base_coordinate = True
        # A corpus may carry no trustworthy base labels. In that closed mode
        # the base head is untrained and no base metric is reported.

    def _score_filtered_instances(
        self,
        pred_foreground: np.ndarray,
        cilium_instances: np.ndarray,
        *,
        pixel_size_um: float | None,
        deciliated: bool = False,
    ) -> None:
        """Match each filter's surviving instances against the annotations.

        The filter's area and diameter floors are physical, so it needs the
        sample's pixel size; a filter configured without one cannot be applied
        and the item is refused rather than scored as though unfiltered. The
        cascade's own :func:`cilium_instances_from_binary` runs on the same
        argmax foreground the raw count used, then the length bounds
        every cilium run passes through (:func:`bound_cilium_labels`),
        so the filtered figure counts the cilia a user's run keeps and differs
        from the raw one only in which components survive, not in the forward
        pass that produced them. Filtered figures exist only for a scorer
        given instance filters; the raw figures do not pass through either.
        """

        if pixel_size_um is None:
            raise ValueError(
                "cilium instance filters gate on a physical area and diameter, so "
                "each scored item needs its pixel size; none was supplied"
            )
        for instance_filter in self.instance_filters:
            if instance_filter.min_mean_intensity > 0.0:
                raise ValueError(
                    f"filter {instance_filter.name!r} gates on mean intensity, "
                    "which validation scoring does not carry the raw channel for; "
                    "score an intensity-gated filter through the cascade runner"
                )
            instances = cilium_instances_from_binary(
                pred_foreground,
                pixel_size_um=float(pixel_size_um),
                min_max_diameter_um=instance_filter.min_max_diameter_um,
                min_aspect_ratio=instance_filter.min_aspect_ratio,
                min_object_area_um2=instance_filter.min_object_area_um2,
                intensity_image=None,
                min_mean_intensity=0.0,
            )
            filtered_instances, _report = bound_cilium_labels(
                instances, pixel_size_um=float(pixel_size_um), bounds=CiliumLengthBounds()
            )
            if deciliated:
                # On an ablated field, the model handled it correctly under this
                # filter when no instance survived the size/shape gate.
                n_filtered = len(label_ids(filtered_instances))
                if n_filtered == 0:
                    self._correctly_empty_filtered[instance_filter.name] += 1
            counts_by_threshold = self._matched_filtered[instance_filter.name]
            for threshold in self.instance_iou_thresholds:
                matching = hungarian_instance_matches(
                    filtered_instances, cilium_instances, iou_threshold=threshold
                )
                counts = counts_by_threshold[threshold]
                counts[0] += matching.n_matched
                counts[1] += len(matching.unmatched_predictions)
                counts[2] += len(matching.unmatched_annotations)

    def _score_measurements(
        self,
        pred_instances: np.ndarray,
        cilium_instances: np.ndarray,
        pred_foreground: np.ndarray,
        *,
        sample_id: str | None,
        pixel_size_um: float | None,
    ) -> None:
        """Measure one field's matched pairs and its mask surface distances.

        Both quantities carry micrometres, so both refuse to proceed without a
        physical scale rather than assuming one. The identity of the field is
        required for the same reason the values are: an interval resampled over
        fields has to know which field a record came from.
        """

        if pixel_size_um is None or sample_id is None:
            raise ValueError(
                "the measured panel reports micrometres per field of view, so "
                "each scored item needs its sample id and pixel size; neither "
                "has a defensible default"
            )
        panel = self.measurement_panel
        assert panel is not None  # guarded by the caller
        measured = measure_field_pairs_at_thresholds(
            pred_instances,
            cilium_instances,
            profile=panel.profile,
            pixel_size_um=float(pixel_size_um),
            sample_id=str(sample_id),
            iou_thresholds=self.instance_iou_thresholds,
            columns=panel.columns,
        )
        for threshold, record in measured.items():
            self._measured_fields[threshold].append(record)

        annotated_foreground = np.asarray(cilium_instances) > 0
        if not annotated_foreground.any() or not np.asarray(pred_foreground).any():
            # A surface distance needs a surface on both sides. A field with
            # nothing annotated or nothing predicted has none, and substituting
            # a number for the missing side would report agreement or
            # disagreement that was never measured.
            self._surface_undefined_fovs += 1
            return
        summary = surface_distance_summary(
            np.ascontiguousarray(np.asarray(pred_foreground, dtype=bool)),
            np.ascontiguousarray(annotated_foreground),
            float(pixel_size_um),
        )
        self._surface_average_um.append(float(summary["average_symmetric_um"]))
        self._surface_percentile95_um.append(float(summary["percentile95_hausdorff_um"]))
        self._surface_maximum_um.append(float(summary["maximum_symmetric_um"]))

    @property
    def measured_fields(self) -> dict[float, tuple[FieldMeasurementErrors, ...]]:
        """The per-field measured records, by overlap threshold.

        Exposed so a caller can resample them for intervals; :meth:`summary`
        computes no interval, so none is paid for on every monitored epoch.
        Empty tuples when the scorer has no measurement panel.
        """

        return {
            threshold: tuple(records)
            for threshold, records in self._measured_fields.items()
        }

    def summary(self) -> dict[str, float]:
        """Reduce the accumulators to the fold's reported validation metrics.

        Returns
        -------
        dict[str, float]
            Always: ``val_cilium_ap50``, ``val_mask_dice``, ``val_mask_iou``,
            ``val_mask_dice_per_fov``, ``val_mask_iou_per_fov``,
            ``val_mask_scored_fovs``, ``val_betti0_error``,
            ``val_betti0_signed``, ``val_pred_instances``,
            ``val_gt_instances``, ``val_deciliated_fovs``,
            ``val_correctly_empty_fovs``, and per instance threshold
            ``val_instance_{precision,recall,f1}_<suffix>`` and
            ``val_{true,false}_positives_<suffix>``,
            ``val_false_negatives_<suffix>``. Per filter, the same instance
            keys with suffix ``<filter>_<suffix>`` and
            ``val_correctly_empty_fovs_<filter>``. With endpoint-side items,
            ``val_base_endpoint_side_accuracy``,
            ``val_base_endpoint_side_count`` and
            ``val_base_endpoint_side_no_prediction_count``; with base-coordinate items,
            ``val_base_endpoint_error_px``. With a measurement panel, the
            surface-distance keys and the measured panel of
            ``panel_metrics`` per threshold.

        Notes
        -----
        - ``val_cilium_ap50``: all-points average precision over the pooled
          detections (``average_precision_from_detections``); with no
          annotation anywhere, 1.0 if nothing was predicted and 0.0 otherwise.
        - ``val_mask_dice`` = 2·ΣI / (ΣP + ΣA) and ``val_mask_iou`` =
          ΣI / (ΣP + ΣA − ΣI), pooled over items; 1.0 when the denominator is
          zero (nothing predicted and nothing annotated anywhere is exact
          agreement, the convention average precision uses for a corpus with
          no cilia).
        - ``val_mask_{dice,iou}_per_fov``: means over the fields with a nonzero
          union, whose number is ``val_mask_scored_fovs``; 1.0 when there is
          none.
        - ``val_betti0_error`` and ``val_betti0_signed``: mean absolute and
          mean signed component-count deviation over items; 0.0 with no items.
        - ``val_pred_instances``: predicted components over all items;
          ``val_gt_instances``: annotated instances over all items.
        - Instance precision and recall come from ``detection_rates`` and are
          NaN where their denominator is zero; true positives, false positives
          and false negatives are reported as counts so the match rate is
          readable without back-solving it from a score.
        - ``val_base_endpoint_side_accuracy``: correct over scored cilia, 0.0
          with none scored; ``val_base_endpoint_side_count``: scored cilia.
          ``val_base_endpoint_side_no_prediction_count``: scored cilia with no
          base call because their two pooled end scores were not both finite;
          they are in the count and not correct.
          ``val_base_endpoint_error_px``: summed localisation error divided
          by the number of base-annotated cilia, in pixels of the scored grid,
          0.0 with none.
        - Surface distances (``val_surface_assd_um``, ``val_surface_hd95_um``,
          ``val_surface_hausdorff_um``) are means, in micrometres, over the
          fields that had a surface on both sides; they are omitted when no
          field had. ``val_surface_scored_fovs`` and
          ``val_surface_undefined_fovs`` count the fields that did and did
          not, reported rather than folded in, so a panel resting on three
          fields of ten cannot read as one resting on ten.
        """
        pooled_ap = average_precision_from_detections(self._detections, self._gt_total)
        base_error = self._base_error_sum / self._base_count if self._base_count else 0.0
        base_side_accuracy = (
            self._base_side_correct / self._base_side_count if self._base_side_count else 0.0
        )
        pooled_denominator = self._mask_predicted + self._mask_annotated
        pooled_union = pooled_denominator - self._mask_intersection
        # Nothing predicted anywhere and nothing annotated anywhere is exact
        # agreement, the same convention average precision uses for a corpus
        # with no cilia at all.
        pooled_dice = (
            1.0 if pooled_denominator == 0 else 2.0 * self._mask_intersection / pooled_denominator
        )
        pooled_iou = 1.0 if pooled_union == 0 else self._mask_intersection / pooled_union
        scored_fovs = len(self._fov_dice)
        per_fov_dice = float(np.mean(self._fov_dice)) if scored_fovs else 1.0
        per_fov_iou = float(np.mean(self._fov_iou)) if scored_fovs else 1.0
        deviations = np.asarray(self._betti0_deviation, dtype=np.float64)
        betti0_error = float(np.mean(np.abs(deviations))) if deviations.size else 0.0
        betti0_signed = float(np.mean(deviations)) if deviations.size else 0.0

        metrics = {
            "val_cilium_ap50": float(pooled_ap),
            "val_mask_dice": float(pooled_dice),
            "val_mask_iou": float(pooled_iou),
            "val_mask_dice_per_fov": per_fov_dice,
            "val_mask_iou_per_fov": per_fov_iou,
            "val_mask_scored_fovs": float(scored_fovs),
            "val_betti0_error": betti0_error,
            "val_betti0_signed": betti0_signed,
            "val_pred_instances": float(len(self._detections)),
            "val_gt_instances": float(self._gt_total),
            "val_deciliated_fovs": float(self._deciliated_fovs),
            "val_correctly_empty_fovs": float(self._correctly_empty_fovs),
        }
        for threshold in self.instance_iou_thresholds:
            true_positives, unmatched_predictions, unmatched_annotations = self._matched[threshold]
            rates = detection_rates(
                true_positives, unmatched_predictions, unmatched_annotations
            )
            suffix = threshold_suffix(threshold)
            metrics[f"val_instance_precision_{suffix}"] = rates.precision_or_nan()
            metrics[f"val_instance_recall_{suffix}"] = rates.recall_or_nan()
            metrics[f"val_instance_f1_{suffix}"] = rates.f1
            # A prediction left unassigned is this threshold's false positive
            # and an annotation left unassigned is its false negative, so the
            # counts carry the established names. Reporting them at all is
            # what makes the match rate readable without back-solving it from
            # a score.
            metrics[f"val_true_positives_{suffix}"] = float(true_positives)
            metrics[f"val_false_positives_{suffix}"] = float(unmatched_predictions)
            metrics[f"val_false_negatives_{suffix}"] = float(unmatched_annotations)
        for instance_filter in self.instance_filters:
            counts_by_threshold = self._matched_filtered[instance_filter.name]
            for threshold in self.instance_iou_thresholds:
                true_positives, unmatched_predictions, unmatched_annotations = (
                    counts_by_threshold[threshold]
                )
                rates = detection_rates(
                    true_positives, unmatched_predictions, unmatched_annotations
                )
                suffix = f"{instance_filter.name}_{threshold_suffix(threshold)}"
                metrics[f"val_instance_precision_{suffix}"] = rates.precision_or_nan()
                metrics[f"val_instance_recall_{suffix}"] = rates.recall_or_nan()
                metrics[f"val_instance_f1_{suffix}"] = rates.f1
                metrics[f"val_true_positives_{suffix}"] = float(true_positives)
                metrics[f"val_false_positives_{suffix}"] = float(unmatched_predictions)
                metrics[f"val_false_negatives_{suffix}"] = float(unmatched_annotations)
            # Deciliation correctly-empty under this filter (the deciliated
            # denominator is shared and reported once, raw, above).
            metrics[f"val_correctly_empty_fovs_{instance_filter.name}"] = float(
                self._correctly_empty_filtered[instance_filter.name]
            )
        if self._saw_base_coordinate:
            metrics["val_base_endpoint_error_px"] = float(base_error)
        if self._saw_base_side:
            metrics["val_base_endpoint_side_accuracy"] = float(base_side_accuracy)
            metrics["val_base_endpoint_side_count"] = float(self._base_side_count)
            metrics["val_base_endpoint_side_no_prediction_count"] = float(
                self._base_side_no_prediction
            )
        if self.measurement_panel is not None:
            # Means over fields with a surface on both sides; both counts are
            # reported (see Notes).
            metrics["val_surface_undefined_fovs"] = float(self._surface_undefined_fovs)
            metrics["val_surface_scored_fovs"] = float(len(self._surface_average_um))
            if self._surface_average_um:
                metrics["val_surface_assd_um"] = float(np.mean(self._surface_average_um))
                metrics["val_surface_hd95_um"] = float(
                    np.mean(self._surface_percentile95_um)
                )
                metrics["val_surface_hausdorff_um"] = float(
                    np.mean(self._surface_maximum_um)
                )
            for threshold in self.instance_iou_thresholds:
                metrics.update(
                    panel_metrics(
                        self._measured_fields[threshold],
                        suffix=threshold_suffix(threshold),
                        columns=self.measurement_panel.columns,
                    )
                )
        return metrics
