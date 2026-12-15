"""Run a nucleus-conditioned cilium model on (DAPI, ARL13B) planes. Decode instances,
parent votes and base coordinates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from skimage.measure import regionprops

from ciliascope.data.labels import label_ids
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import require_non_negative_float, require_positive_float
from ciliascope.data.image_normalization import (
    DEFAULT_PERCENTILE_PARAMS,
    apply_image_normalization,
)
from ciliascope.inference.postprocess.base_endpoint_side import (
    base_points_as_float,
    endpoint_side_base_points,
)
from ciliascope.inference.postprocess.cilium_instances import cilium_instances_from_binary
from ciliascope.inference.postprocess.nucleus_postprocess import (
    nucleus_labels_one_piece_each,
)
from ciliascope.inference.conditioned_cascade_result import (
    CascadeProvenance,
    ParentHeadEvidence,
)
from ciliascope.inference.legacy_runners.architectures.conditioned_cilium_net import ConditionedCiliumNet
from ciliascope.training.objectives.assignment_target import (
    NucleusBoundaryIndex,
    nearest_nucleus_by_boundary,
)
from ciliascope.training.objectives.base_orientation_target import (
    BASE_TARGET_COORDINATE_HEATMAP_V1,
    BASE_TARGET_ENDPOINT_SIDE_V1,
    BASE_TARGET_UNAVAILABLE_V1,
    base_target_representation_payload,
    resolve_base_target_representation,
)
from ciliascope.benchmarking.metrics.cilium_instance_metrics import (
    component_mean_scores,
    connected_component_instances,
)
from ciliascope.training.nnunet.whole_image_forward import whole_image_forward_context
from ciliascope.training.nucleus.prior import PriorRepresentation, nucleus_prior_raster

# A nucleus runner maps a (2, H, W) dapi/arl13b image and pixel size to a
# nucleus instance mask. Injecting it keeps the cascade decoupled from the
# concrete nucleus model.
NucleusRunner = Callable[[np.ndarray, float], np.ndarray]

_CILIUM_CLASS_INDEX = 1

# Default operating threshold on the per-cilium orphan-confidence
# probability: the natural BCE decision boundary. The artifact records no
# calibrated operating point, so a run uses this one unless the caller
# passes another.
_DEFAULT_ORPHAN_THRESHOLD = 0.5


@dataclass(frozen=True)
class CiliumPostprocessingFilter:
    """Physical post-processing thresholds for ``cilium_instances_from_binary``.

    Stores ``min_max_diameter_um`` (µm) and ``min_aspect_ratio`` (either 0 disables
    the short-and-round rule), positive ``min_object_area_um2`` (µm²), and
    raw-intensity ``min_mean_intensity`` (0 disables).
    """

    min_max_diameter_um: float
    min_aspect_ratio: float
    min_object_area_um2: float
    min_mean_intensity: float = 0.0


@dataclass(frozen=True)
class ConditionedCiliumResult:
    """Cascade output for one field: ``(H, W)`` cilium and one-piece nucleus labels,
    ``parent_assignments``, ``(row, col)`` ``base_coordinates`` (px), ``provenance``,
    ``phase_durations_s`` (s), ``object_counts``, ``detection_scores``,
    ``parent_head_evidence``, and ``nucleus_stray_pieces_dropped``.
    """

    cilium_instances: np.ndarray
    parent_assignments: dict[int, int | None]
    base_coordinates: dict[int, tuple[float, float]]
    provenance: CascadeProvenance
    nucleus_instances: np.ndarray
    phase_durations_s: dict[str, float]
    object_counts: dict[str, int]
    detection_scores: dict[int, float] = dc_field(default_factory=dict)
    parent_head_evidence: dict[int, ParentHeadEvidence] = dc_field(
        default_factory=dict
    )
    # Stray pieces of nucleus labels removed before the prior was drawn and
    # parents were assigned; their pixels are not in ``nucleus_instances``.
    nucleus_stray_pieces_dropped: int = 0

    @property
    def cilium_ids(self) -> list[int]:
        return list(label_ids(self.cilium_instances))


def _nucleus_geometry(
    nucleus_instances: np.ndarray,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    centroids: dict[int, np.ndarray] = {}
    coordinates: dict[int, np.ndarray] = {}
    for region in regionprops(np.asarray(nucleus_instances)):
        label = int(region.label)
        centroids[label] = np.asarray(region.centroid, dtype=np.float64)
        coordinates[label] = np.asarray(region.coords)
    return centroids, coordinates


def _read_filter_settings(
    manifest: Mapping[str, object],
) -> CiliumPostprocessingFilter | None:
    raw = manifest.get("filter_settings")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("filter_settings must be a mapping when present")
    missing = [
        key
        for key in (
            "min_max_diameter_um",
            "min_aspect_ratio",
            "min_object_area_um2",
        )
        if key not in raw
    ]
    if missing:
        raise ValueError("filter_settings missing " + ", ".join(sorted(missing)))
    return CiliumPostprocessingFilter(
        # Either short-and-round threshold at 0 turns the rule off.
        min_max_diameter_um=require_non_negative_float(
            raw["min_max_diameter_um"],
            "min_max_diameter_um",
        ),
        min_aspect_ratio=require_non_negative_float(raw["min_aspect_ratio"], "min_aspect_ratio"),
        min_object_area_um2=require_positive_float(
            raw["min_object_area_um2"],
            "min_object_area_um2",
        ),
        min_mean_intensity=require_non_negative_float(
            raw.get("min_mean_intensity", 0.0),
            "min_mean_intensity",
        ),
    )


def _filtered_cilium_instances(
    foreground: np.ndarray,
    *,
    pixel_size_um: float | None,
    min_max_diameter_um: float | None,
    min_aspect_ratio: float | None,
    min_object_area_um2: float | None,
    intensity_image: np.ndarray | None,
    min_mean_intensity: float | None,
) -> np.ndarray:
    # The pixel size alone requests no filter: the endpoint-side base decode
    # needs it too, so a run passes it whether or not it filters.
    requested = any(
        value is not None
        for value in (
            min_max_diameter_um,
            min_aspect_ratio,
            min_object_area_um2,
            min_mean_intensity,
        )
    )
    if not requested:
        return connected_component_instances(foreground)
    missing = [
        name
        for name, value in (
            ("pixel_size_um", pixel_size_um),
            ("min_max_diameter_um", min_max_diameter_um),
            ("min_aspect_ratio", min_aspect_ratio),
            ("min_object_area_um2", min_object_area_um2),
        )
        if value is None
    ]
    if missing:
        raise ValueError("conditioned cilium post-processing filters require " + ", ".join(missing))
    return cilium_instances_from_binary(
        foreground,
        pixel_size_um=float(pixel_size_um),
        min_max_diameter_um=float(min_max_diameter_um),
        min_aspect_ratio=float(min_aspect_ratio),
        min_object_area_um2=float(min_object_area_um2),
        intensity_image=intensity_image,
        min_mean_intensity=0.0 if min_mean_intensity is None else float(min_mean_intensity),
    )


def assemble_cascade_result(
    seg_logits: np.ndarray,
    assign_offset: np.ndarray,
    orphan_prob: np.ndarray,
    base_heatmap: np.ndarray,
    nucleus_instances: np.ndarray,
    provenance: CascadeProvenance,
    *,
    orphan_threshold: float = _DEFAULT_ORPHAN_THRESHOLD,
    pixel_size_um: float | None = None,
    min_max_diameter_um: float | None = None,
    min_aspect_ratio: float | None = None,
    min_object_area_um2: float | None = None,
    intensity_image: np.ndarray | None = None,
    min_mean_intensity: float | None = None,
    base_target_representation: str = BASE_TARGET_COORDINATE_HEATMAP_V1,
) -> ConditionedCiliumResult:
    """Decode (2, H, W) class logits and (drow, dcol) pixel offsets with (H, W) orphan
    probabilities and base scores. Filtering requires calibration and all three size
    thresholds.

    Above the mean orphan threshold leave the cilium unassigned. Otherwise match the
    mean vote to a containing or nearest nucleus if available. Bases use a
    within-mask peak or calibrated endpoint scores when supported.
    """
    valid_representations = (
        BASE_TARGET_COORDINATE_HEATMAP_V1,
        BASE_TARGET_ENDPOINT_SIDE_V1,
        BASE_TARGET_UNAVAILABLE_V1,
    )
    if base_target_representation not in valid_representations:
        raise ValueError(
            "base_target_representation must be one of "
            f"{list(valid_representations)}, "
            f"got {base_target_representation!r}"
        )
    foreground = seg_logits.argmax(axis=0) == _CILIUM_CLASS_INDEX
    cilium_instances = _filtered_cilium_instances(
        foreground,
        pixel_size_um=pixel_size_um,
        min_max_diameter_um=min_max_diameter_um,
        min_aspect_ratio=min_aspect_ratio,
        min_object_area_um2=min_object_area_um2,
        intensity_image=intensity_image,
        min_mean_intensity=min_mean_intensity,
    )

    centroids, nucleus_coordinates = _nucleus_geometry(nucleus_instances)
    nucleus_labels = sorted(centroids)
    nucleus_spatial_index = (
        NucleusBoundaryIndex.from_coordinates(nucleus_labels, nucleus_coordinates)
        if nucleus_labels
        else None
    )

    parent_assignments: dict[int, int | None] = {}
    base_coordinates: dict[int, tuple[float, float]] = {}
    parent_head_evidence: dict[int, ParentHeadEvidence] = {}
    for region in regionprops(cilium_instances):
        cilium_id = int(region.label)
        rows, cols = np.asarray(region.coords).T

        # The voted point is computed for every cilium, including orphans
        # and cilia with no nucleus to snap to. The offset head emits a
        # vote regardless of what the orphan head decided, and recording
        # it uniformly means the evidence can be compared across all
        # three outcomes rather than only where it changed the answer.
        mean_orphan_probability = float(orphan_prob[rows, cols].mean())
        voted_row = float((rows + assign_offset[0, rows, cols]).mean())
        voted_col = float((cols + assign_offset[1, rows, cols]).mean())

        if mean_orphan_probability > orphan_threshold:
            parent_assignments[cilium_id] = None  # the orphan head fired
        elif not nucleus_labels:
            parent_assignments[cilium_id] = None  # no nucleus to snap to
        else:
            parent_assignments[cilium_id] = nearest_nucleus_by_boundary(
                nucleus_instances,
                nucleus_labels,
                np.array([voted_row, voted_col]),
                spatial_index=nucleus_spatial_index,
            )

        # Measured against the assigned nucleus's centroid, which is what
        # the offset head was trained to point at. Inference snaps to the
        # nearest boundary instead, so this distance is also the only
        # record of how far the two disagreed on this cilium.
        assigned = parent_assignments[cilium_id]
        centroid_distance_px: float | None = None
        if assigned is not None:
            centroid = centroids[int(assigned)]
            centroid_distance_px = float(
                np.hypot(voted_row - centroid[0], voted_col - centroid[1])
            )
        parent_head_evidence[cilium_id] = ParentHeadEvidence(
            voted_row=voted_row,
            voted_col=voted_col,
            centroid_distance_px=centroid_distance_px,
            mean_orphan_probability=mean_orphan_probability,
        )

        # Endpoint-side points are decided for every cilium at once below, by
        # the rule the validation panel scores; an unavailable target emits none.
        if base_target_representation == BASE_TARGET_COORDINATE_HEATMAP_V1:
            base_index = int(np.argmax(base_heatmap[rows, cols]))
            base_coordinates[cilium_id] = (float(rows[base_index]), float(cols[base_index]))

    if base_target_representation == BASE_TARGET_ENDPOINT_SIDE_V1:
        if pixel_size_um is None:
            raise ValueError(
                "an endpoint-side base decode traces each cilium's centre line, "
                "which needs the image's pixel_size_um"
            )
        base_coordinates = base_points_as_float(
            endpoint_side_base_points(
                cilium_instances, base_heatmap, pixel_size_um=float(pixel_size_um)
            )
        )

    object_counts = {
        "nucleus_instances": len(nucleus_labels),
        "cilium_instances": len(parent_assignments),
    }
    return ConditionedCiliumResult(
        cilium_instances=cilium_instances,
        parent_assignments=parent_assignments,
        base_coordinates=base_coordinates,
        provenance=provenance,
        nucleus_instances=np.asarray(nucleus_instances),
        phase_durations_s={},
        object_counts=object_counts,
        parent_head_evidence=parent_head_evidence,
    )


class ConditionedCiliumRunner:
    """Nucleus-then-cilium cascade runner holding ``ConditionedCiliumNet`` in eval mode
    with ``deep_supervision=False`` on ``device`` (default CPU).
    """

    def __init__(
        self,
        model: ConditionedCiliumNet,
        *,
        nucleus_runner: NucleusRunner,
        prior_representation: PriorRepresentation,
        normalization_scheme: str,
        normalization_params: Mapping[str, object],
        provenance: CascadeProvenance,
        filter_settings: CiliumPostprocessingFilter | None = None,
        orphan_threshold: float = _DEFAULT_ORPHAN_THRESHOLD,
        base_target_representation: Mapping[str, str] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        # Deep supervision off: inference reads the full-resolution seg map.
        model.deep_supervision = False
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.model = model.to(self.device).eval()
        self.nucleus_runner = nucleus_runner
        self.prior_representation = prior_representation
        self.normalization_scheme = normalization_scheme
        self.normalization_params = dict(normalization_params)
        self.provenance = provenance
        self.filter_settings = filter_settings
        self.orphan_threshold = float(orphan_threshold)
        self.base_target_representation = (
            resolve_base_target_representation(
                {"base_target_representation": base_target_representation}
            )
            if base_target_representation is not None
            else base_target_representation_payload(BASE_TARGET_COORDINATE_HEATMAP_V1)
        )

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: str | Path,
        *,
        nucleus_runner: NucleusRunner,
        orphan_threshold: float = _DEFAULT_ORPHAN_THRESHOLD,
        device: torch.device | str | None = None,
    ) -> ConditionedCiliumRunner:
        """Load a ``ConditionedCiliumRunner`` from an artifact directory containing
        ``model.yaml`` and safetensors weights.

        Validates the artifact with ``verify_hashes=False``, requires an explicit
        ``normalization_scheme`` (defaulting ``normalization_params`` to
        ``DEFAULT_PERCENTILE_PARAMS`` if omitted), and parses optional
        ``filter_settings``. Raises ``ConditionedCiliumArtifactError``,
        ``ValueError``, ``TypeError``, or ``RuntimeError`` on invalid manifest,
        missing normalization, bad filters, or weight mismatch.
        """
        from ciliascope.contracts.conditioned_artifacts import (
            validate_conditioned_cilium_artifact,
        )
        from ciliascope.inference.legacy_runners.architectures.conditioned_cilium_net import (
            load_conditioned_cilium_weights,
        )

        artifact_dir = Path(artifact_dir)
        manifest = read_yaml(artifact_dir / "model.yaml")
        artifact = validate_conditioned_cilium_artifact(
            artifact_dir,
            verify_hashes=False,
            strict_ancestry=False,
        )
        base_target_representation = artifact.base_target_representation
        model = ConditionedCiliumNet(**dict(manifest["model_kwargs"]))
        # The loader accepts both full-state safetensors files and files that
        # store the aliased trunk weights once.
        load_conditioned_cilium_weights(
            model,
            artifact_dir / str(manifest["weights_path"]),
        )

        provenance = CascadeProvenance(
            nucleus_model_id=artifact.nucleus_model_id,
            nucleus_prior_source_model_id=artifact.nucleus_prior_source_model_id,
            cilium_artifact_fingerprint=artifact.artifact_fingerprint,
            training_commit=artifact.training_commit,
            prior_source=artifact.prior_source,
        )
        # The normalization scheme must be recorded in the artifact, not
        # guessed: serving a model under a different normalization than it
        # trained with is a silent off-distribution error. Params may be
        # absent for the percentile scheme (it has documented defaults); a
        # parametric scheme with missing params raises later, loudly, in
        # apply_image_normalization.
        if "normalization_scheme" not in manifest:
            raise ValueError(
                f"cilium artifact at {artifact_dir} does not record "
                "normalization_scheme; refusing to guess the normalization a "
                "trained model was served-off-distribution under"
            )
        normalization_params = manifest.get("normalization_params")
        return cls(
            model,
            nucleus_runner=nucleus_runner,
            prior_representation=str(manifest["prior_representation"]),
            normalization_scheme=str(manifest["normalization_scheme"]),
            normalization_params=(
                dict(DEFAULT_PERCENTILE_PARAMS)
                if normalization_params is None
                else dict(normalization_params)
            ),
            provenance=provenance,
            filter_settings=_read_filter_settings(manifest),
            orphan_threshold=orphan_threshold,
            base_target_representation=base_target_representation,
            device=device,
        )

    def run(
        self,
        image_dapi_arl13b: np.ndarray,
        *,
        pixel_size_um: float,
        min_max_diameter_um: float | None = None,
        min_aspect_ratio: float | None = None,
        min_object_area_um2: float | None = None,
        min_mean_intensity: float | None = None,
    ) -> ConditionedCiliumResult:
        """Run the cascade on a raw ``(2, H, W)`` ``(dapi, arl13b)`` image at
        ``pixel_size_um`` (µm/px).

        Enforces one-piece nucleus labels, builds the nucleus prior, normalizes both
        channels, zero-pads a 4th channel when ``model.in_channels == 4``, forwards
        the network, applies artifact or overridden filters, and returns
        ``ConditionedCiliumResult`` with detection scores and phase timings. Raises
        ``ValueError`` on non-``(2, H, W)`` input, unsupported channel count, or
        incomplete filter overrides.
        """
        total_started = perf_counter()
        image = np.asarray(image_dapi_arl13b, dtype=np.float32)
        if image.ndim != 3 or image.shape[0] != 2:
            raise ValueError(f"expected a (2, H, W) dapi/arl13b image, got {image.shape}")
        height, width = image.shape[-2:]

        phase_started = perf_counter()
        # The nucleus runner is called here directly, not through the
        # harness that post-processes a nucleus run of its own, so its
        # labels are made one connected piece each here. The prior, the
        # parent of each cilium and the nucleus labels the cascade returns
        # are then all read from the same one-piece nuclei.
        nuclei = nucleus_labels_one_piece_each(
            np.asarray(self.nucleus_runner(image, pixel_size_um))
        )
        nucleus_instances = nuclei.labels
        nucleus_seconds = perf_counter() - phase_started
        phase_started = perf_counter()
        prior = nucleus_prior_raster(nucleus_instances, representation=self.prior_representation)
        prior_seconds = perf_counter() - phase_started
        phase_started = perf_counter()
        normalized = apply_image_normalization(
            image, scheme=self.normalization_scheme, params=self.normalization_params
        )
        stacked_channels = [normalized[0], normalized[1], prior]
        if int(self.model.in_channels) == 4:
            stacked_channels.append(np.zeros_like(prior, dtype=np.float32))
        elif int(self.model.in_channels) != 3:
            raise ValueError(
                "conditioned cilium runner can serve only 3- or 4-channel "
                f"artifacts from two-channel inference input, got model "
                f"in_channels={self.model.in_channels}"
            )
        stacked = np.ascontiguousarray(np.stack(stacked_channels, axis=0), dtype=np.float32)
        normalization_seconds = perf_counter() - phase_started

        phase_started = perf_counter()
        seg_logits, assign_offset, orphan_prob, base_heatmap = self._forward(stacked, height, width)
        cilium_seconds = perf_counter() - phase_started
        filter_settings = self._resolve_filter_settings(
            min_max_diameter_um=min_max_diameter_um,
            min_aspect_ratio=min_aspect_ratio,
            min_object_area_um2=min_object_area_um2,
            min_mean_intensity=min_mean_intensity,
        )
        filter_kwargs: dict[str, object] = {"pixel_size_um": pixel_size_um}
        if filter_settings is not None:
            filter_kwargs = {
                "pixel_size_um": pixel_size_um,
                "min_max_diameter_um": filter_settings.min_max_diameter_um,
                "min_aspect_ratio": filter_settings.min_aspect_ratio,
                "min_object_area_um2": filter_settings.min_object_area_um2,
                "intensity_image": image[1],
                "min_mean_intensity": filter_settings.min_mean_intensity,
            }
        phase_started = perf_counter()
        result = assemble_cascade_result(
            seg_logits,
            assign_offset,
            orphan_prob,
            base_heatmap,
            nucleus_instances,
            self.provenance,
            orphan_threshold=self.orphan_threshold,
            base_target_representation=self.base_target_representation["version"],
            **filter_kwargs,
        )
        detection_scores = component_mean_scores(
            seg_logits[_CILIUM_CLASS_INDEX],
            result.cilium_instances,
        )
        postprocessing_seconds = perf_counter() - phase_started
        return replace(
            result,
            detection_scores=detection_scores,
            nucleus_stray_pieces_dropped=nuclei.stray_pieces_dropped,
            phase_durations_s={
                "nucleus_inference": nucleus_seconds,
                "nucleus_prior": prior_seconds,
                "normalization": normalization_seconds,
                "cilium_inference": cilium_seconds,
                "postprocessing": postprocessing_seconds,
                "total": perf_counter() - total_started,
            },
        )

    def _resolve_filter_settings(
        self,
        *,
        min_max_diameter_um: float | None,
        min_aspect_ratio: float | None,
        min_object_area_um2: float | None,
        min_mean_intensity: float | None,
    ) -> CiliumPostprocessingFilter | None:
        defaults = self.filter_settings
        if (
            defaults is None
            and min_max_diameter_um is None
            and min_aspect_ratio is None
            and min_object_area_um2 is None
            and min_mean_intensity is None
        ):
            return None

        def _value(
            override: float | None,
            attr: str,
            *,
            required: bool,
        ) -> float | None:
            if override is not None:
                return float(override)
            if defaults is not None:
                return float(getattr(defaults, attr))
            if required:
                return None
            return 0.0

        resolved_min_max = _value(
            min_max_diameter_um,
            "min_max_diameter_um",
            required=True,
        )
        resolved_aspect = _value(
            min_aspect_ratio,
            "min_aspect_ratio",
            required=True,
        )
        resolved_area = _value(
            min_object_area_um2,
            "min_object_area_um2",
            required=True,
        )
        resolved_mean = _value(
            min_mean_intensity,
            "min_mean_intensity",
            required=False,
        )
        missing = [
            name
            for name, value in (
                ("min_max_diameter_um", resolved_min_max),
                ("min_aspect_ratio", resolved_aspect),
                ("min_object_area_um2", resolved_area),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "conditioned cilium filter overrides require "
                + ", ".join(missing)
                + " when the artifact has no filter_settings defaults"
            )
        return CiliumPostprocessingFilter(
            min_max_diameter_um=require_non_negative_float(resolved_min_max, "min_max_diameter_um"),
            min_aspect_ratio=require_non_negative_float(resolved_aspect, "min_aspect_ratio"),
            min_object_area_um2=require_positive_float(resolved_area, "min_object_area_um2"),
            min_mean_intensity=require_non_negative_float(resolved_mean, "min_mean_intensity"),
        )

    def _forward(
        self, stacked: np.ndarray, height: int, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seg, offset, orphan_logits, base_heatmap = forward_full_image_heads(
            self.model,
            stacked,
            device=self.device,
        )
        orphan_prob = _sigmoid(orphan_logits)
        return seg, offset, orphan_prob, base_heatmap


def forward_full_image_heads(
    model: ConditionedCiliumNet, stacked: np.ndarray, *, device: torch.device | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-pad ``(C, H, W)`` input to ``model.downsampling_factor``, run one forward
    pass, and return cropped float32 ``(seg_logits (2, H, W), assign_offset (2, H,
    W), orphan_logits (H, W), base_heatmap_logits (H, W))``.
    """
    factor = model.downsampling_factor
    height, width = int(stacked.shape[-2]), int(stacked.shape[-1])
    padded_h = _round_up(height, factor)
    padded_w = _round_up(width, factor)
    padded = np.zeros((stacked.shape[0], padded_h, padded_w), dtype=np.float32)
    padded[:, :height, :width] = stacked
    tensor = torch.from_numpy(padded).float().unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    with whole_image_forward_context(tensor.device):
        out = model(tensor)
    seg = out["seg"][0, :, :height, :width].float().cpu().numpy()
    offset = out["assign_offset"][0, :, :height, :width].float().cpu().numpy()
    orphan_logits = out["assign_orphan"][0, 0, :height, :width].float().cpu().numpy()
    base_heatmap = out["base_heatmap"][0, 0, :height, :width].float().cpu().numpy()
    return seg, offset, orphan_logits, base_heatmap


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    # expit is the numerically stable logistic: it does not overflow np.exp for
    # strongly negative logits the way 1/(1+exp(-x)) does.
    from scipy.special import expit

    return expit(logits)


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple
