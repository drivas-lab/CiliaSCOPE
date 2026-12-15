"""Classical Otsu + Euclidean distance-transform watershed nucleus segmentation.

Thresholds DAPI with Otsu, fills holes, seeds peaks with ``peak_local_max``, runs
watershed, and filters objects by pixel area bounds derived from physical diameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
from ciliascope.contracts.validators import require_positive_float

from ciliascope.data.label_dtype import ensure_uint16_label_range
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from ciliascope.numerics.mask.morphology import euclidean_distance_transform
from ciliascope.numerics.mask.threshold import threshold_otsu
from ciliascope.inference.postprocess.nucleus_postprocess import (
    TYPICAL_MAX_NUCLEUS_DIAMETER_UM,
    TYPICAL_MIN_NUCLEUS_DIAMETER_UM,
    NucleusAreaFilterConfig,
    filter_nucleus_instances_by_area,
    resolve_nucleus_area_filter_from_pixel_size,
)
from ciliascope.inference.runners.nucleus_runner import (
    _nucleus_source_model_id_from_env_or,
    register_nucleus_runner,
)
from ciliascope.instance_edit.fill import fill_binary_holes
from ciliascope.runtime.runner_contract import register_inference_runner

WATERSHED_OTSU_DISTANCE_RUNNER_ID = "watershed-otsu-distance"


@dataclass(frozen=True)
class WatershedConfig:
    """Watershed thresholds in pixels: positive ``min_distance_px`` and
    ``min_nucleus_area_px``, and ``max_nucleus_area_px >= min_nucleus_area_px``.
    """

    min_distance_px: int
    min_nucleus_area_px: int
    max_nucleus_area_px: int

    def __post_init__(self) -> None:
        if self.min_distance_px <= 0:
            raise ValueError(
                "min_distance_px must be positive, got "
                f"{self.min_distance_px!r}"
            )
        if self.min_nucleus_area_px <= 0:
            raise ValueError(
                "min_nucleus_area_px must be positive, got "
                f"{self.min_nucleus_area_px!r}"
            )
        if self.max_nucleus_area_px < self.min_nucleus_area_px:
            raise ValueError(
                "max_nucleus_area_px must be >= min_nucleus_area_px, got "
                f"{self.max_nucleus_area_px!r} < {self.min_nucleus_area_px!r}"
            )


def run_watershed_on_dapi(
    image: np.ndarray,
    *,
    config: WatershedConfig,
) -> np.ndarray:
    """Segment a 2-D finite DAPI image into ``int32`` nucleus instance labels (0 =
    background) using ``config``. Returns an all-zero array for constant images,
    empty foreground, or no seeds. It raises ``ValueError`` for non-2D or non-finite
    inputs.
    """

    if image.ndim != 2:
        raise ValueError(
            f"run_watershed_on_dapi requires a 2D input, got shape {image.shape}"
        )
    float_image = np.asarray(image, dtype=np.float32)
    if not np.all(np.isfinite(float_image)):
        raise ValueError("watershed input contains non-finite values")
    if float_image.min() == float_image.max():
        return np.zeros(float_image.shape, dtype=np.int32)

    threshold = threshold_otsu(
        np.ascontiguousarray(float_image.ravel(), dtype=np.float64)
    )
    binary = float_image > threshold
    binary = fill_binary_holes(binary)
    if not np.any(binary):
        return np.zeros(float_image.shape, dtype=np.int32)

    distance = euclidean_distance_transform(
        np.ascontiguousarray(~binary, dtype=bool)
    )
    connected_labels, _ = ndi.label(binary)
    seed_coords = peak_local_max(
        distance,
        min_distance=config.min_distance_px,
        labels=connected_labels,
    )
    if seed_coords.size == 0:
        return np.zeros(float_image.shape, dtype=np.int32)
    seed_markers = np.zeros(distance.shape, dtype=np.int32)
    for idx, (row, col) in enumerate(seed_coords, start=1):
        seed_markers[row, col] = idx

    labels = watershed(-distance, markers=seed_markers, mask=binary)
    labels = filter_nucleus_instances_by_area(
        labels,
        config=NucleusAreaFilterConfig(
            min_nucleus_area_px=config.min_nucleus_area_px,
            max_nucleus_area_px=config.max_nucleus_area_px,
        ),
    )
    return labels.astype(np.int32, copy=False)


def resolve_config_from_pixel_size(
    *,
    pixel_size_um: float,
    config: dict[str, object] | None = None,
) -> WatershedConfig:
    """Convert ``pixel_size_um`` (µm/px) and optional ``config`` overrides to a
    ``WatershedConfig`` in pixels.

    Accepts ``min_nucleus_diameter_um``, ``max_nucleus_diameter_um`` (default 10–30
    µm, converted to disk areas), and ``min_distance_px`` (default ``max(1,
    floor(min_radius_px))``). Raises ``ValueError`` or ``TypeError`` on invalid
    ``pixel_size_um``, invalid diameter range, or unknown config keys.
    """

    require_positive_float(pixel_size_um, "pixel_size_um")
    pixel_size_um = float(pixel_size_um)
    config = dict(config or {})

    # 10-30 um mammalian nucleus diameter band. Callers can widen the
    # range via min_nucleus_diameter_um / max_nucleus_diameter_um when
    # their cell line sits outside the typical band.
    default_min_diameter_um = TYPICAL_MIN_NUCLEUS_DIAMETER_UM
    default_max_diameter_um = TYPICAL_MAX_NUCLEUS_DIAMETER_UM

    min_diameter_um = float(config.pop("min_nucleus_diameter_um", default_min_diameter_um))
    max_diameter_um = float(config.pop("max_nucleus_diameter_um", default_max_diameter_um))
    if min_diameter_um <= 0 or max_diameter_um < min_diameter_um:
        raise ValueError(
            "nucleus diameter range must satisfy 0 < min <= max, got "
            f"min={min_diameter_um} max={max_diameter_um}"
        )
    area_filter = resolve_nucleus_area_filter_from_pixel_size(
        pixel_size_um=pixel_size_um,
        min_nucleus_diameter_um=min_diameter_um,
        max_nucleus_diameter_um=max_diameter_um,
    )
    min_radius_px = min_diameter_um / (2.0 * pixel_size_um)

    # Seed separation: two tangent nuclei at the minimum expected
    # diameter have distance-transform centre peaks exactly
    # 2 * min_radius_px apart. Setting min_distance_px = min_radius_px
    # keeps both peaks detectable (they clear the threshold with room
    # to spare) while suppressing secondary maxima inside a single
    # nucleus.
    default_min_distance_px = max(1, int(np.floor(min_radius_px)))
    min_distance_px = int(config.pop("min_distance_px", default_min_distance_px))

    if config:
        raise ValueError(
            f"unsupported watershed config keys: {sorted(config)}"
        )
    return WatershedConfig(
        min_distance_px=min_distance_px,
        min_nucleus_area_px=area_filter.min_nucleus_area_px,
        max_nucleus_area_px=int(area_filter.max_nucleus_area_px),
    )


class WatershedRunner:
    """CPU nucleus runner executing Otsu + distance-transform watershed with optional
    ``config`` overrides.
    """

    def __init__(self, *, config: dict[str, object] | None = None) -> None:
        self.config = dict(config or {})

    @property
    def source_model_id(self) -> str:
        return _nucleus_source_model_id_from_env_or(WATERSHED_OTSU_DISTANCE_RUNNER_ID)

    @property
    def device_label(self) -> str:
        return "cpu"

    def run(self, image: np.ndarray, *, pixel_size_um: float) -> np.ndarray:
        """Resolve pixel thresholds at ``pixel_size_um`` (µm/px) and return ``uint16``
        watershed nucleus labels for a 2-D DAPI image.

        Raises ``ValueError`` on invalid calibration, input, config, or labels
        exceeding ``uint16``.
        """

        resolved = resolve_config_from_pixel_size(
            pixel_size_um=pixel_size_um,
            config=self.config,
        )
        labels = run_watershed_on_dapi(image, config=resolved)
        return ensure_uint16_label_range(labels, source="watershed")


def _make_default_watershed_runner() -> WatershedRunner:
    return WatershedRunner()


def _watershed_peak_memory(
    image_shapes: tuple[tuple[int, ...], ...], dtype: np.dtype
) -> int:
    """Estimate working memory: a float64 distance transform, an int32 label
    image and several binary masks, roughly 3x the float64 image plus the
    input. Only the first shape contributes; the runner takes one image."""

    primary = image_shapes[0] if image_shapes else ()
    pixels = int(np.prod(primary)) if primary else 0
    return pixels * (8 * 3 + int(dtype.itemsize))


register_nucleus_runner(
    WATERSHED_OTSU_DISTANCE_RUNNER_ID,
    _make_default_watershed_runner,
    execution_mode="child_process",
)

register_inference_runner(
    runner_id=WATERSHED_OTSU_DISTANCE_RUNNER_ID,
    display_name="Watershed",
    factory=_make_default_watershed_runner,
    target_role="nucleus",
    requires_accelerator=False,
    estimate_peak_memory=_watershed_peak_memory,
    # Watershed is a one-shot CPU runner; no warm worker to spin up.
    supports_persistent_worker=False,
)
