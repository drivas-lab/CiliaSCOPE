"""Executors for declarative channel measurement-role bindings.

A role executor turns one :class:`MeasurementRoleBinding` plus a resolved
channel image and target geometry into measurement rows and scalars. The
numerical kernels in :mod:`ciliascope.numerics` own the numbers; this module
only marshals arrays in and rows out. One executor profiles a declared channel
along a cilium centerline through the disk-averaging intensity sampler already
used for the cilium's own channel; the other reduces a declared channel over
the pixels of a cilium's mask through the reduction already used for the
cilium's own channel; a third takes a declared channel's local background
from a ring around the cilium and reports its intensities with that
background subtracted. In each the binding only decides *which* channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ciliascope.contracts.measurement_profile import MeasurementEstimator
from ciliascope.contracts.measurement_roles import (
    MeasurementRoleBinding,
    validate_role_binding,
)
from ciliascope.contracts.signal_scalars import (
    BACKGROUND_SUBTRACTED_RATIO_IDS,
    END_ENRICHMENT_REASON_COLUMN,
    END_ENRICHMENT_REGION_IDS,
    SIGNAL_SCALAR_IDS,
)
from ciliascope.contracts.within_mask_scalars import (
    WITHIN_MASK_ROLE_KIND,
    WITHIN_MASK_SCALAR_IDS,
)
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_SUBTRACTED_ROLE_KIND,
    BINNED_PROFILE_MEASUREMENT_IDS,
)
from ciliascope.measurement.end_scalars import centerline_end_scalars
from ciliascope.measurement.local_background_payload import (
    LocalBackgroundEstimate,
    LocalBackgroundGeometry,
    estimate_local_background,
)
from ciliascope.numerics.intensity.local_background import (
    LocalBackgroundRegions,
    bin_grown_region_along_path,
)
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.profile_rows import _long_profile_rows
from ciliascope.measurement.registry import build_estimator
from ciliascope.numerics.intensity.profile_stats import compute_intensity_profile_descriptors
from ciliascope.numerics.intensity.saturation import ChannelClipping
from ciliascope.numerics.intensity.within_mask import (
    compute_intensity_within_mask_scalars_with_saturation,
)

# The long-form measurement id the disk-averaged intensity profile writes. The
# cilium's own channel writes under the same id; the marker_id dimension on the
# row keeps a second channel profiled along the same centerline from colliding.
_INTENSITY_PROFILE_MEASUREMENT_ID = "intensity_au"


@dataclass(frozen=True)
class RoleExecutionResult:
    """Long-form profile rows and per-cilium scalars for one bound marker.

    ``scalars`` carries one entry per scale-free scalar id. A value is
    ``None`` where the reducer reports nothing (a disparity ratio under a
    specimen-determined base, a ratio of signal at or below background, any
    ratio that needs a base under the fallback base ordering), so the cell is
    written blank, exactly as the segmentation channel's own columns are
    filled. ``end_enrichment`` carries the four background-subtracted region
    values and ``end_enrichment_reason_code``, which says why the ratios
    between them are blank.
    """

    rows: list[dict[str, object]]
    scalars: dict[str, float | None] = field(default_factory=dict)
    end_enrichment: dict[str, float | str | None] = field(default_factory=dict)


def execute_intensity_along_centerline(
    binding: MeasurementRoleBinding,
    *,
    channel_image: np.ndarray,
    path_px: np.ndarray,
    pixel_size_um: float,
    sample_id: str,
    cilium_id: int,
    base_source: str,
    background_au: float | None,
    marker_library: MarkerLibrary | None = None,
) -> RoleExecutionResult:
    """Profile the binding's declared channel along one cilium centerline.

    ``channel_image`` is the resolved single-channel intensity image for the
    binding's marker; ``path_px`` is the ``(N, 2)`` base→tip centerline the
    orchestrator already derived and resampled, ``base_source`` names what
    fixed its base, and ``background_au`` is the marker's local background
    around this cilium in detector units, ``None`` when none was taken.
    Returns one long-form row per path sample: ``(sample_id, cilium_id,
    marker_id, measurement_id, arclength_um, value)``, the intensity profile
    of the declared channel over the cilium geometry, together with the
    scale-free per-cilium scalars the segmentation channel already reports:
    the coefficient of variation of the profile and, on the signal above
    ``background_au``, the tip-to-base ratio, the endpoint disparity for a
    base the specimen did not determine, and the tip and base windows over
    the shaft and the tip window over the neck, with the four region values
    those are built from. Raises ``ValueError`` if the binding is not a valid
    ``intensity_along_centerline`` binding; wrong kind, geometry, marker, or
    disk parameter are all caught by the shared estimator and role validators,
    so no parameter re-validation is duplicated here. The marker is checked
    against ``marker_library``, the library the sample is read with; the
    built-in library when ``None``.
    """

    validate_role_binding(binding, library=marker_library)
    if binding.role_kind != "intensity_along_centerline":
        raise ValueError(
            "execute_intensity_along_centerline requires an "
            f"'intensity_along_centerline' binding, got {binding.role_kind!r}"
        )

    ensure_builtin_estimators_registered()
    # Reuse the registered disk-average estimator so the disk sampler and its
    # radius/endpoint value-validation are shared, not re-implemented here.
    estimator = build_estimator(
        MeasurementEstimator(
            estimator_id="disk_average",
            quantity="intensity_profile",
            parameters=dict(binding.parameters),
            version=binding.version,
        )
    )

    path = np.asarray(path_px, dtype=np.float64)
    image = np.asarray(channel_image, dtype=np.float64)
    profile_au = np.asarray(
        estimator(path, image, float(pixel_size_um)), dtype=np.float64
    )
    rows = _long_profile_rows(
        sample_id=sample_id,
        cilium_id=cilium_id,
        measurement_id=_INTENSITY_PROFILE_MEASUREMENT_ID,
        values=profile_au,
        path=path,
        pixel_size_um=float(pixel_size_um),
        marker_id=binding.marker_id,
    )
    # The same two reducers, with the same arguments, that fill the
    # segmentation channel's own columns; only the channel sampled and its
    # local background differ.
    endpoint_fraction = float(binding.parameters["endpoint_fraction"])
    descriptors = compute_intensity_profile_descriptors(
        profile_au, path, float(pixel_size_um), None, endpoint_fraction
    )
    ends = centerline_end_scalars(
        profile_au,
        path,
        float(pixel_size_um),
        endpoint_fraction=endpoint_fraction,
        end_window_um=float(binding.parameters["end_window_um"]),
        base_source=base_source,
        background_au=background_au,
    )
    scalars: dict[str, float | None] = {
        "intensity_cv": _optional_float(descriptors["cv"]),
        **{
            scalar_id: _optional_float(ends[scalar_id])
            for scalar_id in BACKGROUND_SUBTRACTED_RATIO_IDS
        },
    }
    if set(scalars) != set(SIGNAL_SCALAR_IDS):
        raise RuntimeError(
            f"signal scalar set {sorted(scalars)} does not match {SIGNAL_SCALAR_IDS}"
        )
    end_enrichment: dict[str, float | str | None] = {
        region_id: _optional_float(ends[region_id]) for region_id in END_ENRICHMENT_REGION_IDS
    }
    end_enrichment[END_ENRICHMENT_REASON_COLUMN] = ends[END_ENRICHMENT_REASON_COLUMN]  # type: ignore[assignment]
    return RoleExecutionResult(rows=rows, scalars=scalars, end_enrichment=end_enrichment)


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def execute_intensity_within_mask(
    binding: MeasurementRoleBinding,
    *,
    channel_image: np.ndarray,
    cilium_mask: np.ndarray,
    channel_clipping: ChannelClipping | None,
    marker_library: MarkerLibrary | None = None,
) -> dict[str, float | None]:
    """Reduce the binding's declared channel over the pixels of one cilium's mask.

    ``channel_image`` is the resolved single-channel intensity image for the
    binding's marker, ``cilium_mask`` the boolean mask of one cilium on the
    same pixel grid, and ``channel_clipping`` whether that channel clipped
    in the field (``None`` when it could not be judged). Returns one value
    per within-mask scalar id: the minimum, maximum, mean, median, standard
    deviation, sum and brightest-tenth mean of the detector values inside
    the mask, with the clip value and the fraction of the mask sitting at
    it. A channel that did not clip has no clip value and a fraction of
    zero; one that could not be judged leaves both ``None``.

    The numbers come from the one reduction the segmentation channel's own
    columns use, so a marker's column and the unsuffixed column of the same
    name are the same quantity in two channels. No centerline, pixel size or
    base designation takes part. Raises ``ValueError`` if the binding is not
    a valid ``intensity_within_mask`` binding or the reduction refuses the
    pixels (a non-finite value inside the mask, an empty mask). The marker is
    checked against ``marker_library``, the library the sample is read with;
    the built-in library when ``None``.
    """

    validate_role_binding(binding, library=marker_library)
    if binding.role_kind != WITHIN_MASK_ROLE_KIND:
        raise ValueError(
            "execute_intensity_within_mask requires an "
            f"{WITHIN_MASK_ROLE_KIND!r} binding, got {binding.role_kind!r}"
        )
    scalars = compute_intensity_within_mask_scalars_with_saturation(
        np.asarray(channel_image, dtype=np.float64),
        np.asarray(cilium_mask, dtype=bool),
        channel_clipping,
    )
    if set(scalars) != set(WITHIN_MASK_SCALAR_IDS):
        raise RuntimeError(
            f"within-mask scalar set {sorted(scalars)} does not match {WITHIN_MASK_SCALAR_IDS}"
        )
    return {scalar_id: _optional_float(scalars[scalar_id]) for scalar_id in WITHIN_MASK_SCALAR_IDS}


def execute_background_subtracted_intensity(
    binding: MeasurementRoleBinding,
    *,
    channel_image: np.ndarray,
    regions: LocalBackgroundRegions,
    channel_clipping: ChannelClipping | None,
    marker_library: MarkerLibrary | None = None,
) -> LocalBackgroundEstimate:
    """Take the binding's declared channel's local background around one cilium.

    ``regions`` are the cilium's grown region and background ring, built at
    the binding's four lengths (:meth:`LocalBackgroundGeometry.regions`); a
    cilium's channels share them, so every channel is reduced over the same
    pixels. ``channel_clipping`` is whether the channel clipped in the field
    (``None`` when it could not be judged). Returns the channel's background
    statistics and background-subtracted intensities, computed by the one
    reduction the segmentation channel's own columns use.

    Raises ``ValueError`` if the binding is not a valid
    ``background_subtracted_intensity`` binding or the reduction refuses the
    pixels. The marker is checked against ``marker_library``, the library
    the sample is read with; the built-in library when ``None``.
    """

    validate_role_binding(binding, library=marker_library)
    if binding.role_kind != BACKGROUND_SUBTRACTED_ROLE_KIND:
        raise ValueError(
            "execute_background_subtracted_intensity requires a "
            f"{BACKGROUND_SUBTRACTED_ROLE_KIND!r} binding, got {binding.role_kind!r}"
        )
    geometry = LocalBackgroundGeometry.from_parameters(binding.parameters)
    return estimate_local_background(
        geometry, regions, np.asarray(channel_image, dtype=np.float64), channel_clipping
    )


def binned_profile_rows(
    estimate: LocalBackgroundEstimate,
    *,
    channel_image: np.ndarray,
    path_px: np.ndarray,
    pixel_size_um: float,
    sample_id: str,
    cilium_id: int,
    marker_id: str | None,
) -> list[dict[str, object]]:
    """Long-form rows of one channel's grown region binned base to tip.

    ``path_px`` is the cilium's oriented, resampled centerline, base first.
    Each bin writes one row per measurement id in
    :data:`~ciliascope.contracts.background_subtracted_scalars.BINNED_PROFILE_MEASUREMENT_IDS`
    at ``arclength_um`` equal to the bin's start; a value the bin leaves
    undefined (the mean of an empty bin, any subtracted value without a
    background) is blank.
    """

    bins = bin_grown_region_along_path(
        np.asarray(channel_image, dtype=np.float64),
        estimate.regions,
        np.asarray(path_px, dtype=np.float64),
        float(pixel_size_um),
        estimate.geometry.bin_um,
        estimate.reduction.scalars["background_median_au"],
    )
    rows: list[dict[str, object]] = []
    for entry in bins:
        for measurement_id in BINNED_PROFILE_MEASUREMENT_IDS:
            rows.append(
                {
                    "sample_id": sample_id,
                    "cilium_id": int(cilium_id),
                    "marker_id": marker_id,
                    "measurement_id": measurement_id,
                    "arclength_um": float(entry["bin_start_um"]),
                    "value": entry[measurement_id],
                }
            )
    return rows
