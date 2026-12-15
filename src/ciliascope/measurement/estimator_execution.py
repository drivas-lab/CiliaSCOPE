"""Execute declared measurement subsets from a full profile.

:func:`execute_measurements` measures one object: it builds each requested
quantity's estimator from the profile, checks the runtime inputs that
quantity and estimator need, runs it, and returns the payloads with the
estimator identity that produced them. Failures are raised as
:class:`MeasurementRuntimeError` subclasses carrying a reason code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    BIOLOGICAL_BASE_DESIGNATION_SOURCES,
    MeasurementEstimator,
    MeasurementProfile,
)
from ciliascope.contracts.measurement_status import MeasurementReasonCode
from ciliascope.numerics.intensity.profile import intensity_profile_sample_path
from ciliascope.numerics.intensity.saturation import ChannelClipping

from .estimators.builtins import ensure_builtin_estimators_registered
from .endpoint_matching import (
    EndpointMatchError,
)
from .endpoint_matching import (
    orient_path_to_endpoint as _orient_path_to_endpoint,
)
from .registry import UnregisteredEstimator, build_estimator

_MASK_SHAPE_QUANTITIES: frozenset[str] = frozenset(
    {
        "area_um2",
        "perimeter_um",
        "form_factor",
        "eccentricity",
        "axis_major_length_um",
        "axis_minor_length_um",
    }
)

_SUPPORTED_QUANTITIES: frozenset[str] = frozenset(
    {
        "length",
        "curvature",
        "tangent",
        "width",
        "intensity_profile",
        "tip_base",
        "orientation",
        "distribution_shape",
        "intensity_within_mask",
        "background_subtracted_intensity",
        *_MASK_SHAPE_QUANTITIES,
    }
)

_REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "length": ("path", "pixel_size_um"),
    "curvature": ("path", "pixel_size_um"),
    "tangent": ("path", "pixel_size_um"),
    # Widths are read along the centre line from the mask it was traced from.
    "width": ("path", "centerline_mask", "pixel_size_um"),
    "intensity_profile": ("path", "image", "pixel_size_um"),
    "tip_base": ("path",),
    "orientation": ("path",),
    "distribution_shape": ("image", "pixel_size_um", "cilium_label_mask"),
    # Reductions over the foreground intensities alone. No centerline, so a
    # cilium whose path derivation fails still reports them; no pixel size,
    # because none of the scalars carries a spatial dimension and asking
    # for a calibration a quantity does not use only invites a wrong one.
    "intensity_within_mask": ("image", "mask"),
    # The local background reads every cilium's mask, since the ring keeps
    # clear of all of them, and converts its micrometre radii to pixels.
    "background_subtracted_intensity": ("image", "pixel_size_um", "cilium_label_mask"),
    **{quantity: ("mask", "pixel_size_um") for quantity in _MASK_SHAPE_QUANTITIES},
}

# Inputs one estimator of a quantity reads beyond those its quantity requires.
# The B-spline length estimator extends its centre line to the edge of the
# mask the line was traced from, for the tip-to-tip length.
_ESTIMATOR_REQUIRED_INPUTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("length", "bspline"): ("centerline_mask",),
}


def estimator_required_inputs(estimator: MeasurementEstimator) -> tuple[str, ...]:
    """The runtime inputs ``estimator`` reads, those of its quantity and its own.

    Parameters
    ----------
    estimator : MeasurementEstimator
        A profile's estimator declaration.

    Returns
    -------
    tuple[str, ...]
        Input names (``"path"``, ``"mask"``, ``"centerline_mask"``,
        ``"image"``, ``"pixel_size_um"``, ``"cilium_label_mask"``).
    """

    return (
        *_REQUIRED_INPUTS.get(estimator.quantity, ()),
        *_ESTIMATOR_REQUIRED_INPUTS.get((estimator.quantity, estimator.estimator_id), ()),
    )

#: Quantities whose required inputs include no centerline. A cilium whose
#: path could not be derived is still measured for these; an estimator of one
#: that does need the path (every ``distribution_shape`` tier but
#: ``generic_minimal``) fails with ``missing_path`` at execution.
CENTERLINE_FREE_QUANTITIES: frozenset[str] = frozenset(
    quantity for quantity, inputs in _REQUIRED_INPUTS.items() if "path" not in inputs
)


class MeasurementRuntimeError(RuntimeError):
    """Base class for measurement-execution failures."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: MeasurementReasonCode = "estimator_failure",
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class UnsupportedMeasurementQuantityError(MeasurementRuntimeError):
    """Raised when a requested quantity is invalid or not implemented."""


class MissingMeasurementInputError(MeasurementRuntimeError):
    """Raised when a selected quantity is missing a required runtime input."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: MeasurementReasonCode = "missing_required_input",
    ) -> None:
        super().__init__(message, reason_code=reason_code)


class MeasurementEndpointError(MeasurementRuntimeError, ValueError):
    """Raised when an anchored measurement receives an unusable endpoint."""


class MeasurementBootstrapError(MeasurementRuntimeError):
    """Raised when built-in estimator registration is unavailable or inconsistent."""


class MeasurementEstimatorConfigError(MeasurementRuntimeError):
    """Raised when the declared estimator parameters are invalid."""


class MeasurementExecutionFailureError(MeasurementRuntimeError):
    """Raised when estimator execution fails on non-missing runtime input."""


@dataclass(frozen=True)
class ExecutedMeasurement:
    """One executed quantity with resolved estimator provenance.

    Attributes
    ----------
    quantity : str
        The measured quantity.
    estimator_id : str
        The profile's estimator for it.
    estimator_version : str
        The declared estimator version.
    payload : object
        What the estimator returned; its form is quantity-specific.
    """

    quantity: str
    estimator_id: str
    estimator_version: str
    payload: object


@dataclass(frozen=True)
class MeasurementExecutionResult:
    """Structured result for one :func:`execute_measurements` call.

    Attributes
    ----------
    measurement_profile_fingerprint : str
        Fingerprint of the profile the quantities were measured under.
    executed_quantities : list[str]
        The requested quantities, deduplicated in request order.
    results : dict[str, ExecutedMeasurement]
        Each quantity that produced a result.
    failures : dict[str, str]
        For each quantity an isolated run refused, the refusal as
        ``"<error type>: <message>"``; empty unless ``isolate_failures`` was
        requested.
    """

    measurement_profile_fingerprint: str
    executed_quantities: list[str]
    results: dict[str, ExecutedMeasurement]
    failures: dict[str, str] = field(default_factory=dict)


def execute_measurements(
    profile: MeasurementProfile,
    *,
    quantities: list[str],
    path: np.ndarray | None,
    mask: np.ndarray | None = None,
    centerline_mask: np.ndarray | None = None,
    image: np.ndarray | None = None,
    pixel_size_um: float | None,
    nucleus_centroid: np.ndarray | None = None,
    cilium_label_mask: np.ndarray | None = None,
    current_label: int | None = None,
    nucleus_mask: np.ndarray | None = None,
    nucleus_base_endpoint_px: np.ndarray | None = None,
    basal_body_base_endpoint_px: np.ndarray | None = None,
    model_base_point_px: np.ndarray | None = None,
    channel_clipping: ChannelClipping | None = None,
    cached_results: dict[str, ExecutedMeasurement] | None = None,
    isolate_failures: bool = False,
) -> MeasurementExecutionResult:
    """Execute the requested supported measurement subset from one profile.

    Parameters
    ----------
    profile : MeasurementProfile
        Declares the estimator of each quantity.
    quantities : list[str]
        Non-empty list of quantities to measure, in order; repeats are
        measured once.
    path : np.ndarray or None
        The object's ``(N, 2)`` ``(row, col)`` centre line in pixels.
    mask : np.ndarray or None
        The cilium mask as drawn, which the quantities of the mask itself
        (area, perimeter, shape, the intensities within it) read.
    centerline_mask : np.ndarray or None
        The mask ``path`` was traced from: the cilium mask with the interior
        holes filled that the optics cannot resolve, equal to ``mask`` when
        it has none. The widths and the B-spline tip-to-tip length read it.
    image : np.ndarray or None
        The channel the intensity quantities read.
    pixel_size_um : float or None
        Pixel size in micrometres.
    nucleus_centroid : np.ndarray or None
        Parent nucleus centroid ``(row, col)``, evidence for the base end.
    cilium_label_mask : np.ndarray or None
        Integer label image of every cilium, for the background annulus and
        ring, which keep clear of all of them.
    current_label : int or None
        This cilium's label in ``cilium_label_mask``.
    nucleus_mask : np.ndarray or None
        Boolean nucleus mask for the distribution-shape background annulus.
    nucleus_base_endpoint_px : np.ndarray or None
        Base endpoint for the nucleus-anchored distribution-shape tier; when
        ``None`` the tier anchors at the base the tip/base designation chose.
    basal_body_base_endpoint_px : np.ndarray or None
        The cilium's accepted basal-body point, the first evidence for the
        base end and the anchor of the basal-body-anchored tier.
    model_base_point_px : np.ndarray or None
        The base point a trained base head predicted, evidence for the base
        end after an accepted point.
    channel_clipping : ChannelClipping or None
        Whether, and where, the channel ``image`` holds clipped in this
        field. The within-mask reduction reports the fraction of the mask at
        the clip value, zero for a channel that did not clip, and leaves both
        blank for a channel that could not be judged (``None``).
    cached_results : dict[str, ExecutedMeasurement] or None
        Results already computed for this object; a cached ``tip_base`` or
        ``intensity_profile`` is reused by the quantities that read it.
    isolate_failures : bool
        Bound an estimator execution failure to the one quantity that raised
        it: a cilium whose centerline is too short for the curvature
        estimator still yields its length, width and orientation, and the
        refused quantity is absent from the result and named in its
        ``failures``.

    Returns
    -------
    MeasurementExecutionResult
        The executed quantities and their payloads.

    Raises
    ------
    UnsupportedMeasurementQuantityError
        If ``quantities`` is empty or names a quantity that is unknown or
        not executable.
    MeasurementBootstrapError
        If the built-in estimators cannot be registered or the profile
        names an unregistered estimator.
    MeasurementEstimatorConfigError
        If an estimator cannot be built from its declared parameters.
    MissingMeasurementInputError
        If a quantity's required runtime input is ``None``.
    MeasurementExecutionFailureError
        If an estimator refuses otherwise-valid input, unless
        ``isolate_failures`` is set. Only this failure is bounded by
        ``isolate_failures``; a missing input or an invalid profile still
        raises, because those are configuration faults rather than a
        property of this one object.
    """

    _bootstrap_builtins()
    requested = _validate_requested_quantities(list(quantities))
    working_results: dict[str, ExecutedMeasurement] = dict(cached_results or {})
    results: dict[str, ExecutedMeasurement] = {}
    failures: dict[str, str] = {}
    for quantity in requested:
        estimator_decl = profile.estimators[quantity]
        estimator = _resolve_estimator(estimator_decl)
        try:
            payload = _execute_quantity(
                profile,
                quantity,
                estimator,
                estimator_id=estimator_decl.estimator_id,
                path=path,
                mask=mask,
                centerline_mask=centerline_mask,
                image=image,
                pixel_size_um=pixel_size_um,
                nucleus_centroid=nucleus_centroid,
                cilium_label_mask=cilium_label_mask,
                current_label=current_label,
                nucleus_mask=nucleus_mask,
                nucleus_base_endpoint_px=nucleus_base_endpoint_px,
                basal_body_base_endpoint_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
                channel_clipping=channel_clipping,
                cached_tip_base=working_results.get("tip_base"),
                cached_intensity_profile=working_results.get("intensity_profile"),
            )
        except MeasurementExecutionFailureError as error:
            if isolate_failures:
                failures[quantity] = f"{type(error).__name__}: {error}"
                continue
            raise
        executed = ExecutedMeasurement(
            quantity=quantity,
            estimator_id=estimator_decl.estimator_id,
            estimator_version=estimator_decl.version,
            payload=payload,
        )
        working_results[quantity] = executed
        results[quantity] = executed
    return MeasurementExecutionResult(
        measurement_profile_fingerprint=profile.fingerprint(),
        executed_quantities=requested,
        results=results,
        failures=failures,
    )


def _bootstrap_builtins() -> None:
    try:
        ensure_builtin_estimators_registered()
    except Exception as exc:  # pragma: no cover - exercised by failure paths.
        raise MeasurementBootstrapError(
            "failed to bootstrap built-in measurement estimators"
        ) from exc


def _validate_requested_quantities(quantities: list[str]) -> list[str]:
    if not quantities:
        raise UnsupportedMeasurementQuantityError("quantities must be non-empty")
    validated: list[str] = []
    for quantity in quantities:
        if quantity not in ALL_QUANTITIES:
            raise UnsupportedMeasurementQuantityError(
                f"requested quantity {quantity!r} is not one of {ALL_QUANTITIES}"
            )
        if quantity not in _SUPPORTED_QUANTITIES:
            supported = ", ".join(sorted(_SUPPORTED_QUANTITIES))
            raise UnsupportedMeasurementQuantityError(
                f"requested quantity {quantity!r} is not implemented by the "
                f"measurement executor; supported quantities: {supported}"
            )
        if quantity not in validated:
            validated.append(quantity)
    return validated


def _resolve_estimator(estimator_decl):
    try:
        return build_estimator(estimator_decl)
    except UnregisteredEstimator as exc:
        raise MeasurementBootstrapError(str(exc)) from exc
    except Exception as exc:
        raise MeasurementEstimatorConfigError(
            "failed to build estimator "
            f"{estimator_decl.quantity!r}/{estimator_decl.estimator_id!r} "
            "from the declared runtime parameters"
        ) from exc


def _execute_quantity(
    profile: MeasurementProfile,
    quantity: str,
    estimator,
    *,
    estimator_id: str,
    path: np.ndarray | None,
    mask: np.ndarray | None,
    image: np.ndarray | None,
    pixel_size_um: float | None,
    nucleus_centroid: np.ndarray | None,
    centerline_mask: np.ndarray | None = None,
    cilium_label_mask: np.ndarray | None = None,
    current_label: int | None = None,
    nucleus_mask: np.ndarray | None = None,
    nucleus_base_endpoint_px: np.ndarray | None = None,
    basal_body_base_endpoint_px: np.ndarray | None = None,
    model_base_point_px: np.ndarray | None = None,
    channel_clipping: ChannelClipping | None = None,
    cached_tip_base: ExecutedMeasurement | None = None,
    cached_intensity_profile: ExecutedMeasurement | None = None,
) -> object:
    _validate_required_inputs(
        quantity,
        estimator_id=estimator_id,
        path=path,
        mask=mask,
        centerline_mask=centerline_mask,
        image=image,
        pixel_size_um=pixel_size_um,
        cilium_label_mask=cilium_label_mask,
    )
    try:
        if quantity == "length":
            if "centerline_mask" in _ESTIMATOR_REQUIRED_INPUTS.get((quantity, estimator_id), ()):
                return estimator(path, pixel_size_um, centerline_mask)
            return estimator(path, pixel_size_um)
        if quantity == "curvature":
            return estimator(path, pixel_size_um)
        if quantity == "tangent":
            return estimator(path, pixel_size_um)
        if quantity == "width":
            return estimator(path, centerline_mask, pixel_size_um)
        if quantity in _MASK_SHAPE_QUANTITIES:
            return estimator(mask, pixel_size_um)
        if quantity == "intensity_within_mask":
            return estimator(image, mask, channel_clipping)
        if quantity == "background_subtracted_intensity":
            return estimator(
                image, cilium_label_mask, current_label, pixel_size_um, channel_clipping
            )
        if quantity == "intensity_profile":
            return _execute_intensity_profile(
                profile,
                estimator,
                path=path,
                image=image,
                pixel_size_um=pixel_size_um,
                nucleus_centroid=nucleus_centroid,
                accepted_base_point_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
            )
        if quantity == "tip_base":
            return estimator(
                path,
                nucleus_centroid=nucleus_centroid,
                accepted_base_point_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
            )
        if quantity == "orientation":
            return _execute_orientation(
                profile,
                estimator,
                path=path,
                nucleus_centroid=nucleus_centroid,
                accepted_base_point_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
                cached_tip_base=cached_tip_base,
            )
        if quantity == "distribution_shape":
            return _execute_distribution_shape(
                profile,
                estimator,
                profile.estimators["distribution_shape"].estimator_id,
                path=path,
                image=image,
                pixel_size_um=pixel_size_um,
                cilium_label_mask=cilium_label_mask,
                current_label=current_label,
                nucleus_mask=nucleus_mask,
                nucleus_centroid=nucleus_centroid,
                nucleus_base_endpoint_px=nucleus_base_endpoint_px,
                basal_body_base_endpoint_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
                cached_tip_base=cached_tip_base,
                cached_intensity_profile=cached_intensity_profile,
            )
        raise UnsupportedMeasurementQuantityError(
            f"requested quantity {quantity!r} is not executable"
        )
    except MeasurementRuntimeError:
        raise
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        raise MeasurementExecutionFailureError(
            f"quantity {quantity!r} failed during measurement execution: {detail}"
        ) from exc


def _execute_orientation(
    profile: MeasurementProfile,
    estimator,
    *,
    path: np.ndarray | None,
    nucleus_centroid: np.ndarray | None,
    accepted_base_point_px: np.ndarray | None,
    model_base_point_px: np.ndarray | None,
    cached_tip_base: ExecutedMeasurement | None,
) -> float:
    """Execute orientation from the declared base/tip designator."""

    if cached_tip_base is not None:
        tip_base_payload = cached_tip_base.payload
    else:
        tip_base_estimator = _resolve_estimator(profile.estimators["tip_base"])
        tip_base_payload = tip_base_estimator(
            path,
            nucleus_centroid=nucleus_centroid,
            accepted_base_point_px=accepted_base_point_px,
            model_base_point_px=model_base_point_px,
        )

    if not isinstance(tip_base_payload, Mapping):
        raise MissingMeasurementInputError(
            "orientation/base_tip requires a tip_base payload with base and tip endpoints"
        )
    if "base_endpoint" not in tip_base_payload or "tip_endpoint" not in tip_base_payload:
        raise MissingMeasurementInputError(
            "orientation/base_tip requires 'base_endpoint' and 'tip_endpoint'"
        )

    angle = estimator(
        tip_base_payload["base_endpoint"],
        tip_base_payload["tip_endpoint"],
    )
    if angle is None:
        raise MissingMeasurementInputError(
            "orientation/base_tip is undefined because base and tip endpoints coincide"
        )
    return float(angle)


def _execute_distribution_shape(
    profile: MeasurementProfile,
    estimator,
    estimator_id: str,
    *,
    path: np.ndarray,
    image: np.ndarray,
    pixel_size_um: float,
    cilium_label_mask: np.ndarray | None,
    current_label: int | None,
    nucleus_mask: np.ndarray | None,
    nucleus_centroid: np.ndarray | None,
    nucleus_base_endpoint_px: np.ndarray | None,
    basal_body_base_endpoint_px: np.ndarray | None,
    cached_tip_base: ExecutedMeasurement | None,
    cached_intensity_profile: ExecutedMeasurement | None,
    model_base_point_px: np.ndarray | None = None,
) -> dict[str, object]:
    """Execute the declared distribution_shape tier estimator.

    The tier estimator needs the per-cilium 1-D intensity profile and
    its accompanying base-to-tip path. The generic tier may reuse a
    cached ``intensity_profile`` result from the same invocation. The
    anchored tiers resample from the supplied endpoint so the endpoint
    controls the sampling grid, not only the order of an already-sampled
    profile.
    """
    if estimator_id == "generic_minimal":
        columns = estimator(
            pixel_size_um=pixel_size_um,
            image_au=image,
            cilium_label_mask=cilium_label_mask,
            current_label=current_label,
            nucleus_mask=nucleus_mask,
        )
        return {
            "columns": columns,
            "tier": estimator_id,
        }

    if path is None:
        raise MissingMeasurementInputError(
            f"distribution_shape/{estimator_id} requires runtime input 'path'",
            reason_code="missing_path",
        )

    endpoint_px = None
    # The evidence that fixed the base, not the tier that supplied the
    # endpoint. The nucleus-anchored tier anchors at the base the tip/base
    # designator chose, so it records whichever evidence decided there.
    base_evidence = None
    if estimator_id == "nucleus_anchored":
        if nucleus_base_endpoint_px is not None:
            base_evidence = "nucleus"
        else:
            nucleus_base_endpoint_px, base_evidence = _designated_base(
                cached_tip_base, cached_intensity_profile
            )
        if nucleus_base_endpoint_px is None:
            raise MissingMeasurementInputError(
                "distribution_shape/nucleus_anchored requires a base determined "
                "from the specimen (a basal-body point, a model's base point, or "
                "the parent nucleus), supplied as 'nucleus_base_endpoint_px' or "
                "by the tip_base designation"
            )
        endpoint_px = nucleus_base_endpoint_px
    elif estimator_id == "basal_body_anchored":
        if basal_body_base_endpoint_px is None:
            raise MissingMeasurementInputError(
                "distribution_shape/basal_body_anchored requires runtime input "
                "'basal_body_base_endpoint_px'"
            )
        endpoint_px = basal_body_base_endpoint_px
        base_evidence = "basal_body"

    if endpoint_px is None:
        if cached_intensity_profile is not None:
            intensity_payload = cached_intensity_profile.payload
        else:
            intensity_estimator = _resolve_estimator(profile.estimators["intensity_profile"])
            intensity_payload = _execute_intensity_profile(
                profile,
                intensity_estimator,
                path=path,
                image=image,
                pixel_size_um=pixel_size_um,
                nucleus_centroid=nucleus_centroid,
                accepted_base_point_px=basal_body_base_endpoint_px,
                model_base_point_px=model_base_point_px,
            )
    else:
        intensity_estimator = _resolve_estimator(profile.estimators["intensity_profile"])
        intensity_payload = _execute_endpoint_anchored_intensity_profile(
            intensity_estimator,
            path=path,
            image=image,
            pixel_size_um=pixel_size_um,
            base_endpoint_px=endpoint_px,
            base_source=base_evidence,
        )

    profile_au = intensity_payload["profile_au"]
    path_px = intensity_payload["path_px"]
    tier_kwargs = dict(
        profile=profile_au,
        path_px=path_px,
        pixel_size_um=pixel_size_um,
        image_au=image,
        cilium_label_mask=cilium_label_mask,
        current_label=current_label,
        nucleus_mask=nucleus_mask,
    )

    if estimator_id == "generic":
        columns = estimator(**tier_kwargs)
    elif estimator_id == "nucleus_anchored":
        columns = estimator(
            nucleus_base_endpoint_px=nucleus_base_endpoint_px,
            **tier_kwargs,
        )
    elif estimator_id == "basal_body_anchored":
        columns = estimator(
            basal_body_base_endpoint_px=basal_body_base_endpoint_px,
            **tier_kwargs,
        )
    else:
        raise UnsupportedMeasurementQuantityError(
            f"distribution_shape estimator_id {estimator_id!r} is not one of "
            "'generic', 'nucleus_anchored', 'basal_body_anchored'"
        )

    return {
        "columns": columns,
        "tier": estimator_id,
    }


def _designated_base(
    cached_tip_base: ExecutedMeasurement | None,
    cached_intensity_profile: ExecutedMeasurement | None,
) -> tuple[np.ndarray | None, str | None]:
    """The base endpoint the tip/base designation chose, and the evidence behind it.

    Read from the cilium's tip/base result, or from its intensity profile,
    which is sampled from that base. ``(None, None)`` when neither was
    computed or the designation fell to the coordinate-order tie-break, which
    does not determine a base.
    """

    if cached_tip_base is not None and isinstance(cached_tip_base.payload, Mapping):
        payload = cached_tip_base.payload
        source = payload.get("base_source")
        base_endpoint = payload.get("base_endpoint")
        if source in BIOLOGICAL_BASE_DESIGNATION_SOURCES and base_endpoint is not None:
            return np.asarray(base_endpoint, dtype=np.float64), str(source)
    if cached_intensity_profile is not None and isinstance(
        cached_intensity_profile.payload, Mapping
    ):
        payload = cached_intensity_profile.payload
        source = payload.get("base_source")
        sampled_path_px = payload.get("path_px")
        if (
            source in BIOLOGICAL_BASE_DESIGNATION_SOURCES
            and sampled_path_px is not None
            and len(sampled_path_px) > 0
        ):
            return np.asarray(sampled_path_px[0], dtype=np.float64), str(source)
    return None, None


def orient_path_to_endpoint(
    path_px: np.ndarray,
    base_endpoint_px: np.ndarray,
) -> np.ndarray:
    """Orient a path so index zero is the supplied endpoint.

    Parameters
    ----------
    path_px : np.ndarray
        ``(N, 2)`` ``(row, col)`` path in pixels.
    base_endpoint_px : np.ndarray
        The endpoint that becomes index zero.

    Returns
    -------
    np.ndarray
        The path, reversed when ``base_endpoint_px`` is its last point.

    Raises
    ------
    MeasurementEndpointError
        If the endpoint matches neither end of the path.
    """

    try:
        return _orient_path_to_endpoint(
            path_px,
            base_endpoint_px,
            endpoint_name="supplied base endpoint",
        )
    except EndpointMatchError as exc:
        raise MeasurementEndpointError(str(exc)) from exc


def _oriented_centerline(
    path: np.ndarray,
    *,
    profile: MeasurementProfile,
    nucleus_centroid: np.ndarray | None,
    accepted_base_point_px: np.ndarray | None = None,
    model_base_point_px: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Orient the raw centerline base->tip from the profile's tip_base estimator.

    Returns the oriented raw path and the base-designation source. The
    orientation is derived from the cilium mask geometry (the traced path) plus
    the base/tip designation; no channel intensity participates.
    """

    tip_base_estimator = _resolve_estimator(profile.estimators["tip_base"])
    tip_base = tip_base_estimator(
        path,
        nucleus_centroid=nucleus_centroid,
        accepted_base_point_px=accepted_base_point_px,
        model_base_point_px=model_base_point_px,
    )
    oriented_path = _orient_path_from_tip_base(path, tip_base)
    return oriented_path, tip_base["base_source"]


def derive_sampling_centerline(
    path: np.ndarray,
    *,
    profile: MeasurementProfile,
    nucleus_centroid: np.ndarray | None,
    accepted_base_point_px: np.ndarray | None = None,
    model_base_point_px: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Return the oriented, ~1px-resampled centerline and its base-designation source.

    This is the same base-to-tip, resampled ``path_px`` the cilium's own
    intensity profile samples, derived from the mask geometry and the
    base/tip designation alone; no channel intensity participates. It is the
    shared sampling axis for the cilium's own channel and for any declared
    channel-role binding, so both share one arclength axis.

    Parameters
    ----------
    path : np.ndarray
        The traced ``(N, 2)`` ``(row, col)`` centerline in pixels.
    profile : MeasurementProfile
        Supplies the ``tip_base`` estimator.
    nucleus_centroid : np.ndarray or None
        Parent nucleus centroid, evidence for the base end.
    accepted_base_point_px : np.ndarray or None
        The cilium's accepted basal-body point.
    model_base_point_px : np.ndarray or None
        A trained base head's predicted base point.

    Returns
    -------
    tuple of (np.ndarray, str)
        The resampled base-to-tip path and the base-designation source: what
        fixed the base (an accepted basal-body point, a model's base point,
        nucleus proximity, or the fallback ordering), which decides whether
        a direction-dependent scalar is reported.
    """

    oriented_path, base_source = _oriented_centerline(
        path,
        profile=profile,
        nucleus_centroid=nucleus_centroid,
        accepted_base_point_px=accepted_base_point_px,
        model_base_point_px=model_base_point_px,
    )
    return intensity_profile_sample_path(oriented_path), base_source


def _execute_intensity_profile(
    profile: MeasurementProfile,
    estimator,
    *,
    path: np.ndarray,
    image: np.ndarray,
    pixel_size_um: float,
    nucleus_centroid: np.ndarray | None,
    accepted_base_point_px: np.ndarray | None = None,
    model_base_point_px: np.ndarray | None = None,
) -> dict[str, object]:
    oriented_path, base_source = _oriented_centerline(
        path,
        profile=profile,
        nucleus_centroid=nucleus_centroid,
        accepted_base_point_px=accepted_base_point_px,
        model_base_point_px=model_base_point_px,
    )
    return _sample_intensity_profile(
        estimator,
        oriented_path=oriented_path,
        image=image,
        pixel_size_um=pixel_size_um,
        base_source=base_source,
    )


def _execute_endpoint_anchored_intensity_profile(
    estimator,
    *,
    path: np.ndarray,
    image: np.ndarray,
    pixel_size_um: float,
    base_endpoint_px: np.ndarray,
    base_source: str,
) -> dict[str, object]:
    oriented_path = orient_path_to_endpoint(path, base_endpoint_px)
    return _sample_intensity_profile(
        estimator,
        oriented_path=oriented_path,
        image=image,
        pixel_size_um=pixel_size_um,
        base_source=base_source,
    )


def _sample_intensity_profile(
    estimator,
    *,
    oriented_path: np.ndarray,
    image: np.ndarray,
    pixel_size_um: float,
    base_source: str,
) -> dict[str, object]:
    sample_path = intensity_profile_sample_path(oriented_path)
    profile_au = np.asarray(estimator(sample_path, image, pixel_size_um), dtype=np.float64)
    if profile_au.ndim != 1:
        raise ValueError(
            f"intensity_profile estimator must return a 1-D array, got shape {profile_au.shape}"
        )
    if profile_au.shape[0] != sample_path.shape[0]:
        raise ValueError(
            "intensity_profile estimator returned "
            f"{profile_au.shape[0]} samples, but the sampled path has "
            f"{sample_path.shape[0]} points"
        )
    return {
        "profile_au": profile_au,
        "path_px": sample_path,
        "base_source": base_source,
        "base_endpoint": np.asarray(oriented_path[0], dtype=np.float64),
        "tip_endpoint": np.asarray(oriented_path[-1], dtype=np.float64),
    }


def _orient_path_from_tip_base(path: np.ndarray, tip_base: dict[str, object]) -> np.ndarray:
    base_endpoint = np.asarray(tip_base["base_endpoint"], dtype=np.float64)
    tip_endpoint = np.asarray(tip_base["tip_endpoint"], dtype=np.float64)
    if np.array_equal(base_endpoint, path[0]) and np.array_equal(tip_endpoint, path[-1]):
        return np.array(path, dtype=np.float64, copy=True)
    if np.array_equal(base_endpoint, path[-1]) and np.array_equal(tip_endpoint, path[0]):
        return np.array(path[::-1], dtype=np.float64, copy=True)
    raise ValueError(
        "tip_base endpoints do not match the supplied path endpoints; "
        "cannot orient intensity profile"
    )


def _validate_required_inputs(
    quantity: str,
    *,
    estimator_id: str | None = None,
    path: np.ndarray | None,
    mask: np.ndarray | None,
    image: np.ndarray | None,
    pixel_size_um: float | None,
    cilium_label_mask: np.ndarray | None = None,
    centerline_mask: np.ndarray | None = None,
) -> None:
    required = (
        *_REQUIRED_INPUTS[quantity],
        *_ESTIMATOR_REQUIRED_INPUTS.get((quantity, estimator_id or ""), ()),
    )
    for input_name in required:
        if input_name == "path" and path is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'path'",
                reason_code="missing_path",
            )
        if input_name == "mask" and mask is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'mask'",
                reason_code="missing_geometry",
            )
        if input_name == "centerline_mask" and centerline_mask is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'centerline_mask'",
                reason_code="missing_geometry",
            )
        if input_name == "image" and image is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'image'",
                reason_code="missing_channel",
            )
        if input_name == "pixel_size_um" and pixel_size_um is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'pixel_size_um'",
                reason_code="missing_calibration",
            )
        if input_name == "cilium_label_mask" and cilium_label_mask is None:
            raise MissingMeasurementInputError(
                f"quantity {quantity!r} requires runtime input 'cilium_label_mask'",
                reason_code="missing_geometry",
            )
