"""Pixel-size validation and named conversions between pixel and micrometre units.

Every measurement in CiliaSCOPE is computed on the pixel lattice and reported
in micrometres. The two meet in exactly one place, the pixel size in
micrometres per pixel, so this module holds the only copy of each conversion
and each function's name states the units on both sides. A curvature in
``1/px`` therefore never reaches a ``_per_um`` column without a call to
:func:`per_px_to_per_um`, and a reader can find every unit change by name.

Notes
-----
Rules that hold at the boundary of a measurement, not guarantees of the
conversions, which are unchecked arithmetic:

- a pixel size is finite and strictly positive (it multiplies in
  :func:`px_to_um` and divides in :func:`per_px_to_per_um`, where zero or a
  negative value would divide by zero or flip the sign). Values outside the
  calibrated catalog {0.05, 0.09, 0.20, 1.00} um/px are accepted; whether an
  estimator is calibrated there is that estimator's concern;
- a length in pixels is finite and non-negative; signed offsets are
  displacements, not lengths;
- a length in micrometres is finite and may be signed (it also serves as a
  physical coordinate difference);
- a curvature (``_per_px``, ``_per_um``) is finite and signed, the sign
  carrying the bend direction.

Callers validate the pixel size once at their public entry with
:func:`validate_pixel_size_um`. A conversion of a finite value can still
overflow to infinity (``1e308 px`` at ``10 um/px``); at the catalog pixel
sizes that bound sits hundreds of orders of magnitude above any cilium-scale
value, and callers that must reject a non-finite result check it where the
quantity is produced.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._text import float_text


def is_valid_pixel_size_um(pixel_size_um: float) -> bool:
    """Whether a pixel size is usable.

    Parameters
    ----------
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    bool
        True when ``pixel_size_um`` is finite and strictly positive.
    """
    return math.isfinite(pixel_size_um) and pixel_size_um > 0.0


def validate_pixel_size_um(pixel_size_um: float) -> float:
    """Validate a pixel size.

    A pixel size must be finite and strictly greater than zero, because it
    multiplies every pixel length and divides every per-pixel curvature.

    Parameters
    ----------
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float
        ``pixel_size_um`` as a float.

    Raises
    ------
    ValueError
        If the pixel size is not finite and strictly positive.
    """
    value = float(pixel_size_um)
    if not is_valid_pixel_size_um(value):
        raise ValueError(
            "pixel_size_um must be a positive finite number, got "
            f"{float_text(value)}"
        )
    return value


def validate_finite_um(value_um: float, name: str) -> float:
    """Validate a finite, possibly signed, micrometre scalar.

    Parameters
    ----------
    value_um : float
        Value in micrometres.
    name : str
        Argument name used in the error message.

    Returns
    -------
    float
        ``value_um`` as a float.

    Raises
    ------
    ValueError
        If the value is not finite.
    """
    value = float(value_um)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {float_text(value)}")
    return value


def validate_finite_profile(values: np.ndarray, name: str) -> np.ndarray:
    """Validate a per-sample profile.

    Used for profiles in micrometres or per micrometre (width, arclength,
    curvature), which must be finite at every sample: a NaN would propagate
    silently into every aggregate computed from the profile.

    Parameters
    ----------
    values : numpy.ndarray
        The profile.
    name : str
        Argument name used in the error message.

    Returns
    -------
    numpy.ndarray
        ``values`` as a contiguous 1-D float64 array.

    Raises
    ------
    ValueError
        If the array is not 1-D or a sample is not finite; the message
        names the first offending index.
    """
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {array.shape}")
    bad = np.flatnonzero(~np.isfinite(array))
    if bad.size:
        raise ValueError(f"{name} contains a non-finite value at index {int(bad[0])}")
    return array


def px_to_um(length_px, pixel_size_um: float):
    """Unchecked conversion of a length or signed displacement to micrometres.

    ``[px] * [um/px] = [um]``; one multiplication per element. No sign,
    calibration or finiteness checks are performed; overflow can yield
    infinity.

    Parameters
    ----------
    length_px
        Length or signed displacement in pixels, scalar or array.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or numpy.ndarray
        The value in micrometres.
    """
    return length_px * pixel_size_um


def um_to_px(length_um, pixel_size_um: float):
    """Unchecked conversion of micrometres to pixels, inverse of :func:`px_to_um`.

    ``[um] / [um/px] = [px]``; one division per element. A negative length
    has no pixel-count meaning; callers that need a pixel count reject a
    negative result. Signed displacements remain signed.

    Parameters
    ----------
    length_um
        Length or signed displacement in micrometres, scalar or array.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or numpy.ndarray
        The value in pixels.

    Raises
    ------
    ZeroDivisionError
        When both operands are Python numbers and the pixel size is zero;
        a NumPy scalar or array follows NumPy's floating-point error policy
        instead.
    """
    return length_um / pixel_size_um


def per_px_to_per_um(value_per_px, pixel_size_um: float):
    """Unchecked conversion of inverse length from per pixel to per micrometre.

    ``[1/px] / [um/px] = [1/um]``; one division per element, sign preserved.

    Parameters
    ----------
    value_per_px
        Inverse length (for example curvature) in 1/px, scalar or array.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or numpy.ndarray
        The value in 1/um.
    """
    return value_per_px / pixel_size_um


def px2_to_um2(area_px2, pixel_size_um: float):
    """Unchecked conversion of square pixels to square micrometres.

    ``[px^2] * [um/px] * [um/px] = [um^2]``, multiplied left to right.
    Callers enforce non-negative area, valid calibration and a finite result.

    Parameters
    ----------
    area_px2
        Area in square pixels, scalar or array.
    pixel_size_um : float
        Pixel size in micrometres per pixel.

    Returns
    -------
    float or numpy.ndarray
        The area in square micrometres.
    """
    return area_px2 * pixel_size_um * pixel_size_um
