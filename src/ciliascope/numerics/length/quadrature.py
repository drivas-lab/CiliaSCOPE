"""Fixed Gauss-Legendre quadrature of order 10 on a single span ``[a, b]``.

Nodes and weights are those of ``numpy.polynomial.legendre.leggauss(10)``,
transcribed at full float64 precision. A transcription error would break the
sum-of-weights identity (``sum w_i = 2``) and exactness on ``x^19`` over
``[-1, 1]``, both of which are checked directly, so it fails there rather
than inside an estimator.

Notes
-----
The rule is exact on polynomials of degree <= 19. The B-spline arclength
integrand ``|g'(u)|`` is the square root of a sum of squared cubic-spline
derivative components, so it is not polynomial, and it is smooth on a knot
span only where the speed does not vanish. Polynomial exactness therefore
does not bound its integration error; that error is measured by an
independent span-integral comparison, separately from curve-fitting error.
The order is fixed and supplies no adaptive error estimate.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

GAUSS_LEGENDRE_10_NODES = np.array(
    [
        -9.739065285171717434e-01,
        -8.650633666889845363e-01,
        -6.794095682990244356e-01,
        -4.333953941292472134e-01,
        -1.488743389816312157e-01,
        1.488743389816312157e-01,
        4.333953941292472134e-01,
        6.794095682990244356e-01,
        8.650633666889845363e-01,
        9.739065285171717434e-01,
    ],
    dtype=np.float64,
)

GAUSS_LEGENDRE_10_WEIGHTS = np.array(
    [
        6.667134430868813799e-02,
        1.494513491505803926e-01,
        2.190863625159820138e-01,
        2.692667193099965162e-01,
        2.955242247147528145e-01,
        2.955242247147528145e-01,
        2.692667193099965162e-01,
        2.190863625159820138e-01,
        1.494513491505803926e-01,
        6.667134430868813799e-02,
    ],
    dtype=np.float64,
)


def _finite_span(a: float, b: float) -> None:
    if not np.isfinite(a):
        raise ValueError("a must be finite")
    if not np.isfinite(b):
        raise ValueError("b must be finite")


def gl10_nodes_on_span(a: float, b: float) -> np.ndarray:
    """The ten quadrature abscissae mapped onto ``[a, b]``.

    Parameters
    ----------
    a, b : float
        Finite span ends.

    Returns
    -------
    numpy.ndarray
        ``mid + half * x_i`` with ``mid = (a + b) / 2`` and
        ``half = (b - a) / 2``.

    Raises
    ------
    ValueError
        If a span end or a node is not finite.
    """
    _finite_span(a, b)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    nodes = mid + half * GAUSS_LEGENDRE_10_NODES
    if not np.isfinite(nodes).all():
        raise ValueError("a and b must give finite quadrature nodes")
    return nodes


def gl10_sum_on_span(a: float, b: float, values) -> float:
    """Gauss-Legendre sum for integrand values at :func:`gl10_nodes_on_span`.

    Parameters
    ----------
    a, b : float
        Finite span ends.
    values
        Integrand values ``f_i`` at the ten nodes: a finite one-dimensional
        vector of exactly ten samples.

    Returns
    -------
    float
        ``half * sum_i w_i f_i``. The weighted sum runs from ``0.0`` in node
        order, then is scaled by the half-span Jacobian.

    Raises
    ------
    ValueError
        On a wrong shape, a non-finite value or span end, or a non-finite
        result.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (10,):
        raise ValueError("values must be a one-dimensional vector of exactly 10 samples")
    if not np.isfinite(values).all():
        raise ValueError("values must contain only finite samples")
    _finite_span(a, b)
    half = 0.5 * (b - a)
    total = 0.0
    for weight, value in zip(GAUSS_LEGENDRE_10_WEIGHTS.tolist(), np.asarray(values).tolist()):
        total += weight * value
    result = half * total
    if not np.isfinite(result):
        raise ValueError("span and values must give a finite quadrature result")
    return result


def integrate_gl10(a: float, b: float, f: Callable[[float], float]) -> float:
    """Integrate ``f`` on ``[a, b]`` by order-10 Gauss-Legendre quadrature.

    Parameters
    ----------
    a, b : float
        Finite span ends.
    f : Callable[[float], float]
        Integrand.

    Returns
    -------
    float
        The integral; exact on polynomials of degree <= 19 up to rounding.
        An empty span (``a == b``) integrates to zero.

    Raises
    ------
    ValueError
        As :func:`gl10_nodes_on_span` and :func:`gl10_sum_on_span`.
    """
    nodes = gl10_nodes_on_span(a, b)
    return gl10_sum_on_span(a, b, [f(float(u)) for u in nodes.tolist()])
