"""Eigendecomposition of a small real symmetric matrix by Householder
tridiagonalisation and implicit symmetric QR with a Wilkinson shift.

This is the Taubin circle fit's eigensolver: the textbook symmetric QR
algorithm (Householder reduction to tridiagonal form, then Givens-chased
implicit QR steps with a Wilkinson shift). The decomposition reads only the
lower triangle (diagonal included) of the input; the scale is the largest
absolute entry of the whole matrix. The eigenvalues are returned unsorted,
eigenvector ``j`` in column ``j``.

Notes
-----
Every step follows the operation order of the ``nalgebra`` 0.34
``SymmetricEigen`` decomposition: scaling of the matrix by its largest
absolute entry, the Householder vector normalisation, rank-2 updates
of the lower triangle, the Givens sign conventions, a closed-form treatment
of a final 2x2 block, and the deflation test.

It is written out rather than taken from ``numpy.linalg.eigh`` so that the
result does not depend on which LAPACK the installed numpy was built
against. Different LAPACK builds give the same eigenpairs to within a few
ulps but not the same bits, and the Taubin estimate seeds an iterative fit
that carries those bits through to the reported radius; a fixed operation
order makes the radius the same on every platform.
"""

from __future__ import annotations

import math

import numpy as np

from ciliascope.numerics._kernel_cache import cached_njit

_EPS = 2.220446049250313e-16
"""float64 machine epsilon, the deflation tolerance."""


@cached_njit
def _signum(value: float) -> float:
    """``+1`` for ``+0`` and positive values, ``-1`` for ``-0`` and negative values."""
    return math.copysign(1.0, value)


@cached_njit
def _wilkinson_shift(tmm: float, tnn: float, tmn: float) -> float:
    """Eigenvalue of the trailing 2x2 block ``[[tmm, tmn], [tmn, tnn]]`` closest to ``tnn``."""
    sq_tmn = tmn * tmn
    if sq_tmn != 0.0:
        d = (tmm - tnn) * 0.5
        return tnn - sq_tmn / (d + _signum(d) * math.sqrt(d * d + sq_tmn))
    return tnn


@cached_njit
def _delimit_subproblem(diag, off_diag, end: int):
    n = end
    while n > 0:
        m = n - 1
        if abs(off_diag[m]) > _EPS * (abs(diag[n]) + abs(diag[m])):
            break
        n -= 1
    if n == 0:
        return 0, 0
    new_start = n - 1
    while new_start > 0:
        m = new_start - 1
        if off_diag[m] == 0.0 or abs(off_diag[m]) <= _EPS * (
            abs(diag[new_start]) + abs(diag[m])
        ):
            off_diag[m] = 0.0
            break
        new_start -= 1
    return new_start, n


@cached_njit
def _rotate_columns(q, col: int, c: float, s: float) -> None:
    """Apply the rotation ``(c, s)`` to columns ``col, col + 1`` of ``q`` from the right."""
    for j in range(q.shape[0]):
        a = q[j, col]
        b = q[j, col + 1]
        q[j, col] = a * c + s * b
        q[j, col + 1] = -s * a + b * c


@cached_njit
def _tridiagonalise(m, off_diag) -> None:
    """Householder reduction of the lower triangle of ``m`` in place.

    On return the diagonal of ``m`` is the tridiagonal diagonal, column
    ``i`` below the subdiagonal holds the ``i``-th unit Householder axis, and
    ``off_diag[i]`` the signed subdiagonal.
    """
    n = m.shape[0]
    p = np.zeros(n - 1)
    for i in range(n - 1):
        k = n - 1 - i
        # Householder axis of m[i+1:, i].
        sq = 0.0
        for r in range(i + 1, n):
            sq += m[r, i] * m[r, i]
        norm = math.sqrt(sq)
        x0 = m[i + 1, i]
        if x0 >= 0.0:
            modulus = x0
            sign = 1.0
        else:
            modulus = -x0
            sign = -1.0
        signed_norm = sign * norm
        factor = (sq + modulus * norm) * 2.0
        m[i + 1, i] = x0 + signed_norm
        if factor == 0.0:
            off_diag[i] = signed_norm
            continue
        scale = math.sqrt(factor)
        for r in range(i + 1, n):
            m[r, i] = m[r, i] / scale
        sq = 0.0
        for r in range(i + 1, n):
            sq += m[r, i] * m[r, i]
        norm = math.sqrt(sq)
        for r in range(i + 1, n):
            m[r, i] = m[r, i] / norm
        off_diag[i] = -signed_norm

        # p = 2 * A * v with A the trailing block, read from its lower triangle.
        base = i + 1
        val = m[base, i]
        for r in range(k):
            p[i + r] = (2.0 * val) * m[base + r, base]
        acc = 0.0
        for r in range(1, k):
            acc += m[base + r, base] * m[base + r, i]
        p[i] = p[i] + 2.0 * acc
        for j in range(1, k):
            acc = 0.0
            for r in range(j, k):
                acc += m[base + r, base + j] * m[base + r, i]
            val = m[base + j, i]
            p[i + j] = p[i + j] + 2.0 * acc
            for r in range(j + 1, k):
                p[i + r] = (2.0 * val) * m[base + r, base + j] + p[i + r]

        dot = 0.0
        for r in range(k):
            dot += m[base + r, i] * p[i + r]

        # A <- A - p v^T - v p^T + 2 (v . p) v v^T, lower triangle only.
        for j in range(k):
            alpha = -m[base + j, i]
            for r in range(j, k):
                m[base + r, base + j] = alpha * p[i + r] + m[base + r, base + j]
        for j in range(k):
            alpha = -p[i + j]
            for r in range(j, k):
                m[base + r, base + j] = alpha * m[base + r, i] + m[base + r, base + j]
        two_dot = dot * 2.0
        for j in range(k):
            alpha = two_dot * m[base + j, i]
            for r in range(j, k):
                m[base + r, base + j] = alpha * m[base + r, i] + m[base + r, base + j]


@cached_njit
def _assemble_q(m, signs):
    """Orthogonal factor of the tridiagonalisation from the stored Householder axes."""
    n = m.shape[0]
    res = np.eye(n)
    for i in range(n - 2, -1, -1):
        sign = _signum(signs[i])
        m_two = sign * -2.0
        for c in range(i, n):
            acc = 0.0
            for r in range(i + 1, n):
                acc += m[r, i] * res[r, c]
            factor = acc * m_two
            for r in range(i + 1, n):
                res[r, c] = factor * m[r, i] + sign * res[r, c]
    return res


@cached_njit
def symmetric_eigen(matrix):
    """Eigendecomposition of a real symmetric matrix.

    Compiled with numba.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``(n, n)`` real symmetric matrix, not modified; apart from the
        scale, only its lower triangle is read.

    Returns
    -------
    eigenvalues : numpy.ndarray
        ``(n,)``, unsorted.
    eigenvectors : numpy.ndarray
        ``(n, n)``, eigenvector ``j`` in column ``j``.

    Notes
    -----
    The matrix is scaled by its largest absolute entry before the
    decomposition and the eigenvalues are scaled back afterwards. The
    iteration runs until every off-diagonal entry is negligible relative to
    its two diagonal neighbours at machine epsilon.
    """
    n = matrix.shape[0]
    m = matrix.copy()
    amax = abs(m[0, 0])
    for j in range(n):
        for i in range(n):
            amax = max(amax, abs(m[i, j]))
    if amax != 0.0:
        for j in range(n):
            for i in range(n):
                m[i, j] = m[i, j] / amax

    off_signed = np.zeros(max(n - 1, 0))
    _tridiagonalise(m, off_signed)
    diag = np.empty(n)
    for i in range(n):
        diag[i] = m[i, i]
    q = _assemble_q(m, off_signed)
    off = np.empty(max(n - 1, 0))
    for i in range(n - 1):
        off[i] = abs(off_signed[i])

    if n == 1:
        for i in range(n):
            diag[i] = diag[i] * amax
        return diag, q

    start, end = _delimit_subproblem(diag, off, n - 1)
    while end != start:
        subdim = end - start + 1
        if subdim > 2:
            m_idx = end - 1
            n_idx = end
            vec_x = diag[start] - _wilkinson_shift(diag[m_idx], diag[n_idx], off[m_idx])
            vec_y = off[start]
            for i in range(start, n_idx):
                j = i + 1
                if vec_y == 0.0:
                    break
                if vec_x >= 0.0:
                    mod0 = vec_x
                    sign0 = 1.0
                else:
                    mod0 = -vec_x
                    sign0 = -1.0
                denom = math.sqrt(mod0 * mod0 + vec_y * vec_y)
                c = mod0 / denom
                s = -vec_y / (sign0 * denom)
                norm = sign0 * denom
                if i > start:
                    off[i - 1] = norm
                mii = diag[i]
                mjj = diag[j]
                mij = off[i]
                cc = c * c
                ss = s * s
                cs = c * s
                b = cs * 2.0 * mij
                diag[i] = (cc * mii + ss * mjj) - b
                diag[j] = (ss * mii + cc * mjj) + b
                off[i] = cs * (mii - mjj) + mij * (cc - ss)
                if i != n_idx - 1:
                    vec_x = off[i]
                    vec_y = -s * off[i + 1]
                    off[i + 1] = off[i + 1] * c
                _rotate_columns(q, i, c, -s)
            if abs(off[m_idx]) <= _EPS * (abs(diag[m_idx]) + abs(diag[n_idx])):
                end -= 1
        elif subdim == 2:
            h00 = diag[start]
            h11 = diag[start + 1]
            h10 = off[start]
            val = (h00 - h11) * 0.5
            discr = h10 * h10 + val * val
            sqrt_discr = math.sqrt(discr)
            half_tra = (h00 + h11) * 0.5
            eig0 = half_tra + sqrt_discr
            eig1 = half_tra - sqrt_discr
            if abs(eig0 - diag[start + 1]) > abs(eig0 - diag[start]):
                basis_x = eig0 - diag[start + 1]
                basis_y = off[start]
            else:
                basis_x = off[start]
                basis_y = eig0 - diag[start]
            diag[start] = eig0
            diag[start + 1] = eig1
            if basis_x >= 0.0:
                mod0 = basis_x
                sign0 = 1.0
            else:
                mod0 = -basis_x
                sign0 = -1.0
            denom = math.sqrt(mod0 * mod0 + basis_y * basis_y)
            if denom > _EPS:
                rot_c = mod0 / denom
                rot_s = basis_y / (sign0 * denom)
                _rotate_columns(q, start, rot_c, rot_s)
            end -= 1
        start, end = _delimit_subproblem(diag, off, end)

    for i in range(n):
        diag[i] = diag[i] * amax
    return diag, q
