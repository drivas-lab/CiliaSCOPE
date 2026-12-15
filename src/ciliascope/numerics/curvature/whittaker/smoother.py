"""Whittaker-Henderson smoothing of an equally spaced signal by sparse LDL^T.

The smoother of a signal ``y`` of length ``n`` with weights ``w`` is the
solution ``z`` of ``(W + lambda D^T D) z = W y``, where ``W = diag(w)`` and
``D`` is the ``(n - d, n)`` matrix of ``d``-th order differences of the
identity. The system matrix is symmetric positive definite and banded with
half-bandwidth ``d``.

Notes
-----
The solve is the equally spaced path of the ``whittaker-eilers`` 0.2.0
smoother
cite-id: whittaker-eilers-crate
(Bowell 2024), reproduced operation for operation, so the smoothed values
are the same floating-point numbers:

1. ``D^T D`` is the integer Gram matrix of the ``d``-fold row difference of
   the identity; each stored entry of the system matrix is
   ``w_i + lambda * (D^T D)_ii`` on the diagonal and ``lambda * (D^T D)_ij``
   off it. Entries that are exactly zero are not stored.
2. Rows and columns are reordered by reverse Cuthill-McKee from a
   George-Liu pseudo-peripheral starting vertex
   (:func:`reverse_cuthill_mckee`; the ordering of ``sprs`` 0.11).
3. The permuted matrix is factored ``L D L^T`` by the up-looking algorithm of
   Tim Davis's LDL package (2005), as ``sprs-ldl`` 0.10 implements it: an
   elimination tree, then for each row
   ``k`` a sparse triangular solve over the row's nonzero pattern, visited
   in the topological order the tree walk produces.
4. ``z`` is recovered by a forward solve with ``L``, a diagonal solve and a
   backward solve with ``L^T``, then un-permuted.

The order in which the factorisation subtracts terms decides the last bits
of every smoothed value, so the pattern order and the column-entry order
are fixed as above rather than delegated to a dense or banded library
solve, whose operation order differs.

The symbolic part (ordering, elimination tree, row patterns) depends only on
``n`` and ``d`` and is cached. The numeric part runs several independent
systems at once: every array carries a trailing system axis and each
arithmetic step is applied elementwise across it, so each system sees the
same sequence of rounded operations as a solve on its own.
"""

from __future__ import annotations

import math
from collections import deque
from functools import lru_cache

import numpy as np


class SmootherSolveError(ValueError):
    """The LDL^T factorisation met an exactly zero pivot."""


def _difference_gram(n: int, order: int) -> dict[tuple[int, int], int]:
    """Nonzero entries ``{(i, j): (D^T D)_ij}`` of the Gram matrix of the
    ``order``-th difference operator on ``n`` samples, in exact integers.

    Row ``r`` of ``D`` carries the stencil ``(-1)^(order - k) C(order, k)``
    at columns ``r + k``, ``k = 0..order``, so ``(D^T D)_ij`` is nonzero only
    for ``|i - j| <= order``.
    """
    stencil = [(-1) ** (order - k) * math.comb(order, k) for k in range(order + 1)]
    n_rows = n - order
    entries: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(max(0, i - order), min(n, i + order + 1)):
            total = 0
            for r in range(max(0, i - order, j - order), min(n_rows - 1, i, j) + 1):
                total += stencil[i - r] * stencil[j - r]
            if total != 0:
                entries[(i, j)] = total
    return entries


def _pseudo_peripheral_rls(root: int, degrees: list[int], adjacency: list[list[int]]):
    """Contender and height of the rooted level structure at ``root``.

    The contender is the minimum-degree vertex of the last level, the first
    one in visiting order when several share the minimum.
    """
    nb_vertices = len(degrees)
    visited = [False] * nb_vertices
    rls = [root]
    visited[root] = True
    rls_index = 0
    height = 0
    current_level_countdown = 1
    next_level_countup = 0
    last_level_len = 1
    while rls_index < len(rls):
        parent = rls[rls_index]
        current_level_countdown -= 1
        for neighbor in adjacency[parent]:
            if not visited[neighbor]:
                visited[neighbor] = True
                next_level_countup += 1
                rls.append(neighbor)
        if current_level_countdown == 0:
            if next_level_countup > 0:
                last_level_len = next_level_countup
            current_level_countdown = next_level_countup
            next_level_countup = 0
            height += 1
        rls_index += 1
    last_level = rls[len(rls) - last_level_len :]
    contender = last_level[0]
    for vertex in last_level[1:]:
        if degrees[vertex] < degrees[contender]:
            contender = vertex
    return contender, height


def _pseudo_peripheral_start(visited, degrees, adjacency) -> int:
    """George-Liu pseudo-peripheral vertex of the first unvisited component."""
    current = visited.index(False)
    if degrees[current] == 0:
        return current
    contender, current_height = _pseudo_peripheral_rls(current, degrees, adjacency)
    while True:
        contender_contender, contender_height = _pseudo_peripheral_rls(
            contender, degrees, adjacency
        )
        if contender_height > current_height:
            current_height = contender_height
            current = contender
            contender = contender_contender
        else:
            return current


def reverse_cuthill_mckee(adjacency: list[list[int]]) -> list[int]:
    """Reverse Cuthill-McKee permutation of a symmetric sparsity pattern.

    Parameters
    ----------
    adjacency : list of list of int
        ``adjacency[i]`` lists the stored column indices of row ``i`` in
        ascending order, the diagonal included.

    Returns
    -------
    list of int
        ``perm`` with ``perm[k]`` the original vertex placed at position
        ``k``.

    Notes
    -----
    Each connected component starts from a George-Liu pseudo-peripheral
    vertex. New neighbours of each visited vertex are queued in ascending
    degree (the diagonal does not count towards a degree); ties keep their
    column order.
    """
    nb_vertices = len(adjacency)
    degrees = [sum(1 for j in row if j != i) for i, row in enumerate(adjacency)]
    perm = [0] * nb_vertices
    visited = [False] * nb_vertices
    queue: deque[int] = deque()
    for count in range(nb_vertices):
        if queue:
            current = queue.popleft()
        else:
            current = _pseudo_peripheral_start(visited, degrees, adjacency)
        perm[nb_vertices - count - 1] = current
        visited[current] = True
        neighbors = []
        for neighbor in adjacency[current]:
            if not visited[neighbor]:
                neighbors.append((degrees[neighbor], neighbor))
                visited[neighbor] = True
        neighbors.sort(key=lambda item: item[0])
        queue.extend(neighbor for _, neighbor in neighbors)
    return perm


class _Factorisation:
    """Symbolic LDL^T of ``W + lambda D^T D`` for one ``(n, order)``.

    Holds the ordering, the stored entries of each permuted column, each
    row's pattern in visiting order, and the slot every ``L`` entry is
    written to.
    """

    def __init__(self, n: int, order: int) -> None:
        gram = _difference_gram(n, order)
        # The diagonal is always stored: it carries the weights even where
        # the penalty vanishes (a signal no longer than the order).
        for i in range(n):
            gram.setdefault((i, i), 0)
        adjacency: list[list[int]] = [[] for _ in range(n)]
        for i, j in sorted(gram):
            adjacency[i].append(j)
        perm = reverse_cuthill_mckee(adjacency)
        perm_inv = [0] * n
        for new, old in enumerate(perm):
            perm_inv[old] = new

        # Elimination tree and column counts of L.
        parent = [-1] * n
        flag = [0] * n
        l_nz = [0] * n
        for k in range(n):
            flag[k] = k
            parent[k] = -1
            l_nz[k] = 0
            for old_row in adjacency[perm[k]]:
                i = perm_inv[old_row]
                if i < k:
                    while flag[i] != k:
                        if parent[i] == -1:
                            parent[i] = k
                        l_nz[i] += 1
                        flag[i] = k
                        i = parent[i]
        colptr = [0] * (n + 1)
        for k in range(n):
            colptr[k + 1] = colptr[k] + l_nz[k]

        # Row-by-row numeric program: the stored entries of row k that lie on
        # or left of the diagonal, in column storage order, and the row's
        # pattern in the order the triangular solve visits it.
        flag = [0] * n
        fill = [0] * n
        l_rows: list[int] = [0] * colptr[n]
        rows_program = []
        for k in range(n):
            flag[k] = k
            entries = []
            pattern: list[int] = []
            for old_row in adjacency[perm[k]]:
                i = perm_inv[old_row]
                if i > k:
                    continue
                entries.append((i, old_row, perm[k]))
                path = []
                while flag[i] != k:
                    path.append(i)
                    flag[i] = k
                    i = parent[i]
                pattern = path + pattern
            steps = []
            for i in pattern:
                start = colptr[i]
                stop = start + fill[i]
                steps.append((i, list(range(start, stop)), stop))
                l_rows[stop] = k
                fill[i] += 1
            rows_program.append((entries, steps))

        self.n = n
        self.order = order
        self.gram = gram
        self.perm = np.asarray(perm, dtype=np.intp)
        self.perm_inv = np.asarray(perm_inv, dtype=np.intp)
        self.colptr = colptr
        self.l_rows = l_rows
        self.rows_program = rows_program

    def factor(self, lambdas: np.ndarray, weights: np.ndarray):
        """Numeric LDL^T of ``diag(weights[:, s]) + lambdas[s] * D^T D`` for every system ``s``.

        ``lambdas`` has shape ``(S,)`` and ``weights`` shape ``(n, S)``.
        Returns ``(l_data, diag)`` with shapes ``(nnz(L), S)`` and ``(n, S)``.
        """
        n = self.n
        n_sys = lambdas.shape[0]
        gram = self.gram
        y = np.zeros((n, n_sys))
        diag = np.zeros((n, n_sys))
        l_data = np.zeros((self.colptr[n], n_sys))
        for k, (entries, steps) in enumerate(self.rows_program):
            for i, old_row, old_col in entries:
                value = lambdas * float(gram[(old_row, old_col)])
                if old_row == old_col:
                    value = weights[old_row] + value
                y[i] = y[i] + value
            dk = y[k].copy()
            y[k] = 0.0
            for i, positions, slot in steps:
                yi = y[i].copy()
                y[i] = 0.0
                for position in positions:
                    row = self.l_rows[position]
                    y[row] = y[row] - l_data[position] * yi
                l_ki = yi / diag[i]
                dk = dk - l_ki * yi
                l_data[slot] = l_ki
            if np.any(dk == 0.0):
                raise SmootherSolveError(
                    f"the smoothing system is singular: pivot {k} of its LDL^T "
                    "factorisation is exactly zero"
                )
            diag[k] = dk
        return l_data, diag

    def solve(self, l_data: np.ndarray, diag: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Solve every factored system for its right-hand side column of ``rhs`` ``(n, S)``."""
        n = self.n
        x = rhs[self.perm].copy()
        colptr = self.colptr
        l_rows = self.l_rows
        for col in range(n):
            x_col = x[col]
            for position in range(colptr[col], colptr[col + 1]):
                row = l_rows[position]
                x[row] = x[row] - l_data[position] * x_col
        x = x / diag
        for col in range(n - 1, -1, -1):
            x_outer = x[col].copy()
            for position in range(colptr[col], colptr[col + 1]):
                x_outer = x_outer - l_data[position] * x[l_rows[position]]
            x[col] = x_outer
        return x[self.perm_inv]


@lru_cache(maxsize=64)
def factorisation(n: int, order: int) -> _Factorisation:
    """Cached symbolic factorisation for signals of length ``n`` at difference order ``order``.

    Parameters
    ----------
    n : int
        Signal length.
    order : int
        Difference penalty order.

    Returns
    -------
    _Factorisation
        The shared factorisation; up to 64 ``(n, order)`` pairs are kept.
    """
    return _Factorisation(n, order)


def smooth_many(y: np.ndarray, order: int, lambdas: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Whittaker-Henderson smooth of ``y`` under several ``(lambda, weights)`` pairs.

    Parameters
    ----------
    y : numpy.ndarray
        Signal, shape ``(n,)``.
    order : int
        Difference penalty order ``d``.
    lambdas : numpy.ndarray
        Smoothing parameters, shape ``(S,)``.
    weights : numpy.ndarray
        Per-sample weights of each system, shape ``(n, S)``.

    Returns
    -------
    numpy.ndarray
        ``(n, S)`` smoothed signals, column ``s`` solving
        ``(W_s + lambdas[s] D^T D) z = W_s y``. Each column is the same
        floating-point result as a solve of that system alone.

    Raises
    ------
    SmootherSolveError
        If ``n < order``, or a pivot of the factorisation is exactly zero.
    """
    n = y.shape[0]
    if n < order:
        raise SmootherSolveError(
            f"a signal of {n} samples is too short for a difference penalty of order {order}"
        )
    fact = factorisation(n, order)
    l_data, diag = fact.factor(lambdas, weights)
    return fact.solve(l_data, diag, weights * y[:, None])


def smooth(y: np.ndarray, order: int, lambda_: float) -> np.ndarray:
    """Whittaker-Henderson smooth of ``y`` with unit weights at one ``lambda``.

    Parameters
    ----------
    y : numpy.ndarray
        Signal, shape ``(n,)``.
    order : int
        Difference penalty order ``d``.
    lambda_ : float
        Smoothing parameter.

    Returns
    -------
    numpy.ndarray
        The length-``n`` solution of ``(I + lambda D^T D) z = y``.

    Raises
    ------
    SmootherSolveError
        If ``n < order``, or a pivot of the factorisation is exactly zero.
    """
    n = y.shape[0]
    lambdas = np.array([lambda_], dtype=np.float64)
    weights = np.ones((n, 1))
    if n < order:
        raise SmootherSolveError(
            f"a signal of {n} samples is too short for a difference penalty of order {order}"
        )
    fact = factorisation(n, order)
    l_data, diag = fact.factor(lambdas, weights)
    return fact.solve(l_data, diag, y[:, None].copy())[:, 0]
