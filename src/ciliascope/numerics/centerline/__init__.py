"""Deterministic endpoint-to-endpoint traversal of an already-thinned skeleton.

Skeletonization happens elsewhere: callers thin the foreground mask with the
``skimage`` thinning functions and use :func:`trace_skeleton_path` only for
the graph traversal of the result. Base-to-tip orientation is in
:mod:`ciliascope.numerics.centerline.orientation`.

An endpoint is a skeleton pixel whose skeleton neighbours form one unbroken
run around it: walking its eight neighbours in order (north, north-east,
east, ..., north-west), the occupied ones are consecutive. A pixel with one
neighbour is an endpoint. So is the corner of a three-pixel triangle at a
tip, such as either outer pixel of a short bar capping a stem::

    .###.
    ..#..
    ..#..

whose two neighbours (the bar's middle pixel and the stem pixel below it)
touch each other along a side. A thinning can leave such a bar where a
cilium's end is wider than its shaft; counting only one-neighbour pixels, that
end has no endpoint, and the stem's other end is left as the only one. The
corner of a turn in a one-pixel chain, whose two neighbours touch only at a
corner (one north, one east), has them separated by the empty north-east
position and is not an endpoint, so a closed loop stays without endpoints.

Traversal order is fixed so the same skeleton always gives the same path:
pixels are enumerated in row-major order, the eight neighbours of a pixel
are visited in ``(d_row, d_col)`` order ``(-1, -1), (-1, 0), ..., (1, 1)``,
and ties between equally distant endpoints go to the first in row-major
order.
"""

from __future__ import annotations

from collections import deque

import numpy as np

_NEIGHBOUR_OFFSETS = tuple(
    (d_row, d_col) for d_row in (-1, 0, 1) for d_col in (-1, 0, 1) if (d_row, d_col) != (0, 0)
)


def _neighbours(row: int, col: int, pixel_set: set) -> list:
    result = []
    for d_row, d_col in _NEIGHBOUR_OFFSETS:
        r = row + d_row
        c = col + d_col
        if r < 0 or c < 0:
            continue
        if (r, c) in pixel_set:
            result.append((r, c))
    return result


def _bfs(start: tuple, pixel_set: set) -> tuple[dict, dict]:
    distances = {start: 0}
    parents = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        current_distance = distances[current]
        for neighbour in _neighbours(current[0], current[1], pixel_set):
            if neighbour not in distances:
                distances[neighbour] = current_distance + 1
                parents[neighbour] = current
                queue.append(neighbour)
    return distances, parents


# The eight neighbour offsets in order round the pixel, starting north.
_RING_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _is_endpoint(pixel: tuple, pixel_set: set) -> bool:
    """Whether ``pixel``'s skeleton neighbours form one unbroken run around it."""

    occupied = [(pixel[0] + d_row, pixel[1] + d_col) in pixel_set for d_row, d_col in _RING_OFFSETS]
    runs = sum(1 for index in range(8) if occupied[index] and not occupied[index - 1])
    return runs == 1


def _farthest_endpoint(distances: dict, endpoints: list) -> tuple:
    max_distance = max(distances[endpoint] for endpoint in endpoints)
    for endpoint in endpoints:
        if distances[endpoint] == max_distance:
            return endpoint
    raise AssertionError("at least one endpoint has the maximum distance")


def trace_skeleton_path(skeleton) -> np.ndarray:
    """Endpoint-to-endpoint path through a single-component 8-connected skeleton.

    Parameters
    ----------
    skeleton
        2-D bool ``numpy.ndarray``, already thinned.

    Returns
    -------
    numpy.ndarray
        ``(N, 2)`` float64 array of ``(row, col)`` pixel coordinates.

    Raises
    ------
    ValueError
        When the input is not a 2-D bool array, or the skeleton is empty, a
        single pixel, disconnected, a closed loop with no endpoint, or has
        only one endpoint.

    Notes
    -----
    The path is the breadth-first diameter between endpoints (pixels whose
    skeleton neighbours form one unbroken run around them, as the module
    docstring defines): a first search from the first endpoint in row-major
    order finds the farthest endpoint ``A``, a second search from ``A`` finds
    the farthest endpoint ``B``, and the path runs from ``A`` to ``B`` along
    the second search tree. A skeleton with cycles still gives an
    endpoint-to-endpoint path when it has two endpoints.
    """
    if not isinstance(skeleton, np.ndarray) or skeleton.dtype != np.bool_ or skeleton.ndim != 2:
        raise ValueError("skeleton must be a bool numpy.ndarray with shape (H, W)")
    # np.argwhere lists the true pixels in row-major order.
    pixels = [(int(r), int(c)) for r, c in np.argwhere(skeleton).tolist()]
    if not pixels:
        raise ValueError("skeleton is empty after thinning; mask may have been removed")
    if len(pixels) == 1:
        raise ValueError("skeleton has only one pixel; cannot form a polyline")
    pixel_set = set(pixels)

    component, _ = _bfs(pixels[0], pixel_set)
    if len(component) != len(pixel_set):
        raise ValueError(
            "skeleton has multiple connected components; cannot choose a single "
            "endpoint-to-endpoint centerline"
        )

    endpoints = [p for p in pixels if _is_endpoint(p, pixel_set)]
    if not endpoints:
        raise ValueError(
            "skeleton has no endpoints; the centerline appears to be a closed loop, "
            "which is not supported for cilium polylines"
        )
    if len(endpoints) == 1:
        raise ValueError(
            "skeleton has 1 endpoint; cannot form an endpoint-to-endpoint centerline"
        )

    distances_from_first, _ = _bfs(endpoints[0], pixel_set)
    far_a = _farthest_endpoint(distances_from_first, endpoints)
    distances_from_a, parents_from_a = _bfs(far_a, pixel_set)
    far_b = _farthest_endpoint(distances_from_a, endpoints)

    polyline = []
    current = far_b
    while current is not None:
        polyline.append(current)
        current = parents_from_a[current]
    polyline.reverse()

    if len(polyline) < 2:
        raise ValueError(f"skeleton diameter is {len(polyline)}; cannot form a polyline")
    return np.array(polyline, dtype=np.float64).reshape(len(polyline), 2)
