"""Nearest-nucleus rules for a point in a field of view.

Two rules turn a point into a nucleus: the nucleus whose centroid is nearest,
and the nucleus that contains the point or, failing containment, whose
boundary is nearest. The conditioned cilium cascade snaps its voted parent
point by the boundary rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ciliascope.numerics.nucleus._validation import int64_label_image
from ciliascope.numerics.nucleus.geometry import label_centroids


def nucleus_centroids(nucleus_instances: np.ndarray) -> dict[int, np.ndarray]:
    """Map positive integer nucleus labels to measured ``(row, col)`` centroids.

    Parameters
    ----------
    nucleus_instances : np.ndarray
        2-D integer label image; converted losslessly to int64.

    Returns
    -------
    dict[int, np.ndarray]
        ``{label: array([row, col])}`` in pixels, keys ascending; each
        centroid is the mean pixel coordinate of the label
        (:func:`ciliascope.numerics.nucleus.geometry.label_centroids`).

    Raises
    ------
    TypeError
        If the image is not of an integer dtype.
    ValueError
        If it is not 2-D, a label does not fit in int64, or a label is
        negative.
    """
    return label_centroids(int64_label_image(nucleus_instances, "nucleus_instances"))


def nearest_nucleus_by_centroid(
    point: np.ndarray,
    labels: list[int],
    centroid_array: np.ndarray,
) -> int:
    """Assign a point to the nucleus whose centroid is nearest it.

    Parameters
    ----------
    point : np.ndarray
        ``(row, col)`` in pixels.
    labels : list[int]
        Nucleus labels, aligned row-for-row with ``centroid_array``.
    centroid_array : np.ndarray
        ``(N, 2)`` centroids; row ``i`` belongs to ``labels[i]``, as produced
        from :func:`nucleus_centroids` by
        ``labels = sorted(centroids); centroid_array = np.array([centroids[l] for l in labels])``.

    Returns
    -------
    int
        The label with the smallest Euclidean distance from ``point`` to its
        centroid; ties go to the earliest label in ``labels``.

    Notes
    -----
    The conditioned cilium cascade's parent head regresses offsets toward the
    parent centroid, but the cascade snaps the voted point to the nearest
    nucleus boundary (:func:`nearest_nucleus_by_boundary`), so the two rules
    can diverge for a voted point that lands outside every nucleus.
    """
    distances = np.linalg.norm(centroid_array - np.asarray(point, dtype=np.float64), axis=1)
    return labels[int(np.argmin(distances))]


@dataclass(frozen=True)
class NucleusBoundaryIndex:
    """Exact nearest-nucleus lookup over one reusable spatial index.

    Attributes
    ----------
    coordinates : np.ndarray
        ``(M, 2)`` float64 pixel coordinates of every nucleus, concatenated
        in label order.
    coordinate_labels : np.ndarray
        ``(M,)`` int64 label of each coordinate.
    label_priority : Mapping[int, int]
        Position of each label in the caller's label order, used to break
        ties.
    tree : cKDTree
        k-d tree over ``coordinates``.
    """

    coordinates: np.ndarray
    coordinate_labels: np.ndarray
    label_priority: Mapping[int, int]
    tree: cKDTree

    @classmethod
    def from_coordinates(
        cls,
        labels: list[int],
        coordinates_by_label: Mapping[int, np.ndarray],
    ) -> NucleusBoundaryIndex:
        """Build one index while retaining the caller's label tie order.

        Parameters
        ----------
        labels : list[int]
            Labels in tie-break order (earlier wins).
        coordinates_by_label : Mapping[int, np.ndarray]
            ``(N, 2)`` pixel coordinates per label; a label with none is
            skipped.

        Returns
        -------
        NucleusBoundaryIndex

        Raises
        ------
        ValueError
            If a coordinate array is not ``(N, 2)``, or no label has any
            coordinate.
        """
        coordinate_blocks: list[np.ndarray] = []
        label_blocks: list[np.ndarray] = []
        for label in labels:
            coordinates = np.asarray(coordinates_by_label[label])
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(
                    "nucleus coordinates must have shape (N, 2), got "
                    f"{coordinates.shape} for label {label}"
                )
            if coordinates.shape[0] == 0:
                continue
            coordinate_blocks.append(coordinates.astype(np.float64, copy=False))
            label_blocks.append(
                np.full(coordinates.shape[0], int(label), dtype=np.int64)
            )
        if not coordinate_blocks:
            raise ValueError("cannot build a nucleus boundary index without coordinates")
        all_coordinates = np.concatenate(coordinate_blocks, axis=0)
        return cls(
            coordinates=all_coordinates,
            coordinate_labels=np.concatenate(label_blocks),
            label_priority={int(label): index for index, label in enumerate(labels)},
            tree=cKDTree(all_coordinates),
        )

    def nearest_label(self, point: np.ndarray) -> int:
        """Return the exact nearest label, resolving ties by label order.

        The k-d tree gives the nearest distance; every coordinate within the
        next float above it is then re-measured by exact squared Euclidean
        distance, and among the coordinates at the minimum the label earliest
        in the caller's order is returned.
        """
        query_point = np.asarray(point, dtype=np.float64)
        nearest_distance, nearest_index = self.tree.query(query_point, k=1)
        radius = np.nextafter(float(nearest_distance), np.inf)
        candidate_indices = list(self.tree.query_ball_point(query_point, radius))
        if int(nearest_index) not in candidate_indices:
            candidate_indices.append(int(nearest_index))
        candidate_coordinates = self.coordinates[candidate_indices]
        deltas = candidate_coordinates - query_point
        squared_distances = np.einsum("ij,ij->i", deltas, deltas)
        minimum = squared_distances.min()
        nearest_labels = self.coordinate_labels[
            np.asarray(candidate_indices, dtype=np.intp)[squared_distances == minimum]
        ]
        return min(
            (int(label) for label in nearest_labels),
            key=self.label_priority.__getitem__,
        )


def nearest_nucleus_by_boundary(
    nucleus_instances: np.ndarray,
    labels: list[int],
    point: np.ndarray,
    *,
    coordinates_by_label: Mapping[int, np.ndarray] | None = None,
    spatial_index: NucleusBoundaryIndex | None = None,
) -> int:
    """Assign a point to the nucleus that contains it, else the nearest one.

    This is the parent-snapping rule the conditioned cilium cascade applies
    to its voted parent point.

    Parameters
    ----------
    nucleus_instances : np.ndarray
        2-D nucleus label map.
    labels : list[int]
        Candidate labels in tie-break order (earlier wins).
    point : np.ndarray
        ``(row, col)`` in pixels.
    coordinates_by_label : Mapping[int, np.ndarray] | None
        Pixel coordinates per label; ``np.argwhere(nucleus_instances == label)``
        for each label when ``None``.
    spatial_index : NucleusBoundaryIndex | None
        A prebuilt index to reuse; built from ``coordinates_by_label`` when
        ``None``.

    Returns
    -------
    int
        The label at ``point`` rounded to a pixel (Python ``round``, half to
        even) when that pixel is inside the map and nonzero; otherwise the
        label of the nearest nucleus pixel by Euclidean distance (every pixel
        of a nucleus is indexed, so the nearest pixel lies on its boundary).

    Raises
    ------
    ValueError
        As :meth:`NucleusBoundaryIndex.from_coordinates`, when no candidate
        label has a pixel.
    """
    height, width = nucleus_instances.shape
    row = int(round(float(point[0])))
    col = int(round(float(point[1])))
    if 0 <= row < height and 0 <= col < width and nucleus_instances[row, col] != 0:
        return int(nucleus_instances[row, col])
    if spatial_index is None:
        if coordinates_by_label is None:
            coordinates_by_label = {
                label: np.argwhere(nucleus_instances == label) for label in labels
            }
        spatial_index = NucleusBoundaryIndex.from_coordinates(
            labels,
            coordinates_by_label,
        )
    return spatial_index.nearest_label(point)
