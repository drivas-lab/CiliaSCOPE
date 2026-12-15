"""Label-image primitives shared by every layer that reads an instance mask.

A label image stores one integer per pixel: 0 is background and each nonzero
value is one object. Two facts about such an image are used everywhere, and
both are fixed here so that a package reader, a measurement, a benchmark and
an editing tool agree on them.

Which objects the image contains is the set of its nonzero values; that set
depends only on the array, not on where the array came from.

Which pixels form one object is decided by 8-connectivity: two foreground
pixels touching along an edge or at a corner belong to the same component.
Cilia are thin (about two pixels) and often diagonal, so 4-connectivity would
cut a single diagonal cilium into several pieces at every step of its
staircase. The same 3x3 neighbourhood is the structuring element for the
morphology that must agree with that rule (a boundary pixel is a foreground
pixel with a background pixel anywhere in its 3x3 neighbourhood).

This module imports only numpy, so the contract layer may use it.
"""

from __future__ import annotations

import numpy as np

EIGHT_CONNECTIVITY = np.ones((3, 3), dtype=bool)
"""The 3x3 structuring element under which diagonal neighbours are connected."""
EIGHT_CONNECTIVITY.setflags(write=False)


def label_ids(mask: np.ndarray) -> tuple[int, ...]:
    """The nonzero label values present in ``mask``, ascending, as Python integers.

    Parameters
    ----------
    mask : numpy.ndarray
        Label image.

    Returns
    -------
    tuple of int
    """

    return tuple(int(label) for label in np.unique(mask) if int(label) != 0)


def foreground_labels(mask: np.ndarray) -> frozenset[int]:
    """The nonzero label values present in ``mask``, for membership and set algebra.

    Parameters
    ----------
    mask : numpy.ndarray
        Label image.

    Returns
    -------
    frozenset of int
    """

    return frozenset(label_ids(mask))
