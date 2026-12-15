"""One disconnected-component policy for multi-component nucleus labels.

A nucleus instance is one connected blob; a label that is one large blob plus
a few stray pixels is an artifact of annotation or of the integer projection,
not several nuclei. The package reader, nucleus prediction post-processing and
the napari object-overlap overlay all apply this module, so they treat such a
label the same way.

The policy de-speckles, then splits. A component is a fragment, and is
dropped, when it is under :data:`FRAGMENT_FRACTION_OF_LARGEST` of the largest
component sharing its label; surviving components that still form more than
one blob are split into separate instances. Every drop is recorded with its
reason.

Notes
-----
The rule is relative, with no absolute size, because whether an object is big
enough to be a nucleus is a biological question that depends on the cell line
and is answered at measurement time by the measurement profile. An absolute
minimum here would delete a whole label whenever no component cleared it,
orphaning every cilium's parent link and failing the finalization gate on a
size constant chosen for one laboratory (in the lab corpus a 6 µm minimum
diameter did this to seven packages over nuclei of 5.4 to 5.8 µm). A relative
rule also cannot empty a label, since the largest component is never below a
fraction of itself, so no read deletes a nucleus or orphans a parent link.

The cost: a label made entirely of specks has nothing nucleus-sized to compare
against, so its largest speck survives and the split step makes one instance
per remaining speck. Removing those is measurement's job, which is why a
measurement profile that states no minimum nucleus size refuses to measure
rather than letting them into the ``percent_ciliated`` denominator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as ndimage_label

from ciliascope.data.labels import EIGHT_CONNECTIVITY
from ciliascope.instance_edit.normalize import (
    SplitRecord,
    _positive_label_regions,
    split_multicomponent_ids,
)

# A component this far below the largest one sharing its label is a fragment of
# it rather than an object beside it. Stray projection pixels are smaller than
# their blob by orders of magnitude, so 1% separates them without reaching any
# component a reader would call an object. As a fraction it needs no pixel size
# and holds at any magnification.
FRAGMENT_FRACTION_OF_LARGEST = 0.01

# The reason recorded for a dropped fragment; the only reason this module uses.
SPECK_TRIM = "speck_trim"

@dataclass(frozen=True)
class DroppedComponent:
    """One removed fragment: the label it shared, its area in pixels, and why.

    Attributes
    ----------
    label : int
        The label the fragment shared.
    area_px : int
        Fragment area in pixels.
    reason : str
        Why it was dropped; defaults to :data:`SPECK_TRIM` so a record
        omitting the field still reads correctly.
    """

    label: int
    area_px: int
    reason: str = SPECK_TRIM


@dataclass(frozen=True)
class NucleusComponentPolicyResult:
    """Result of applying the policy to a nucleus instance mask.

    Attributes
    ----------
    mask : numpy.ndarray
        The de-speckled, split instance mask.
    dropped : tuple of DroppedComponent
        Every removed fragment.
    splits : tuple of SplitRecord
        Every label split into separate instances.
    """

    mask: np.ndarray
    dropped: tuple[DroppedComponent, ...]
    splits: tuple[SplitRecord, ...]


def apply_nucleus_component_policy(mask: np.ndarray) -> NucleusComponentPolicyResult:
    """De-speckle then split a nucleus instance mask under the shared policy.

    Takes no pixel size: the fragment test is a ratio between components of the
    same label, so it needs no physical calibration and no threshold a caller
    could set differently.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D nucleus instance label mask.

    Returns
    -------
    NucleusComponentPolicyResult

    Raises
    ------
    ValueError
        If ``mask`` is not 2-D.

    Notes
    -----
    Components are 8-connected. A component whose area is strictly below
    ``FRAGMENT_FRACTION_OF_LARGEST`` times the largest component of its
    label is dropped; the comparison is strict, so the largest component
    never falls under the bar against itself and the label is never emptied.
    """

    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape!r}")

    cleaned: np.ndarray | None = None
    dropped: list[DroppedComponent] = []
    for label, region_slice in _positive_label_regions(arr):
        region = arr[region_slice]
        components, count = ndimage_label(
            region == label,
            structure=EIGHT_CONNECTIVITY,
        )
        if int(count) <= 1:
            # One component is the whole object; there is nothing beside it to
            # be a fragment of it.
            continue
        counts = np.bincount(components.ravel(), minlength=int(count) + 1)
        sizes = [
            (component_index, int(counts[component_index]))
            for component_index in range(1, int(count) + 1)
        ]
        largest_area = max(area for _index, area in sizes)
        fragment_bar = FRAGMENT_FRACTION_OF_LARGEST * largest_area

        for component_index, area in sizes:
            # Strictly below, so the largest component never falls under the bar
            # against itself and the label is never emptied.
            if area < fragment_bar:
                if cleaned is None:
                    cleaned = arr.copy()
                cleaned_region = cleaned[region_slice]
                cleaned_region[components == component_index] = 0
                dropped.append(DroppedComponent(label=int(label), area_px=int(area)))

    split_mask, splits = split_multicomponent_ids(arr if cleaned is None else cleaned)
    return NucleusComponentPolicyResult(
        mask=split_mask,
        dropped=tuple(dropped),
        splits=tuple(splits),
    )
