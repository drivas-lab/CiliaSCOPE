"""Reject detections too short or too long to be a cilium, before parentage.

:func:`drop_cilia_outside_length_bounds` drops the instances whose length
falls outside a span and renumbers the survivors. :class:`CiliumLengthBounds`
is the span, set by whoever starts the run and defaulting to 0 to 10 µm (the
biology behind both defaults is in :mod:`ciliascope.contracts.cilium_detection_bounds`),
and :class:`CiliumLengthBoundsReport` is what one pass recorded, which travels
on the result (and, for a cascade, in its provenance) to the sample package
and from there to the per-field summary.

Notes
-----
Nothing else bounds the long end. The instance filter's shape rule rejects a
region only when it is *both* too short *and* too round (and is off in the
default filter), and its area floor only removes small regions, so a straight
debris fibre passes both: one 24.4 µm object, 0.73 µm in mean width, survived
a cohort run and entered the length distribution three times longer than
anything else on the same slides.

**The bound must run before the one-cilium-per-nucleus constraint, not
after.** The constraint keeps whichever claimant lies nearest a contested
nucleus and withdraws the rest. An out-of-range detection left in the contest
can win it, the real cilium beside it is withdrawn, and this filter then
deletes the winner, leaving a nucleus with no cilium despite having had a
good one. That case occurs in real data: one nucleus was contested by a
1.775 µm cilium and a 0.548 µm speckle, under a 1 µm floor. Removing
non-cilia first means the contest is only ever decided between real
candidates; the order holds for the ceiling and for whatever floor a person
sets.

The rule is applied as every cilium result leaves the inference harness, and
only through :mod:`ciliascope.inference.postprocess.cilium_detection_bounds`:
:func:`~ciliascope.inference.postprocess.cilium_detection_bounds.apply_cilium_length_bounds`
for a cascade, and
:func:`~ciliascope.inference.postprocess.cilium_detection_bounds.bound_cilium_labels`
for a single-stage cilium model with no cascade. A folder run, the plugin's
Find objects tab, and the command line all receive detections that have
already passed it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import (
    LENGTH_ESTIMATOR_RAW_CHORD,
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
    CiliumLengthBounds,
    CiliumLengthBoundsReport,
)
from ciliascope.data.label_dtype import smallest_unsigned_label_dtype
from ciliascope.data.labels import label_ids


def drop_cilia_outside_length_bounds(
    cilium_instances: np.ndarray,
    lengths_um: Mapping[int, float | None],
    *,
    minimum_length_um: float = MINIMUM_CILIUM_LENGTH_UM,
    maximum_length_um: float = MAXIMUM_CILIUM_LENGTH_UM,
    length_overestimate: float = 1.0,
) -> tuple[np.ndarray, dict[int, int], tuple[int, ...], tuple[int, ...]]:
    """Drop out-of-range instances and renumber the survivors.

    A length ``l`` is dropped as short when ``l < minimum_length_um`` and as
    long when ``l > maximum_length_um * length_overestimate``; both bounds
    always apply.

    Parameters
    ----------
    cilium_instances : np.ndarray
        Instance label image, 0 is background.
    lengths_um : Mapping[int, float | None]
        Measured centerline length in µm per cilium label. A label whose
        length is ``None`` or absent (the estimator could not produce one,
        typically a mask whose skeleton failed) is **kept**: an
        unmeasurable object is not evidence of an out-of-range object, and
        discarding the cases the estimator cannot handle would bias the
        surviving population toward whatever it handles well.
    minimum_length_um : float
        Floor in µm; may be zero, which keeps every detection however
        short.
    maximum_length_um : float
        Ceiling in µm; must exceed the floor. There is no unbounded
        ceiling, which would admit merged paths and debris fibres as long
        cilia. The defaults are the documented 0 to 10 µm span.
    length_overestimate : float
        The most the supplied lengths can exceed the true lengths they
        estimate, ``1.0`` for an unbiased estimate. Such an estimator never
        reads shorter than the truth, so the floor compares the value
        directly, while the ceiling is multiplied by the factor: a detection
        is dropped as too long only when even the least overstated reading
        of its length is past the ceiling. No object whose true length lies
        inside the span is dropped either way, to within the pixel step a
        skeleton can place an endpoint by.

    Returns
    -------
    filtered : np.ndarray
        When something was dropped, a new mask of the smallest unsigned
        dtype that holds the survivors, numbered ``1..n`` in ascending
        original order (the dense labelling every consumer of an instance
        mask assumes). When nothing was dropped, ``cilium_instances``
        itself, labels unchanged.
    id_map : dict[int, int]
        Original label to new label, survivors only; the identity when
        nothing was dropped.
    dropped_short, dropped_long : tuple[int, ...]
        Original labels removed at each bound, ascending. They are reported
        apart because they mean different things: a short drop is a
        spurious detection, a long drop is usually two real structures
        joined or a fibre that is not a cilium at all.

    Raises
    ------
    ValueError
        If a bound is ``None`` or not finite, the floor is negative, the
        ceiling does not exceed the floor, or ``length_overestimate`` is
        ``None``, not finite or below 1.
    """

    for name, bound in (
        ("minimum_length_um", minimum_length_um),
        ("maximum_length_um", maximum_length_um),
    ):
        if bound is None or not np.isfinite(bound):
            raise ValueError(f"{name} must be a finite value, got {bound!r}")
    if float(minimum_length_um) < 0:
        raise ValueError(
            f"minimum_length_um must be zero or more, got {minimum_length_um!r}"
        )
    if float(maximum_length_um) <= float(minimum_length_um):
        raise ValueError(
            "maximum_length_um must exceed minimum_length_um, got "
            f"maximum={maximum_length_um!r} minimum={minimum_length_um!r}"
        )
    if (
        length_overestimate is None
        or not np.isfinite(length_overestimate)
        or length_overestimate < 1.0
    ):
        raise ValueError(
            "length_overestimate must be a finite factor of at least 1, got "
            f"{length_overestimate!r}"
        )
    ceiling = float(maximum_length_um) * float(length_overestimate)

    instances = np.asarray(cilium_instances)
    labels = label_ids(instances)

    survivors: list[int] = []
    dropped_short: list[int] = []
    dropped_long: list[int] = []
    for label in labels:
        length = lengths_um.get(label)
        if length is None:
            survivors.append(label)
            continue
        value = float(length)
        if value < float(minimum_length_um):
            dropped_short.append(label)
        elif value > ceiling:
            dropped_long.append(label)
        else:
            survivors.append(label)

    if not dropped_short and not dropped_long:
        return instances, {label: label for label in labels}, (), ()

    id_map = {label: index for index, label in enumerate(survivors, start=1)}
    filtered = np.zeros(
        instances.shape,
        dtype=smallest_unsigned_label_dtype(len(survivors)),
    )
    for original, new in id_map.items():
        filtered[instances == original] = new
    return filtered, id_map, tuple(dropped_short), tuple(dropped_long)


__all__ = [
    "LENGTH_ESTIMATOR_RAW_CHORD",
    "MAXIMUM_CILIUM_LENGTH_UM",
    "MINIMUM_CILIUM_LENGTH_UM",
    "CiliumLengthBounds",
    "CiliumLengthBoundsReport",
    "drop_cilia_outside_length_bounds",
]
