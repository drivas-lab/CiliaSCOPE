"""Where a stored image channel clipped, read from the pile-up at its top.

A pixel brighter than the largest value the acquisition could record is
written at that value, so a channel that clipped holds far more pixels at
its brightest value than at the values just below it. A channel that did not
clip has a tail that thins out towards its brightest value instead.

The value a channel clips at cannot be taken from its bit depth. A 12-bit
camera's counts are commonly written into a 16-bit file, an export can scale
12-bit counts by 16 so they clip at 65504 rather than 65535, and some 8-bit
exports clip at 254 rather than 255. The file's own statement of its depth
names the container in each case, not the clip. Reading the pile-up finds
the clip wherever it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

CLIP_REFERENCE_VALUE_COUNT = 6
"""How many distinct values below the brightest set the expected count there.

The median of their counts is the count a thinning tail would put at the
brightest value, or more, since a tail falls towards its end. Six values
reach past one-off gaps in a stepped tail (a channel scaled by 16 stores
only every sixteenth count) without reaching down into the body of the
histogram.
"""

CLIP_TEST_ALPHA = 1e-3
"""Upper-tail probability below which the brightest value's count is a clip.

The brightest value is called a clip when a Poisson count with the expected
rate would reach its count less often than this. Over 4,045 raw channel
planes of the lab's fields, moving the threshold from 1e-3 to 1e-12 changes
the set called clipped by 4% (2,231 to 2,138 planes). The planes between the
two are plateaus, mostly of six to fifteen pixels, at 254, 4095, 65504 or
65535 over a tail holding one to a few pixels per value, which are clips; at
1e-3 no plane is called clipped at a value other than those and 255. The
looser threshold is taken because the two errors are not alike: a false call
marks only the few pixels at the brightest value as saturated, while a missed
clip reports a clipped cilium's total and mean as true values.
"""


@dataclass(frozen=True)
class ChannelClipping:
    """Whether one stored channel of one field clipped, and at what value.

    Attributes
    ----------
    level_au : float or None
        The value the channel clips at, in the image's own units, when its
        brightest value holds a pile-up; ``None`` when the tail thins out to
        its brightest value, so no pixel is known to have clipped.
    brightest_count : int
        Number of pixels at the brightest value.
    expected_count : float
        Median count of the :data:`CLIP_REFERENCE_VALUE_COUNT` distinct
        values below the brightest.
    """

    level_au: float | None
    brightest_count: int
    expected_count: float


def _top_value_counts(array: np.ndarray, how_many: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``how_many`` largest distinct values of ``array`` and their counts, largest first."""

    if np.issubdtype(array.dtype, np.integer):
        low = int(array.min())
        span = int(array.max()) - low
        # A histogram over the integer range is linear in the pixel count and
        # gives the same counts as sorting; it is used while the range is no
        # wider than a 16-bit channel's with room to spare.
        if span <= 1 << 20:
            counts = np.bincount(array.ravel().astype(np.int64) - low, minlength=span + 1)
            present = np.flatnonzero(counts)[::-1][:how_many]
            return present + low, counts[present]
    values, counts = np.unique(array, return_counts=True)
    return values[::-1][:how_many], counts[::-1][:how_many]


def detect_channel_clipping(channel) -> ChannelClipping | None:
    """Whether ``channel`` clipped, judged from the counts at its top, or ``None``.

    The brightest value's pixel count ``n`` is compared with the expected
    count ``m``, the median count of the :data:`CLIP_REFERENCE_VALUE_COUNT`
    distinct values below it. The channel clipped at its brightest value when
    the upper-tail probability of a Poisson count with mean ``m``,
    ``P(X >= n)``, is below :data:`CLIP_TEST_ALPHA`.

    Parameters
    ----------
    channel
        Array of one stored channel's pixel values, of any numeric dtype and
        shape.

    Returns
    -------
    ChannelClipping or None
        The verdict, or ``None`` when the channel holds fewer than
        ``CLIP_REFERENCE_VALUE_COUNT + 1`` distinct values, which leaves no
        tail to compare the brightest value against.

    Raises
    ------
    ValueError
        For an empty channel or one holding a value that is not finite.

    Notes
    -----
    Values are compared exactly, whatever the channel's type: a clip writes
    one value, so it piles up in floating-point channels and in channels that
    hold negative values as it does in counts.
    """

    array = np.asarray(channel)
    if array.size == 0:
        raise ValueError("channel has no pixels")
    if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array)):
        raise ValueError("channel holds a value that is not finite")
    values, counts = _top_value_counts(array, CLIP_REFERENCE_VALUE_COUNT + 1)
    if values.size < CLIP_REFERENCE_VALUE_COUNT + 1:
        return None
    brightest_count = int(counts[0])
    expected_count = float(np.median(counts[1:]))
    # sf(n - 1) is P(X >= n) for a discrete count.
    upper_tail = float(poisson.sf(brightest_count - 1, expected_count))
    clipped = upper_tail < CLIP_TEST_ALPHA
    return ChannelClipping(
        level_au=float(values[0].item()) if clipped else None,
        brightest_count=brightest_count,
        expected_count=expected_count,
    )


@dataclass(frozen=True)
class ChannelClippingShare:
    """How much of one stored channel of one field sits at its clip value.

    Attributes
    ----------
    clipping : ChannelClipping or None
        :func:`detect_channel_clipping`'s verdict on the channel, ``None``
        when the channel held too few distinct values to be judged.
    pixel_count : int
        Number of pixels in the channel.
    """

    clipping: ChannelClipping | None
    pixel_count: int

    @property
    def level_au(self) -> float | None:
        """The value the channel clips at; ``None`` when it did not clip or was not judged."""

        return None if self.clipping is None else self.clipping.level_au

    @property
    def clipped_pixel_count(self) -> int | None:
        """Pixels at the clip value: zero when the channel did not clip, ``None`` when not judged."""

        if self.clipping is None:
            return None
        if self.clipping.level_au is None:
            return 0
        # The clip value is the channel's brightest value, so the pixels at
        # it are the brightest value's count.
        return self.clipping.brightest_count

    @property
    def clipped_pixel_fraction(self) -> float | None:
        """The share of the channel's pixels at the clip value, in ``[0, 1]``.

        Zero when the channel did not clip, ``None`` when it could not be
        judged.
        """

        count = self.clipped_pixel_count
        return None if count is None else count / self.pixel_count


def channel_clipping_share(channel) -> ChannelClippingShare:
    """Whether ``channel`` clipped and what share of its pixels sit at the clip value.

    Parameters
    ----------
    channel
        Array of one stored channel's pixel values.

    Returns
    -------
    ChannelClippingShare
        :func:`detect_channel_clipping`'s verdict with the channel's pixel
        count; when the channel clipped, the share is the brightest value's
        pixel count over all the channel's pixels.

    Raises
    ------
    ValueError
        As :func:`detect_channel_clipping`.
    """

    array = np.asarray(channel)
    return ChannelClippingShare(clipping=detect_channel_clipping(array), pixel_count=int(array.size))
