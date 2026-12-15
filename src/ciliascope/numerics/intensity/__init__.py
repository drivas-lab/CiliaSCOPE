"""Intensity measurements along a centerline, inside a mask and around it.

- :mod:`.profile` places sample points one pixel of arc length apart along a
  centerline and averages the image over a disk aperture at each point.
- :mod:`.profile_stats` reduces one profile and its path to the per-cilium
  descriptors (mean, line integral, CV, peaks, KS distance, roughness,
  moments, skewness, spread, over-background ratios).
- :mod:`.base_to_tip` compares arclength-weighted means over the base and tip
  windows of a profile.
- :mod:`.end_enrichment` sets each end window of a profile against the
  shaft between them.
- :mod:`.within_mask` reduces the foreground pixels of a mask in one channel.
- :mod:`.background` samples a per-cilium local background as the median of
  an annulus around the cilium mask.
- :mod:`.local_background` grows each cilium mask, takes a background ring
  around it, and reports intensities with that background subtracted.
- :mod:`.saturation` finds where a stored channel clipped.
- :mod:`.basal_body` suggests one basal-body point per cilium from a
  centrosome-marker channel.

Notes
-----
Sums are accumulated left to right, as the definitions are written, never
pairwise: ``np.sum`` and the 3.12+ builtin ``sum`` (compensated) round
differently, and several descriptors are compared bit for bit against their
closed forms in the tests.
"""
