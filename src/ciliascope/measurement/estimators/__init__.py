"""Per-object measurement estimators.

Each estimator computes one quantity for one object from its mask, its
centerline and the image channels it reads. ``builtins`` holds the builders
included with CiliaSCOPE (curvature, tangent, length, width, mask shape,
within-mask and along-centerline intensity, tip/base designation and
orientation) and the table that registers each under its
``(quantity, estimator_id)`` pair with its output columns and parameter keys.
``centerline`` extracts a cilium centerline from its mask for the
``skeleton_path`` estimators, ``distribution_shape`` is the tiered
intensity-distribution family, and ``summary`` names the width and intensity
summaries one quantity at a time for the analytical tests. The numerics are
in :mod:`ciliascope.numerics`; these modules validate parameters and marshal
arrays.
"""
