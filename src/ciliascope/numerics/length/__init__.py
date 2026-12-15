"""Scalar length estimators: arclength in micrometres along a 2-D path.

Three estimators share one return contract, an arclength paired with the
endpoint chord of the same curve (:mod:`ciliascope.numerics.length.chord`):
the raw rasterized chord sum (:mod:`~ciliascope.numerics.length.raw`), the
Whittaker-Henderson smoothed chord sum, and the cubic B-spline arclength.
Path tortuosity lives in :mod:`~ciliascope.numerics.length.tortuosity`.
"""
