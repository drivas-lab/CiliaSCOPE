"""Whittaker-Henderson smoothing with split-half cross-validation, and the
curvature, tangent and length estimators built on it.

The smoother solves ``(W + lambda D^T D) z = W y`` by sparse LDL^T
(:mod:`~ciliascope.numerics.curvature.whittaker.smoother`); a deterministic
even/odd split-half cross-validation chooses lambda
(:mod:`~ciliascope.numerics.curvature.whittaker.lambda_selection`). The
curvature and tangent estimators refuse a path that is not uniformly
resampled (:mod:`~ciliascope.numerics.curvature.whittaker.uniform`).

Notes
-----
The choice of difference order 3 is justified in
:func:`~ciliascope.numerics.curvature.whittaker.curvature.curvature_whittaker`;
how lambda is selected, and what the selection does not do, in
:func:`~ciliascope.numerics.curvature.whittaker.lambda_selection.select_lambda_split_half_cv`.
"""
