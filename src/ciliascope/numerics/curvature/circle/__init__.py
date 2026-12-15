"""Circle fitting estimators for osculating-circle curvature.

The AMLE (Adjusted Maximum Likelihood Estimator) circle fit of Al-Sharadqah
2014 (EJS 8:2741-2778) in three stages:

1. Taubin algebraic fit (:mod:`~ciliascope.numerics.curvature.circle.taubin`):
   a non-iterative initialiser that solves a 3x3 eigenvalue problem
   (reduced from 4x4 by eliminating the constant term). Provides a
   moderate-bias, low-variance starting point for the MLE solver.
2. Geometric MLE by Levenberg-Marquardt
   (:mod:`~ciliascope.numerics.curvature.circle.geometric_mle`): iteratively
   minimises the geometric distance ``G(a, b, R) = sum_i (r_i - R)^2`` where
   ``r_i = sqrt((x_i - a)^2 + (y_i - b)^2)``, starting from the Taubin fit.
3. AMLE correction (:mod:`~ciliascope.numerics.curvature.circle.amle`): a
   closed-form bias adjustment (Eq. 4.1 of the paper) that cancels the
   O(sigma^2) essential bias of the MLE, yielding unbiased centre and radius
   estimates to O(sigma^4).

All internal arithmetic is in pixel coordinates; curvature leaves in 1/um.
The three stages are compiled with numba: a sliding-window curvature profile
runs one complete fit per path point.
"""
