"""Parametric B-spline fitting and evaluation for open and closed 2-D curves.

:mod:`~ciliascope.numerics.bspline.fitpack` holds the primitives: open-uniform
knots, the Cox-de Boor basis, the fixed-knot least-squares solve by Givens
rotations (Dierckx's FITPACK ``fpgivs``/``fprota``/``fpback``) and spline
evaluation with analytic derivatives.
:mod:`~ciliascope.numerics.bspline.open_spline` fits an open parametric spline
to a path by searching the control count against a residual budget, and
:mod:`~ciliascope.numerics.bspline.periodic` fits a closed periodic cubic
spline to a contour.

Input paths follow the image convention: column 0 is the row (y)
coordinate, column 1 the column (x) coordinate, both in pixels. A fitted
spline carries the column component as ``coeffs_x`` and the row component
as ``coeffs_y``.
"""
