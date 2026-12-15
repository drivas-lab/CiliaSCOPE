"""Numerical kernels behind CiliaSCOPE's measurements, editing and postprocessing.

Path geometry, B-spline and Whittaker-Henderson curve fits, curvature,
tangent, length and width estimators, circle fits, intensity profiles and
backgrounds, mask morphology and connected components, shape descriptors,
nucleus features and spatial statistics, parent assignment by proximity and
nucleus merges. Each function takes plain numpy arrays and Python scalars and
returns arrays, scalars or dicts; nothing here reads files or knows about
sample packages.

Physical units are carried by names. A quantity in pixels says ``px`` (or is
documented as pixel coordinates), one in micrometres says ``um``, and every
pixel-to-micrometre conversion goes through :mod:`ciliascope.numerics.units`
with a validated pixel size, so a per-pixel value is never read as a
per-micrometre one without a named conversion.

This package imports nothing else from :mod:`ciliascope`; every other layer
may import it. Submodules are imported directly; the package re-exports
nothing.
"""
