"""Distribution-shape measurement family.

The family describes the per-cilium 1-D intensity profile through a
collection of scalar columns (variability, spatial distribution,
background-referenced enrichment, direction-dependent moments). Four
tier estimators register under the ``distribution_shape`` quantity that
:mod:`ciliascope.contracts.measurement_profile` declares. The profile
selects the tier: ``execute_measurements`` dispatches by the estimator id in
the measurement profile and reports missing inputs for that declared tier
rather than falling back to a different tier.
"""
