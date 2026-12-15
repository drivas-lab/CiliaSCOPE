"""Folders of fields: plan a delivery, predict it, measure it, and record the run.

- :mod:`~ciliascope.batch.field_plan` turns folders of images into one planned
  job per field, with its channels and pixel size.
- :mod:`~ciliascope.batch.model_pairing` resolves the cilium and nucleus models
  a run uses.
- :mod:`~ciliascope.batch.predict` predicts fields and writes them as sample
  packages, one field or a whole folder (the first pass of a reviewed run).
- :mod:`~ciliascope.batch.measure` measures packages, one field or a whole
  folder (the second pass).
- :mod:`~ciliascope.batch.straight_through` predicts, packages and measures
  every field in one pass.
- :mod:`~ciliascope.batch.records` reads and writes the run and field records
  all of these keep, and concatenates per-field tables; the on-disk layout
  itself is :mod:`ciliascope.io.folder_run_layout`.
- :mod:`~ciliascope.batch.run_stop` turns a run that stops part way into one
  plain sentence and the record of what was done.
- :mod:`~ciliascope.batch.object_scope` and
  :mod:`~ciliascope.batch.partial_package` decide which object types of a
  saved image to find again and replace only those.
- :mod:`~ciliascope.batch.channel_stain_naming` turns stains named by channel
  into a run's stain corrections.
- :mod:`~ciliascope.batch.progress` carries per-field progress events.
"""
