==================================
CiliaSCOPE capabilities document
==================================

Other software can drive CiliaSCOPE from the command line, for example an
image-analysis plugin that hands it images and reads the results back. Such a
program runs ``ciliascope capabilities`` once at startup and reads the single
YAML document it prints on standard output to decide what it can offer before
it attempts anything. The command takes no options.

The document carries no version number of its own, and the command line has no
version handshake: a program checks for the keys it needs. Every key listed
below is always present; ``CAPABILITY_FIELDS`` in ``ciliascope.cli.capabilities``
names the same set, and the test suite fails if the two drift apart.


What the document reports
=========================

Software and sample packages

- ``engine_version``: the installed CiliaSCOPE version.
- ``package_schema_versions`` and ``current_package_schema_version``: the
  sample-package schema versions this install reads, and the one it writes.
- ``legacy_untagged_packages_readable``: whether packages written before
  schema versions were recorded can still be opened.

Models and prediction

- ``inference_output_sinks``: where ``ciliascope infer`` can write a
  prediction: the mask, and the predicted base points of a model whose
  pack lists a supervised base head.
- ``available_model_profiles`` and ``available_model_profiles_error``: the
  nucleus and cilium model profiles this install discovered, each with its
  ``profile_id``, runner, status, intended use, a ``runnable`` flag, and the
  ``unavailable_reasons`` when that flag is false, plus the reason when
  discovery failed or was partial. Every installed cilium profile is listed,
  including an annotation-assist model that the Run tab hides once a real
  model is installed.

  ``ciliascope infer`` runs one cilium profile from this list. Name it with
  ``--profile-id <profile_id>``. With no profile named, the default is the one
  promoted profile (status ``methods_paper_default``, else ``paper_candidate``);
  failing that, the only installed profile; annotation-assist models are set
  aside once a real model is installed. When no default results (nothing
  installed, or several equally ranked) the verb refuses and lists the
  installed profile ids.
  A profile that runs the conditioned cascade needs a paired nucleus model and
  is run with ``ciliascope batch``, not ``infer``.
- ``active_model_release``: the installed model release currently set as
  active, or why there is none.

Measurement

- ``measure_profiles`` and ``measure_profiles_available``: the registered
  measurement-profile presets, and whether there is at least one.
- ``measure_centerline_extractors``: the methods that can trace a cilium's
  center line from its mask (currently a medial-axis method and a
  skeletonization method).

Annotation vocabularies

- ``mask_schemas``: the kinds of objects a mask can label.
- ``companion_roles``: the additional masks and layers a sample package can
  carry beside its primary mask.
- ``basal_body_statuses``, ``parent_link_assignment_sources``, and
  ``parent_link_scopes``: the values annotation records and the
  ``ciliascope link`` command accept.

This machine

- ``device``: the compute device CiliaSCOPE would use.
- ``optional_dependency_groups``: reports module availability for ``napari``,
  ``nucleus-cellpose-sam``, ``annotator`` and ``dev``. The base installation
  includes nnU-Net for cilium training. Nucleus fine-tuning also needs
  Cellpose-SAM, included in ``annotator`` and ``nucleus-cellpose-sam``.
