"""Model inference: the models that predict cilium and nucleus masks from images.

- :mod:`~ciliascope.inference.registry` names the runners that come with the
  package, so the runner registries can find them without the caller importing
  each module.
- :mod:`ciliascope.inference.runners` holds the built-in segmentation runners
  (Cellpose-SAM, watershed, the nnU-Net cilium model and its prediction worker)
  and the nucleus runner registry.
- :mod:`ciliascope.inference.profiles` holds the model-profile store that
  discovers installed and released models, their artifact validators, and the
  identity recorded for every mask a model produced.
- :mod:`ciliascope.inference.postprocess` holds what is applied to a runner's
  masks: the cilium detection and length bounds, instance splitting and merge
  rules, nucleus clean-up, basal-body suggestion, and click-add refinement.
- :mod:`ciliascope.inference.legacy_runners` holds the nucleus-conditioned
  cilium cascade and the U-Net networks it is built on. It is runnable so
  the models trained with it can be run as comparisons against the nnU-Net
  cilium model; nothing in the package trains it.
- :mod:`~ciliascope.inference.conditioned_cascade_result` parses the
  conditioned cascade's sidecar into the record that batch processing and the
  runtime read.

Running any runner in a supervised child process is the job of
:mod:`ciliascope.runtime`.
"""
