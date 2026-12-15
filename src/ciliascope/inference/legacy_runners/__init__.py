"""The nucleus-conditioned cilium cascade, run as a comparison to the nnU-Net cilium model.

The ``conditioned_cilium_*`` modules run a multi-head cilium network
conditioned on a nucleus mask as a nucleus-then-cilium cascade, registered
with the inference registry under the stable runner id
``conditioned-cilium-twohead``. ``architectures`` holds the network
definition. ``conditioned_cilium_spec`` registers the runner without
importing torch; ``conditioned_cilium_runner`` holds the torch-backed
implementation. The cascade's result record,
:mod:`ciliascope.inference.conditioned_cascade_result`, lives outside this
package because batch processing and the runtime read it.

The cilium model is the nnU-Net runner in :mod:`ciliascope.inference.runners`.
The cascade is kept runnable so that the models trained with it can be run
as comparisons against the nnU-Net model; ``ciliascope train`` does not
train the cascade.
"""
