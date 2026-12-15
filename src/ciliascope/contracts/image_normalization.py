"""Image-normalization scheme identity: the names a model artifact records.

A segmentation network must be fed the same input distribution at training
and at inference, so a trained conditioned-cilium artifact records which
normalization scheme produced its input tensors, and inference applies that
scheme rather than guessing one. The identifiers are contract data, so they
live here below the layer that holds the numpy transforms; the
implementations in :mod:`ciliascope.data.image_normalization` import them,
so the set of valid scheme names has one home.

* ``per_image_percentile`` (default) is per-channel and per-image: clip each
  channel to its own low/high percentiles and rescale to the unit interval.
  Removes per-image and per-microscope intensity scale, which is what a
  corpus spanning microscopes with batch effects needs.
* ``dataset_zscore``: per-channel standardization against statistics fitted
  once over the training set and stored with the model, for calibrated
  single-microscope intensity data.
* ``integer_dtype_max``: integer arrays scaled by their dtype maximum, floats
  passed through, so a model recorded under it is served on the
  distribution it trained on.
"""

from __future__ import annotations

# Versioned policy identifiers recorded on the trained artifact. The version
# suffix lets a scheme's algorithm evolve without silently reinterpreting an
# old artifact's recorded policy.
PER_IMAGE_PERCENTILE_SCHEME = "per_image_percentile_v1"
DATASET_ZSCORE_SCHEME = "dataset_zscore_v1"
INTEGER_DTYPE_MAX_SCHEME = "integer_dtype_max_else_identity_v1"

# Default per-image percentile bounds: the parameters the training-case
# bundle and the conditioned-cilium runner both use when given no
# normalization parameters, so training and inference cannot drift apart.
DEFAULT_PERCENTILE_PARAMS = {"low_percentile": 2.0, "high_percentile": 99.95}

# Unversioned scheme names and the versioned policy identifiers they map to;
# the name stays stable while the versioned id carries the algorithm
# revision.
PER_IMAGE_PERCENTILE_CONFIG_NAME = "per_image_percentile"
DATASET_ZSCORE_CONFIG_NAME = "dataset_zscore"
_SCHEME_ID_BY_CONFIG_NAME = {
    PER_IMAGE_PERCENTILE_CONFIG_NAME: PER_IMAGE_PERCENTILE_SCHEME,
    DATASET_ZSCORE_CONFIG_NAME: DATASET_ZSCORE_SCHEME,
}
CONFIG_SCHEME_NAMES = frozenset(_SCHEME_ID_BY_CONFIG_NAME)


def scheme_id_for_config_name(config_name: str) -> str:
    """Map a config scheme name to its versioned policy identifier."""

    try:
        return _SCHEME_ID_BY_CONFIG_NAME[config_name]
    except KeyError:
        raise ValueError(
            f"unknown normalization scheme {config_name!r}; expected one of "
            f"{sorted(CONFIG_SCHEME_NAMES)}"
        ) from None
