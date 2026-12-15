"""Training-target masks derived from canonical sample packages.

A target comes from finalized annotation truth, or from one of the approved
deterministic training-target views of it
(:data:`ALLOWED_DERIVED_TRAINING_TARGETS`); any other derived package is
refused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ciliascope.finalization import validate_frozen_finalized_sample_package

if TYPE_CHECKING:
    from ciliascope.contracts.sample_payload import SamplePayload

CILIUM_INSTANCE_MASK_SCHEMA = "cilium-instance"
CILIUM_BINARY_TARGET_CLASSES = ("background", "cilium")
ALLOWED_DERIVED_TRAINING_TARGETS = frozenset(
    {
        ("cilium-semantic-binary", "cilium-instance-to-cilium-semantic-binary"),
        (
            "nucleus-semantic-binary",
            "nucleus-objects-to-nucleus-semantic-binary-v1",
        ),
        (
            "nucleus-semantic-binary",
            "nucleus-companion-mask-to-nucleus-semantic-binary-v1",
        ),
    }
)


def semantic_class_index_training_mask(
    payload: SamplePayload,
    *,
    target_classes: tuple[str, ...],
    method_id: str,
    sample_id: str,
) -> np.ndarray:
    """Verify provenance and return class indices, binarizing cilium instances for the
    background/cilium target. Derived targets must be allowed and trace to a verified
    finalized source. Direct packages need digest and finalization checks without
    retracing centerlines.
    """
    _require_supervised_training_target_source(
        payload,
        method_id=method_id,
        sample_id=sample_id,
    )
    mask = np.asarray(payload.mask)
    if payload.package.mask_schema == CILIUM_INSTANCE_MASK_SCHEMA:
        if target_classes != CILIUM_BINARY_TARGET_CLASSES:
            return mask
        return cilium_binary_training_mask(
            payload,
            method_id=method_id,
            sample_id=sample_id,
        )
    return mask


def _require_supervised_training_target_source(
    payload: SamplePayload,
    *,
    method_id: str,
    sample_id: str,
) -> None:
    package = payload.package
    if package.derived_from_sample_id is None:
        if package.root_dir is None:
            raise ValueError(
                f"sample {sample_id!r} has no package root for finalized "
                f"training validation in method {method_id!r}"
            )
        # The annotated mask itself is the target, so no centre line is needed.
        validate_frozen_finalized_sample_package(package.root_dir)
    if package.derived_from_sample_id is None:
        return
    allowed_key = (package.mask_schema, package.derivation_id)
    if allowed_key in ALLOWED_DERIVED_TRAINING_TARGETS:
        _require_approved_derived_target_finalized_source(
            payload,
            method_id=method_id,
            sample_id=sample_id,
        )
        return
    raise ValueError(
        f"sample {sample_id!r} is a derived package produced by "
        f"{package.derivation_id!r}; method {method_id!r} requires canonical "
        "annotation truth or an approved deterministic training-target view"
    )


def _require_approved_derived_target_finalized_source(
    payload: SamplePayload,
    *,
    method_id: str,
    sample_id: str,
) -> None:
    from ciliascope.datasets.target_views import validate_derived_source_finalization_block

    package = payload.package
    if package.root_dir is None:
        raise ValueError(
            f"sample {sample_id!r} has no package root for derived-source "
            f"finalization validation in method {method_id!r}"
        )
    assert package.derived_from_sample_id is not None
    assert package.derived_from_sample_fingerprint is not None
    assert package.derivation_id is not None
    try:
        validate_derived_source_finalization_block(
            package.root_dir,
            expected_source_sample_id=package.derived_from_sample_id,
            expected_source_package_fingerprint=package.derived_from_sample_fingerprint,
            expected_derivation_id=package.derivation_id,
        )
    except Exception as exc:
        raise ValueError(
            f"sample {sample_id!r} approved derived target lacks verified "
            f"finalized source provenance for method {method_id!r}: {exc}"
        ) from exc


def cilium_binary_training_mask(
    payload: SamplePayload,
    *,
    method_id: str,
    sample_id: str,
) -> np.ndarray:
    """Binarize the cilium-instance mask for supervised training.

    Parameters
    ----------
    payload : SamplePayload
        The loaded sample package.
    method_id, sample_id : str
        Accepted so callers can pass the same error context as to the other
        target functions; not read.

    Returns
    -------
    np.ndarray
        Mask of the stored mask's shape and dtype, 1 on cilium and 0
        elsewhere. With no stored cilium objects it is ``mask > 0``;
        otherwise it is the union of
        :func:`ciliascope.data.cilium_object_projection.effective_cilium_masks`,
        the explicit per-cilium object masks together with the primary-mask
        pixels of every label that has no object record. Stored
        ``cilium_polylines`` are not consulted.

    Raises
    ------
    ValueError
        From ``effective_cilium_masks`` when the primary mask is not 2-D; it
        also rejects a package with a stored cilium object that is not
        accepted.
    """

    del method_id, sample_id  # accepted for caller-side error context
    mask = np.asarray(payload.mask)
    if not payload.package.cilium_objects:
        return (mask > 0).astype(mask.dtype, copy=False)
    from ciliascope.data.cilium_object_projection import effective_cilium_masks

    union = np.zeros(mask.shape, dtype=bool)
    for cilium_mask in effective_cilium_masks(payload).values():
        union |= cilium_mask
    return union.astype(mask.dtype, copy=False)
