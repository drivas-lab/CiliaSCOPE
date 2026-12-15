"""Centerline Dice (clDice) topology agreement between two binary masks."""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize


def cl_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute centerline Dice for binary masks.

    Parameters
    ----------
    pred : np.ndarray
        Predicted foreground where values exceed zero.
    target : np.ndarray
        Reference foreground where values exceed zero.

    Returns
    -------
    float
        Harmonic mean of topology precision and sensitivity.

    Notes
    -----
    Two empty masks score 1.0 and a single empty mask scores 0.0. With
    skimage.morphology.skeletonize, tprec is the fraction of the predicted skeleton
    inside the reference mask and tsens the reverse fraction. An empty skeleton gives
    a fraction of zero. The score is 2.0 * tprec * tsens / (tprec + tsens), or zero
    when the denominator vanishes.

    References
    ----------
    cite-id: shit-2021-cldice
    Implements the clDice metric from Shit et al. 2021 (CVPR):
    "clDice -- A Novel Topology-Preserving Loss Function for
    Tubular Structure Segmentation."
    """
    pred = pred > 0
    target = target > 0
    if pred.sum() == 0 and target.sum() == 0:
        return 1.0
    if pred.sum() == 0 or target.sum() == 0:
        return 0.0

    skel_pred = skeletonize(pred)
    skel_target = skeletonize(target)

    tprec_denom = skel_pred.sum()
    tsens_denom = skel_target.sum()
    tprec = ((skel_pred & target).sum() / tprec_denom) if tprec_denom > 0 else 0.0
    tsens = ((skel_target & pred).sum() / tsens_denom) if tsens_denom > 0 else 0.0
    if tprec + tsens == 0:
        return 0.0
    return float((2.0 * tprec * tsens) / (tprec + tsens))
