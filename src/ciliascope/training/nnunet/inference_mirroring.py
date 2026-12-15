"""The spatial axes a trained cilium checkpoint is mirrored over at prediction.

Every whole-image forward of a cilium checkpoint resolves its axes here: the
cilium runner's predictor
(:class:`~ciliascope.inference.runners.nnunet_cilium_runner.NnUnetPredictorSession`,
which sets them on nnU-Net's predictor, so nnU-Net's own
sliding window and CiliaSCOPE's multi-head tiler mirror alike), held-out
scoring, endpoint records, and teacher-logit precompute. The rule is in
:func:`resolve_inference_mirror_axes`.
"""

from __future__ import annotations

from collections.abc import Sequence

#: Both in-plane axes of a 2D field (0 = rows, 1 = columns).
DIHEDRAL_MIRROR_AXES_2D: tuple[int, int] = (0, 1)


def resolve_inference_mirror_axes(
    declared_axes: Sequence[int] | None,
    *,
    trainer_class: type | None,
    spatial_dims: int,
) -> tuple[int, ...]:
    """The axes a checkpoint is mirrored over: its declaration, else its training's.

    Parameters
    ----------
    declared_axes : Sequence[int] | None
        The checkpoint's ``inference_allowed_mirroring_axes``.
    trainer_class : type | None
        The class that trained the checkpoint; its
        ``trains_on_dihedral_group`` attribute is read, false when absent.
    spatial_dims : int
        Number of spatial dimensions of the configuration's patch.

    Returns
    -------
    tuple[int, ...]
        ``declared_axes`` as integers when it is not ``None``;
        :data:`DIHEDRAL_MIRROR_AXES_2D` when it is ``None``, ``spatial_dims`` is
        2 and the trainer trains on the dihedral group; otherwise the empty
        tuple, meaning no mirroring.

    Notes
    -----
    nnU-Net's predictor averages the logits of the plain view and of every flip
    over the checkpoint's ``inference_allowed_mirroring_axes``, and mirrors not
    at all when that field is ``None``. nnU-Net's own trainers set the field
    from the augmentation they train with, in
    ``configure_rotation_dummyDA_mirroring_and_inital_patch_size``.

    CiliaSCOPE's dihedral trainers (the multi-head auxiliary trainer and the
    segmentation-only restricted-augmentation control) build their own
    dataloaders and train every patch under a random element of the dihedral
    group D4, which includes both flips, so a flipped view is input the model
    was trained on. These trainers declare ``(0, 1)`` themselves; a checkpoint
    of one of them that carries ``None`` (one whose trainer did not call that
    nnU-Net routine and declared nothing) is read over both 2D axes, the views
    it was trained and scored on.
    """

    if declared_axes is not None:
        return tuple(int(axis) for axis in declared_axes)
    if int(spatial_dims) == 2 and bool(getattr(trainer_class, "trains_on_dihedral_group", False)):
        return DIHEDRAL_MIRROR_AXES_2D
    return ()


def resolve_trainer_mirror_axes(trainer) -> tuple[int, ...]:
    """The axes for a loaded nnU-Net trainer, from its checkpoint field and class.

    Parameters
    ----------
    trainer
        A loaded nnU-Net trainer; its ``inference_allowed_mirroring_axes``,
        class and ``configuration_manager.patch_size`` are read.

    Returns
    -------
    tuple[int, ...]
        The axes :func:`resolve_inference_mirror_axes` gives; empty for no
        mirroring.
    """

    return resolve_inference_mirror_axes(
        trainer.inference_allowed_mirroring_axes,
        trainer_class=type(trainer),
        spatial_dims=len(trainer.configuration_manager.patch_size),
    )


def trainer_forward_settings(trainer) -> dict[str, tuple[int, ...]]:
    """The tile size and mirroring axes a loaded trainer's whole-image forward uses.

    Parameters
    ----------
    trainer
        A loaded nnU-Net trainer.

    Returns
    -------
    dict[str, tuple[int, ...]]
        ``tile_size``: the last two entries of the plan's patch size, as
        nnU-Net's predictor tiles; ``mirror_axes``: the axes of
        :func:`resolve_trainer_mirror_axes`. Passed as keyword arguments to
        :func:`~ciliascope.training.nnunet.aux_heads_scoring.score_multihead_whole_image`
        and its relatives.
    """

    patch_size = tuple(int(v) for v in trainer.configuration_manager.patch_size)
    return {"tile_size": patch_size[-2:], "mirror_axes": resolve_trainer_mirror_axes(trainer)}


def resolve_predictor_mirror_axes(predictor) -> None:
    """Set an initialized nnU-Net predictor's mirroring axes to the resolved axes.

    Overwrites ``predictor.allowed_mirroring_axes`` in place.

    Parameters
    ----------
    predictor
        An initialized ``nnUNetPredictor``; its ``allowed_mirroring_axes``,
        ``trainer_name`` and ``configuration_manager.patch_size`` are read.

    Notes
    -----
    Declared axes are kept (as integers). Undeclared axes (``None``) are
    resolved by :func:`resolve_inference_mirror_axes` from the trainer class
    found by name. nnU-Net reads ``predictor.allowed_mirroring_axes`` and treats
    ``None`` as no mirroring, so an empty result, declared or resolved, is
    stored as ``None``.
    """

    declared = predictor.allowed_mirroring_axes
    if declared is not None:
        predictor.allowed_mirroring_axes = tuple(int(axis) for axis in declared) or None
        return
    from ciliascope.training.nnunet.trainer_discovery import find_trainer_class

    axes = resolve_inference_mirror_axes(
        None,
        trainer_class=find_trainer_class(predictor.trainer_name),
        spatial_dims=len(predictor.configuration_manager.patch_size),
    )
    predictor.allowed_mirroring_axes = axes or None


def predictor_mirror_axes(predictor) -> tuple[int, ...]:
    """The axes nnU-Net's predictor mirrors over, by nnU-Net's own rule.

    Parameters
    ----------
    predictor
        An ``nnUNetPredictor``; ``use_mirroring`` (true when absent) and
        ``allowed_mirroring_axes`` (``None`` when absent) are read.

    Returns
    -------
    tuple[int, ...]
        Empty when mirroring is switched off or ``allowed_mirroring_axes`` is
        ``None``, as in ``nnUNetPredictor._internal_maybe_mirror_and_predict``;
        otherwise the allowed axes as integers.
    """

    if not bool(getattr(predictor, "use_mirroring", True)):
        return ()
    axes = getattr(predictor, "allowed_mirroring_axes", None)
    if axes is None:
        return ()
    return tuple(int(axis) for axis in axes)
