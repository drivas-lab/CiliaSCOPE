"""Auxiliary-head targets for the fold's held-out images, scored from raw.

The export writes the fold's held-out images beside the training set under
nnU-Net's own test-set layout (``imagesTs``, ``labelsTs``, and the ``auxTs``
sidecars); at scoring time each one is preprocessed exactly as inference
preprocesses a new image, its instance masks and base coordinates are moved
onto that grid, and the head targets are re-derived at identity
(:func:`held_out_aux_items`). The preprocessing step is passed in, so this
module never imports nnU-Net.

Notes
-----
nnU-Net's own "validation" fold is the checkpoint-selection set: images drawn
from the training slides that the gradient never sees but that checkpoint
selection consumes. The fold's held-out images are never exported into the
training dataset, so nnU-Net never fits its normalization fingerprint on them
and never reads them through ``do_split``. A whole-image auxiliary panel scored
over ``do_split``'s validation keys is therefore a selection-set number, not a
held-out one, and in a corpus whose base coordinates sit on one slide it can
report every basal body in the corpus in a fold that holds that slide in
selection and none in the fold that holds it out.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    is_human_reviewed_basal_body,
)
from ciliascope.io.yaml_files import read_yaml
from ciliascope.training.nnunet.aux_case_resampling import preprocessed_aux_sources
from ciliascope.training.objectives.aux_target_derivation import rederive_aux_targets
from ciliascope.training.nnunet.aux_target_sidecar import (
    HELD_OUT_AUX_SIDECAR_DIRNAME,
    HELD_OUT_IMAGES_DIRNAME,
    AuxTargetSources,
    read_aux_target_sidecar,
)

#: ``(data, properties)`` for one raw case: the preprocessed ``(C, Z, Y, X)``
#: array and the property mapping nnU-Net's preprocessor records for it
#: (spacing, crop box, shapes before and after cropping).
PreprocessCase = Callable[[Sequence[str]], tuple[np.ndarray, Mapping[str, object]]]

_CHANNEL_SUFFIX = re.compile(r"_(\d{4})$")


def person_checked_basal_records(
    basal_records: Sequence[BasalBodyAnnotation],
) -> tuple[BasalBodyAnnotation, ...]:
    """Keep the basal-body records a person checked.

    Parameters
    ----------
    basal_records : Sequence[BasalBodyAnnotation]
        A case's basal-body records.

    Returns
    -------
    tuple[BasalBodyAnnotation, ...]
        The records ``is_human_reviewed_basal_body`` accepts (a placed point
        and a not-visible decision), in input order.

    Notes
    -----
    The held-out base targets are built from these records. A predicted
    basal-body point is the model's own coordinate: it may supervise training,
    but nobody confirmed it, and a model is not scored against its own kind of
    output, so it is left out of the truth. A cilium whose only base record is
    a predicted point carries no base target and is not scored. A base
    coordinate carried on a parent link is always a person's: the package
    contract admits one only on an annotator's link or orphan mark.
    """

    return tuple(record for record in basal_records if is_human_reviewed_basal_body(record))


def held_out_case_files(
    raw_dataset_dir: str | Path, *, file_ending: str
) -> dict[str, tuple[Path, ...]]:
    """Map each held-out case id to its channel files, in channel order.

    Parameters
    ----------
    raw_dataset_dir : str | Path
        The nnU-Net raw dataset directory holding ``imagesTs``.
    file_ending : str
        The dataset's image file ending; other files are ignored.

    Returns
    -------
    dict[str, tuple[Path, ...]]
        Case id to its files ``<case>_0000<ending>``, ``<case>_0001<ending>``,
        ..., in sorted case-id order.

    Raises
    ------
    FileNotFoundError
        If ``imagesTs`` is absent or holds no file with ``file_ending``.
    ValueError
        If an image name lacks a four-digit channel suffix, or a case's channel
        numbers are not exactly ``0 .. n-1``.

    Notes
    -----
    A dataset with no held-out images is refused: an auxiliary panel is a
    held-out measurement or it is nothing, so an export that forgot the fold's
    held-out set must fail here rather than score an empty set as a clean zero.
    """
    images_dir = Path(raw_dataset_dir) / HELD_OUT_IMAGES_DIRNAME
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"no held-out images at {images_dir}; the export must write the fold's "
            f"held-out cases under {HELD_OUT_IMAGES_DIRNAME} for the auxiliary panel "
            "to be a held-out measurement"
        )
    by_case: dict[str, dict[int, Path]] = {}
    for path in images_dir.iterdir():
        name = path.name
        if not name.endswith(file_ending):
            continue
        stem = name[: -len(file_ending)]
        match = _CHANNEL_SUFFIX.search(stem)
        if match is None:
            raise ValueError(
                f"held-out image {name!r} carries no four-digit channel suffix"
            )
        case_id = stem[: match.start()]
        by_case.setdefault(case_id, {})[int(match.group(1))] = path
    if not by_case:
        raise FileNotFoundError(
            f"{images_dir} holds no {file_ending} images; the fold's held-out set "
            "was not exported"
        )
    files: dict[str, tuple[Path, ...]] = {}
    for case_id, channels in sorted(by_case.items()):
        expected = tuple(range(len(channels)))
        if tuple(sorted(channels)) != expected:
            raise ValueError(
                f"held-out case {case_id!r} has channel files {sorted(channels)}, "
                f"expected {list(expected)}"
            )
        files[case_id] = tuple(channels[index] for index in expected)
    return files


@dataclass(frozen=True)
class PreprocessedHeldOutCase:
    """One held-out case read from raw and preprocessed as inference would.

    Attributes
    ----------
    case_id : str
        The nnU-Net case id.
    data : np.ndarray
        The preprocessed ``(C, Z, Y, X)`` array.
    properties : Mapping[str, object]
        The mapping nnU-Net's preprocessor recorded for it (spacing, crop box,
        shapes before and after cropping).
    sources : AuxTargetSources
        The case's ``auxTs`` sidecar exactly as written, on the native grid.
    image_files : tuple[Path, ...]
        Its raw channel files in channel order.
    """

    case_id: str
    data: np.ndarray
    properties: Mapping[str, object]
    sources: AuxTargetSources
    image_files: tuple[Path, ...] = ()


def preprocessed_held_out_cases(
    raw_dataset_dir: str | Path,
    *,
    file_ending: str,
    preprocess_case: PreprocessCase,
    case_ids: Collection[str] | None = None,
) -> Iterator[PreprocessedHeldOutCase]:
    """Yield each held-out case preprocessed from raw, with its sidecar, in sorted id order.

    The one reading of the test-set folders: the held-out panel's items are
    built from it (:func:`held_out_aux_items`), and so is any other pass that
    reads a model's heads on the same cases.

    Parameters
    ----------
    raw_dataset_dir : str | Path
        The nnU-Net raw dataset directory holding ``imagesTs`` and ``auxTs``.
    file_ending : str
        The dataset's image file ending.
    preprocess_case : PreprocessCase
        Called with the case's channel file paths; returns the preprocessed
        ``(C, Z, Y, X)`` array and nnU-Net's property mapping.
    case_ids : Collection[str] | None
        Restricts the cases read; each must be in the folder. ``None`` reads
        all.

    Yields
    ------
    PreprocessedHeldOutCase

    Raises
    ------
    FileNotFoundError
        As :func:`held_out_case_files` raises.
    ValueError
        If a requested case is not among the held-out images, a preprocessed
        array is not 4-D, or :func:`held_out_case_files` refuses the folder.
    """
    root = Path(raw_dataset_dir)
    aux_dir = root / HELD_OUT_AUX_SIDECAR_DIRNAME
    files = held_out_case_files(root, file_ending=file_ending)
    if case_ids is not None:
        absent = sorted(set(case_ids) - set(files))
        if absent:
            raise ValueError(f"cases {absent} are not among the held-out images in {root}")
        files = {case: paths for case, paths in files.items() if case in set(case_ids)}
    for case_id, image_files in files.items():
        data, properties = preprocess_case([str(path) for path in image_files])
        data = np.asarray(data)
        if data.ndim != 4:
            raise ValueError(
                f"held-out case {case_id!r} preprocessed to shape {data.shape}; "
                "expected (C, Z, Y, X)"
            )
        yield PreprocessedHeldOutCase(
            case_id=case_id,
            data=data,
            properties=properties,
            sources=read_aux_target_sidecar(aux_dir, case_id),
            image_files=tuple(image_files),
        )


def held_out_aux_items(
    raw_dataset_dir: str | Path,
    *,
    file_ending: str,
    preprocess_case: PreprocessCase,
    transpose_forward: Sequence[int],
    target_spacing: Sequence[float],
    resampling_fn_seg: Callable[..., np.ndarray],
) -> Iterator[tuple[str, np.ndarray, dict[str, object]]]:
    """Yield ``(case_id, image_chw, targets)`` per held-out case, in sorted id order.

    Parameters
    ----------
    raw_dataset_dir : str | Path
        The nnU-Net raw dataset directory holding ``imagesTs`` and ``auxTs``.
    file_ending : str
        The dataset's image file ending.
    preprocess_case : PreprocessCase
        The same transpose, crop, and resample inference applies.
    transpose_forward : Sequence[int]
        The plan's forward transpose.
    target_spacing : Sequence[float]
        The configuration's target spacing.
    resampling_fn_seg : Callable[..., np.ndarray]
        The configuration's label resampler, which moves the sidecar's
        instance masks onto the preprocessed grid.

    Yields
    ------
    tuple[str, np.ndarray, dict[str, object]]
        The case id (so the caller can record which cases the panel was
        scored on), the preprocessed ``(C, Y, X)`` image with the singleton Z
        axis dropped, and every head target re-derived at identity over the
        whole image
        (:func:`~ciliascope.training.objectives.aux_target_derivation.rederive_aux_targets`).

    Raises
    ------
    FileNotFoundError, ValueError
        As :func:`preprocessed_held_out_cases` raises.

    Notes
    -----
    Only the basal-body records a person checked enter the targets
    (:func:`person_checked_basal_records`).
    """
    for case in preprocessed_held_out_cases(
        raw_dataset_dir, file_ending=file_ending, preprocess_case=preprocess_case
    ):
        raw = case.sources
        sources = preprocessed_aux_sources(
            cilium_instances_native=raw.cilium_instances,
            nucleus_instances_native=raw.nucleus_instances,
            basal_records=person_checked_basal_records(raw.basal_records),
            parent_links=raw.parent_links,
            properties=case.properties,
            transpose_forward=transpose_forward,
            target_spatial_shape=case.data.shape[1:],
            target_spacing=target_spacing,
            resampling_fn_seg=resampling_fn_seg,
        )
        targets = rederive_aux_targets(
            cilium_instances=sources.cilium_instances,
            nucleus_instances=sources.nucleus_instances,
            base_points=sources.base_points,
            transform="identity",
            pixel_size_um=sources.pixel_size_um,
        )
        image_chw = np.ascontiguousarray(case.data[:, 0])  # drop the singleton Z axis
        yield case.case_id, image_chw, targets


#: The panel key naming the cases the held-out panel was scored on.
HELD_OUT_CASE_IDS_KEY = "held_out_case_ids"

#: The whole-image auxiliary panel the trainer writes beside a fold's
#: checkpoints, scored on the fold's held-out images.
HELD_OUT_PANEL_FILE = "auxiliary_head_panel.yaml"
#: The same panel scored on the checkpoint-selection images, written beside it.
SELECTION_PANEL_FILE = "auxiliary_head_panel_selection.yaml"


def verify_held_out_panel(panel_path: str | Path, expected_case_ids: Iterable[str]) -> None:
    """Refuse a panel that was not scored on exactly the fold's held-out cases.

    Parameters
    ----------
    panel_path : str | Path
        The panel YAML the trainer wrote.
    expected_case_ids : Iterable[str]
        The split's held-out case ids.

    Raises
    ------
    ValueError
        If the panel carries no list under :data:`HELD_OUT_CASE_IDS_KEY`, or
        its recorded ids, as a sorted list, differ from the expected ones; the
        message names the missing and the extra ids.

    Notes
    -----
    The trainer records the case ids its held-out panel covered; checking them
    against the split's held-out ids before the panel is read means a panel
    written over any other set (the checkpoint-selection images, a subset, a
    leftover from another fold) fails rather than travelling as a held-out
    number. A panel without the record is refused for the same reason.
    """
    panel = read_yaml(panel_path)
    recorded = panel.get(HELD_OUT_CASE_IDS_KEY)
    if not isinstance(recorded, list):
        raise ValueError(
            f"{panel_path} carries no {HELD_OUT_CASE_IDS_KEY!r}; the auxiliary panel "
            "does not say which cases it was scored on, so it cannot be taken as a "
            "held-out measurement"
        )
    recorded_ids = sorted(str(case_id) for case_id in recorded)
    expected = sorted(str(case_id) for case_id in expected_case_ids)
    if recorded_ids != expected:
        missing = sorted(set(expected) - set(recorded_ids))
        extra = sorted(set(recorded_ids) - set(expected))
        raise ValueError(
            f"{panel_path} was scored on {len(recorded_ids)} cases but the fold holds "
            f"out {len(expected)}; missing from the panel: {missing}; scored but not "
            f"held out: {extra}. The auxiliary panel is not a held-out measurement."
        )


def supervised_base_cilia(targets: Mapping[str, object]) -> int:
    """How many cilia in one item carry a base-side target.

    Parameters
    ----------
    targets : Mapping[str, object]
        The item's targets; ``base_endpoint_target`` is read.

    Returns
    -------
    int
        The number of nonzero pixels of ``base_endpoint_target``.

    Notes
    -----
    The endpoint-side target marks exactly one pixel, the base end, per cilium
    it supervises, so the count of marked pixels is the count of scorable
    cilia. This is the per-image denominator the base-side accuracy sums.
    """
    return int(np.count_nonzero(np.asarray(targets["base_endpoint_target"], dtype=bool)))
