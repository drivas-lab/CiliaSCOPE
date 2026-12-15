"""Offline teacher-logit store for the distillation student.

The distillation mechanism avoids a two-network training loop by precomputing the
three-channel teacher's outputs once and training the two-channel student to match
them. This module owns the store the teacher writes and the student reads: one entry
per case, holding the teacher's segmentation logits and base-heatmap logits at the
student's preprocessed geometry, so the student re-uses the exact dihedral transform
and crop it applies to its own input to line the teacher's logits up patch-for-patch.

Notes
-----
Layout of a store directory:

- ``<case_id>.zarr``: a Zarr group per case with a float32 ``seg`` array
  ``(num_classes, H, W)``, a float32 ``base`` array ``(1, H, W)`` and a
  ``has_teacher`` attribute (:func:`write_teacher_logits`);
- ``teacher_logit_manifest.yaml``: the provenance manifest
  (:func:`write_teacher_logit_manifest`).

A precompute empties the store first (:func:`empty_teacher_logit_store`), so the
store holds exactly the cases its manifest lists.

The geometry is the student's preprocessed grid: the writer is driven per case
from the student's preprocessed shape, and the reader returns arrays the student
loader transforms in the augmented frame.

The hand-off correctness the mechanism depends on is a per-case identity check. A
student that silently trained on the wrong case's logits -- or on no logits at all
for a case the teacher missed -- would train and score without erroring while
distilling noise. So the readers raise when a case is absent from the store rather
than returning an empty or a neighbour's logits, :func:`read_teacher_logit_box`
refuses logits on another grid, and the store records the teacher arm and commit
that produced it as provenance.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import zarr

from ciliascope.data.padded_crop import crop_plane_padded

#: A code-state identifier is a git commit, abbreviated through full (7-40
#: hexadecimal characters), in a run off a committed tree, or the 64-hexadecimal
#: SHA-256 source-tree digest that identifies code installed without git or run off
#: an uncommitted tree. Requiring this shape refuses a word like ``PLACEHOLDER``
#: that would pass an emptiness check while implying a traceability the store does
#: not have, and one character repeated (all zeros) is refused as the shape a
#: placeholder takes; the shape does not, and cannot, prove the hex names live code.
_COMMIT_PATTERN = re.compile(r"[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64}")

#: nnU-Net's name for the fold that trains on every training case with none held
#: out; a teacher trained by a training job, rather than a cross-validation fold.
_ALL_FOLDS = "all"

from ciliascope.io.yaml_files import read_yaml, write_yaml

_MANIFEST_NAME = "teacher_logit_manifest.yaml"
_SEG_ARRAY = "seg"
_BASE_ARRAY = "base"


def _case_group_path(store_dir: Path, case_id: str) -> Path:
    return Path(store_dir) / f"{case_id}.zarr"


def write_teacher_logits(
    store_dir: str | Path,
    case_id: str,
    seg_logits: np.ndarray,
    base_logits: np.ndarray,
    *,
    has_teacher: bool = True,
) -> Path:
    """Write one case's teacher logits to the store; return the case group path.

    Replaces any existing group of the same case.

    Parameters
    ----------
    store_dir : str | Path
        The store directory; created if absent.
    case_id : str
        The student's case id; the group is ``<case_id>.zarr``.
    seg_logits : np.ndarray
        ``(num_classes, H, W)`` segmentation logits at the student's
        preprocessed geometry; stored as float32.
    base_logits : np.ndarray
        ``(1, H, W)`` base-heatmap logits at the same geometry; stored as
        float32.
    has_teacher : bool
        ``False`` marks a case that lacks the privileged teacher modality (for
        example an image that carries no basal-body marker), so
        ``read_teacher_logit_box(..., return_valid_mask=True)`` emits an
        all-zero validity mask and the case contributes zero distillation
        gradient while case presence and geometry alignment are still
        enforced.

    Returns
    -------
    Path
        The case's Zarr group.

    Raises
    ------
    ValueError
        If ``seg_logits`` is not 3-D, ``base_logits`` is not one 3-D plane, or
        the two differ in spatial shape, so a base plane at a different
        resolution than the segmentation fails here rather than misaligning
        silently at distillation time.
    """
    seg = np.ascontiguousarray(seg_logits, dtype=np.float32)
    base = np.ascontiguousarray(base_logits, dtype=np.float32)
    if seg.ndim != 3:
        raise ValueError(f"seg_logits must be (num_classes, H, W); got shape {seg.shape}")
    if base.ndim != 3 or base.shape[0] != 1:
        raise ValueError(f"base_logits must be (1, H, W); got shape {base.shape}")
    if seg.shape[1:] != base.shape[1:]:
        raise ValueError(
            "seg and base logits must share spatial shape; got "
            f"{seg.shape[1:]} and {base.shape[1:]}"
        )
    group_path = _case_group_path(store_dir, case_id)
    group_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(group_path), mode="w")
    root.attrs["has_teacher"] = bool(has_teacher)
    root.create_array(_SEG_ARRAY, data=seg)
    root.create_array(_BASE_ARRAY, data=base)
    return group_path


def read_teacher_logits(
    store_dir: str | Path,
    case_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(seg_logits, base_logits)`` for ``case_id``; raise if it is absent.

    Parameters
    ----------
    store_dir : str | Path
        The store directory.
    case_id : str
        The student's case id.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The whole float32 ``(num_classes, H, W)`` and ``(1, H, W)`` arrays.

    Raises
    ------
    KeyError
        If the case has no group in the store. A missing case is a broken
        teacher-to-student hand-off, not an empty result: the student must
        never silently distil on no target. The message names the case and the
        store so the failure points at the missing precompute.
    """
    group_path = _case_group_path(store_dir, case_id)
    if not group_path.exists():
        raise KeyError(
            f"teacher logits for case {case_id!r} are absent from the store at "
            f"{store_dir}; the teacher precompute did not cover this case, so the "
            "distillation hand-off is broken"
        )
    root = zarr.open_group(str(group_path), mode="r")
    seg = np.asarray(root[_SEG_ARRAY][...], dtype=np.float32)
    base = np.asarray(root[_BASE_ARRAY][...], dtype=np.float32)
    return seg, base


def teacher_logit_valid_mask(
    *,
    rows: tuple[int, int],
    cols: tuple[int, int],
    plane_shape: tuple[int, int],
) -> np.ndarray:
    """In-field validity mask ``(1, crop_h, crop_w)`` for a possibly padded teacher-logit box.

    Parameters
    ----------
    rows, cols : tuple[int, int]
        Half-open ranges of the box on the plane; may run past it on any side.
    plane_shape : tuple[int, int]
        ``(plane_h, plane_w)`` of the case's plane.

    Returns
    -------
    np.ndarray
        float32 ``(1, crop_h, crop_w)``, with ``crop_h = max(0, rows[1] -
        rows[0])`` and likewise ``crop_w``: ``1.0`` where the source coordinate
        falls inside ``[0, plane_h) x [0, plane_w)``, ``0.0`` in out-of-field
        zero-padded border pixels.
    """
    r0, r1 = int(rows[0]), int(rows[1])
    c0, c1 = int(cols[0]), int(cols[1])
    height, width = int(plane_shape[0]), int(plane_shape[1])
    out = np.zeros((1, max(0, r1 - r0), max(0, c1 - c0)), dtype=np.float32)
    vr0, vr1 = max(r0, 0), min(r1, height)
    vc0, vc1 = max(c0, 0), min(c1, width)
    if vr0 < vr1 and vc0 < vc1:
        out[0, vr0 - r0 : vr1 - r0, vc0 - c0 : vc1 - c0] = 1.0
    return out


def read_teacher_logit_box(
    store_dir: str | Path,
    case_id: str,
    *,
    rows: tuple[int, int],
    cols: tuple[int, int],
    plane_shape: tuple[int, int],
    return_valid_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(seg_logits, base_logits)`` (plus optional in-field ``valid_mask``) of ``case_id``.

    Parameters
    ----------
    store_dir : str | Path
        The store directory.
    case_id : str
        The student's case id.
    rows, cols : tuple[int, int]
        Half-open ranges on the case's preprocessed plane; they may run past it
        on any side. Positions outside the plane read as zero, and only the
        chunks the box touches are read.
    plane_shape : tuple[int, int]
        The ``(H, W)`` of the input the logits must line up with.
    return_valid_mask : bool
        Also return the in-field mask.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]
        float32 ``seg_logits`` ``(num_classes, crop_h, crop_w)`` and
        ``base_logits`` ``(1, crop_h, crop_w)``; with ``return_valid_mask``,
        also ``valid_mask`` ``(1, crop_h, crop_w)``: ``1.0`` inside the
        original field and ``0.0`` in zero-padded borders
        (:func:`teacher_logit_valid_mask`), or all zeros when the case was
        written with ``has_teacher=False``. A group without the attribute
        counts as having a teacher.

    Raises
    ------
    KeyError
        If the case has no group in the store.
    ValueError
        If either stored array's plane is not ``plane_shape``: logits stored on
        any other grid raise rather than misalign the distillation target.
    """
    group_path = _case_group_path(store_dir, case_id)
    if not group_path.exists():
        raise KeyError(
            f"teacher logits for case {case_id!r} are absent from the store at "
            f"{store_dir}; the teacher precompute did not cover this case, so the "
            "distillation hand-off is broken"
        )
    root = zarr.open_group(str(group_path), mode="r")
    seg, base = root[_SEG_ARRAY], root[_BASE_ARRAY]
    plane_shape = tuple(int(v) for v in plane_shape)
    for name, array in ((_SEG_ARRAY, seg), (_BASE_ARRAY, base)):
        if tuple(int(v) for v in array.shape[1:]) != plane_shape:
            raise ValueError(
                f"teacher {name} logits of case {case_id!r} span {tuple(array.shape[1:])}, "
                f"not the input plane {plane_shape}; the teacher logits were computed on "
                "a different grid than the student input"
            )
    seg_box = crop_plane_padded(seg, rows, cols, np.float32)
    base_box = crop_plane_padded(base, rows, cols, np.float32)
    if return_valid_mask:
        if not bool(root.attrs.get("has_teacher", True)):
            valid = np.zeros(
                (1, max(0, int(rows[1]) - int(rows[0])), max(0, int(cols[1]) - int(cols[0]))),
                dtype=np.float32,
            )
        else:
            valid = teacher_logit_valid_mask(rows=rows, cols=cols, plane_shape=plane_shape)
        return seg_box, base_box, valid
    return seg_box, base_box


def store_case_ids(store_dir: str | Path) -> tuple[str, ...]:
    """The case ids present in the store, sorted.

    Parameters
    ----------
    store_dir : str | Path
        The store directory.

    Returns
    -------
    tuple[str, ...]
        The stems of the ``*.zarr`` entries; empty when the directory does not
        exist.
    """
    root = Path(store_dir)
    if not root.exists():
        return ()
    return tuple(sorted(p.name[: -len(".zarr")] for p in root.glob("*.zarr")))


def empty_teacher_logit_store(store_dir: str | Path) -> None:
    """Remove every case group and the manifest from a store, before a new precompute.

    A precompute that wrote into a store left by an earlier one would replace
    only the cases it writes: the others would stay, the manifest would list one
    set while the directory held another, and the store digest that identifies
    a student's teacher would cover cases no current teacher produced. Emptying
    first makes the store hold exactly the cases of the precompute that follows.

    Parameters
    ----------
    store_dir : str | Path
        The store directory. Nothing happens when it does not exist.

    Raises
    ------
    ValueError
        If the directory holds anything other than the manifest and
        ``<case_id>.zarr`` groups written by :func:`write_teacher_logits` (a
        symbolic link or directory junction, a Zarr group with other arrays such
        as a sample package, any other file or folder); it is then not a store,
        and nothing in it is removed.
    """
    root = Path(store_dir)
    if not root.exists():
        return
    entries = sorted(root.iterdir())
    foreign = [
        entry.name
        for entry in entries
        if not (
            _is_teacher_logit_group(entry)
            or (entry.is_file() and not entry.is_symlink() and entry.name == _MANIFEST_NAME)
        )
    ]
    if foreign:
        raise ValueError(
            f"{root} holds {foreign}, which are not teacher-logit store entries; a "
            "precompute replaces a store and will not remove other content"
        )
    for entry in entries:
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _is_teacher_logit_group(entry: Path) -> bool:
    """Whether ``entry`` is a case group as :func:`write_teacher_logits` writes one.

    A real directory named ``<case_id>.zarr`` (not a symbolic link or a
    directory junction, whose content lies outside the store) that opens as a
    Zarr group holding exactly the ``seg`` and ``base`` arrays and the
    ``has_teacher`` attribute.
    """
    if not entry.name.endswith(".zarr") or entry.is_symlink() or entry.is_junction():
        return False
    if not entry.is_dir():
        return False
    try:
        group = zarr.open_group(str(entry), mode="r")
    except Exception:  # noqa: BLE001 - whatever zarr raises, this is not a case group
        return False
    return set(group.keys()) == {_SEG_ARRAY, _BASE_ARRAY} and "has_teacher" in group.attrs


def write_teacher_logit_manifest(
    store_dir: str | Path,
    *,
    teacher_arm: str,
    teacher_trainer: str,
    teacher_fold: int | str,
    training_commit: str,
    case_ids: tuple[str, ...],
) -> Path:
    """Record which teacher produced the store, as provenance.

    Writes ``teacher_logit_manifest.yaml`` in ``store_dir``, replacing any
    existing manifest.

    Parameters
    ----------
    store_dir : str | Path
        The store directory; created if absent.
    teacher_arm : str
        The teacher's arm name.
    teacher_trainer : str
        The teacher's nnU-Net trainer class name.
    teacher_fold : int | str
        The nnU-Net fold the teacher trained: a fold number (a cross-validation
        teacher, trained on the subset minus its held-out fold and therefore a
        weak teacher, recorded as such) or ``"all"`` (a teacher trained on
        every training image, as its student is).
    training_commit : str
        The teacher's code state: a git commit of 7-40 hex characters in a run
        off a committed tree, or the 64-hex source-tree digest of code
        installed without git or run off an uncommitted tree. Surrounding
        whitespace is stripped.
    case_ids : tuple[str, ...]
        The cases the store covers.

    Returns
    -------
    Path
        The manifest file.

    Raises
    ------
    ValueError
        If ``training_commit`` does not have that shape or is one character
        repeated, or ``teacher_fold`` is neither an integer (bools refused) nor
        ``"all"``.

    Notes
    -----
    The manifest keys are ``teacher_arm``, ``teacher_trainer``,
    ``teacher_fold``, ``training_commit`` and ``case_ids``, so a distilled
    student traces to the exact teacher whose logits it matched. A placeholder
    commit is refused because a provenance field that implies traceability it
    does not have is worse than none.
    """
    commit = str(training_commit).strip()
    if not _COMMIT_PATTERN.fullmatch(commit) or len(set(commit.lower())) == 1:
        raise ValueError(
            "teacher training_commit must be a code-state identifier (a git commit "
            "of 7-40 hex characters, or a 64-hex source-tree digest) for complete "
            f"provenance; got {training_commit!r}, which is refused because a "
            "placeholder implies a traceability the store does not have"
        )
    if teacher_fold != _ALL_FOLDS and (isinstance(teacher_fold, bool) or not isinstance(teacher_fold, int)):
        raise ValueError(f"teacher_fold must be a fold number or {_ALL_FOLDS!r}, got {teacher_fold!r}")
    manifest = {
        "teacher_arm": teacher_arm,
        "teacher_trainer": teacher_trainer,
        "teacher_fold": teacher_fold,
        "training_commit": commit,
        "case_ids": list(case_ids),
    }
    path = Path(store_dir) / _MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, manifest)
    return path


def read_teacher_logit_manifest(store_dir: str | Path) -> Mapping[str, object]:
    """Read the store's provenance manifest; raise if it is absent.

    Parameters
    ----------
    store_dir : str | Path
        The store directory.

    Returns
    -------
    Mapping[str, object]
        The keys :func:`write_teacher_logit_manifest` writes.

    Raises
    ------
    KeyError
        If ``teacher_logit_manifest.yaml`` is absent.
    """
    path = Path(store_dir) / _MANIFEST_NAME
    if not path.exists():
        raise KeyError(f"teacher-logit manifest absent at {path}")
    return read_yaml(path)
