"""Singleton-Z NIfTI preparation for nnU-Net 2D inputs.

nnU-Net v2 reads training and inference inputs through its NibabelIO
reader, which expects 3D NIfTI arrays. CiliaSCOPE images are 2D, so they
are staged as singleton-Z volumes with a Z spacing large enough that the
upstream planner classifies the volume as anisotropic along Z and never
downsamples that axis. Upstream sets the threshold in
``nnunetv2.configuration.ANISO_THRESHOLD = 3`` (a sample is
"anisotropic" when ``max(spacing) / min(spacing) > 3``;
``get_do_separate_z`` in ``nnunetv2/preprocessing/resampling/
default_resampling.py`` reads the same value, and the planner's
``ExperimentPlanner._determine_anisotropy`` consumes it via
``self.anisotropy_threshold = ANISO_THRESHOLD``).

The Z-spacing multiplier is therefore ``ANISO_THRESHOLD * SAFETY_MARGIN``,
with a large margin so float-precision drift, a future change to the
upstream threshold, or per-axis spacing variation cannot flip the
classification. The multiplier assumes the threshold in nnU-Net 2.8.0.

The inference worker (``ciliascope.inference.runners.nnunet_predict_worker``) and the
training-time dataset exporter
(``ciliascope.training.nnunet.dataset_export``) both read and write
through these helpers, so the on-disk layout is identical either way.
"""

from __future__ import annotations

import importlib
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ciliascope.contracts.validators import require_positive_float


# Upstream ``nnunetv2.configuration.ANISO_THRESHOLD``, duplicated as a
# literal so that writing the inputs never imports nnU-Net. The contract test
# named in the module docstring enforces equality with the recorded
# upstream source.
_UPSTREAM_ANISO_THRESHOLD = 3

# Multiplicative safety factor above the upstream anisotropy threshold.
# ``333`` puts the resulting ratio two orders of magnitude above
# ``ANISO_THRESHOLD``, so the staged volume stays unambiguously 2D under
# floating-point drift or in-plane spacing variation.
_Z_ANISOTROPY_SAFETY_FACTOR = 333

# Z-axis spacing multiplier applied to the in-plane pixel size when a 2D
# image is staged as a singleton-Z NIfTI. Derived from upstream's
# anisotropy threshold rather than hand-picked, so it tracks that
# contract.
Z_SPACING_RATIO = float(_UPSTREAM_ANISO_THRESHOLD * _Z_ANISOTROPY_SAFETY_FACTOR)


def write_singleton_z_nifti(
    image: np.ndarray,
    path: str | Path,
    *,
    pixel_size_um: float,
    dtype: np.dtype | type | None = None,
) -> None:
    """Stage a 2D array as a singleton-Z NIfTI for nnU-Net consumption.

    Parameters
    ----------
    image : np.ndarray
        A 2-D ``(Y, X)`` image or label array.
    path : str | Path
        Destination file; parent directories are created.
    pixel_size_um : float
        In-plane pixel size in micrometres.
    dtype : np.dtype | type | None
        Dtype written to disk, applied with a copy-free ``astype``
        (``np.float32`` for image data and ``np.int32`` for label data are
        the typical caller choices). ``None`` writes the input dtype
        unchanged.

    Raises
    ------
    ValueError
        If ``image`` is not 2-D, or ``pixel_size_um`` is not finite and
        positive.
    TypeError
        If ``pixel_size_um`` is a bool, a string or not a real number.
    ModuleNotFoundError
        If nibabel is not importable.

    Notes
    -----
    The ``(Y, X)`` array is transposed to ``(X, Y, 1)`` and assigned the
    affine ``diag(pixel_size_um, pixel_size_um, pixel_size_um *
    Z_SPACING_RATIO, 1)``. The transpose mirrors the orientation the
    upstream NibabelIO reader presents to the trainer; the affine matches
    what nnU-Net's ``determine_resampling`` reads from
    ``properties['spacing']``.
    """
    require_positive_float(pixel_size_um, "pixel_size_um")
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(
            "nnU-Net singleton-Z NIfTI preparation expects a 2D image, got "
            f"shape {array.shape}"
        )
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    nib = _load_nibabel()
    staged = array.T[:, :, None]
    affine = np.diag(
        [
            float(pixel_size_um),
            float(pixel_size_um),
            float(pixel_size_um) * Z_SPACING_RATIO,
            1.0,
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(staged, affine), path)


def read_singleton_z_nifti_labels(path: str | Path) -> np.ndarray:
    """Read an nnU-Net-emitted singleton-Z NIfTI label image as int32 (Y, X).

    Parameters
    ----------
    path : str | Path
        A NIfTI label image of shape ``(X, Y, 1)``.

    Returns
    -------
    np.ndarray
        The plane transposed back to ``(Y, X)``, as ``int32``.

    Raises
    ------
    ValueError
        If the stored array is not 3-D with a singleton third axis.
    ModuleNotFoundError
        If nibabel is not importable.
    """
    nib = _load_nibabel()
    data = np.asarray(nib.load(path).dataobj)
    if data.ndim != 3 or data.shape[2] != 1:
        raise ValueError(
            "nnU-Net NIfTI label output must have singleton Z shape (X, Y, 1), "
            f"got {data.shape}"
        )
    return np.asarray(data[:, :, 0].T, dtype=np.int32)


def nifti_content_sha256(path: str | Path) -> str:
    """Digest of what a NIfTI image holds: voxel dtype, shape and values, and its affine.

    Unlike a digest of the ``.nii.gz`` file, it does not depend on the
    compressor that wrote the file, so the same image written by two
    environments has one digest.

    Parameters
    ----------
    path : str | Path
        A NIfTI image.

    Returns
    -------
    str
        Hex SHA-256 over the :func:`ciliascope.hashing.hash_sample_array`
        digests of the voxel array and of the affine (as ``float64``).
    """
    import hashlib

    from ciliascope.hashing import hash_sample_array

    nib = _load_nibabel()
    image = nib.load(str(path))
    data = np.asarray(image.dataobj)
    affine = np.asarray(image.affine, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(f"image={hash_sample_array(data)}\n".encode("ascii"))
    digest.update(f"affine={hash_sample_array(affine)}\n".encode("ascii"))
    return digest.hexdigest()


def read_singleton_z_pixel_size_um(path: str | Path) -> float:
    """Return the in-plane (Y/X) spacing recorded in a singleton-Z NIfTI.

    Parameters
    ----------
    path : str | Path
        A NIfTI written by :func:`write_singleton_z_nifti`.

    Returns
    -------
    float
        Header zoom on axis 0, in micrometres.

    Notes
    -----
    :func:`write_singleton_z_nifti` puts the in-plane pixel size on header
    zoom axes 0 and 1 and the large anisotropic Z spacing on axis 2, so
    reading axis 0 returns the stored value.
    """
    nib = _load_nibabel()
    zooms = nib.load(str(path)).header.get_zooms()
    return float(zooms[0])


def require_nibabel_available() -> None:
    """Fail before temporary image preparation when the NIfTI runtime is unavailable.

    Raises
    ------
    ModuleNotFoundError
        If nibabel is not imported and cannot be found, or its
        ``sys.modules`` entry is ``None`` (import blocked).
    """

    if sys.modules.get("nibabel") is not None:
        return
    if "nibabel" in sys.modules:
        raise ModuleNotFoundError(
            "nibabel is required for nnU-Net singleton-Z NIfTI preparation"
        )
    try:
        available = find_spec("nibabel") is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        raise ModuleNotFoundError(
            "nibabel is required for nnU-Net singleton-Z NIfTI preparation"
        )


def _load_nibabel():
    require_nibabel_available()
    try:
        return importlib.import_module("nibabel")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "nibabel is required for nnU-Net singleton-Z NIfTI preparation"
        ) from exc
