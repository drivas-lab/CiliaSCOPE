"""2D continuous affine spatial augmentation (rotation + isotropic scaling) for multi-head training.

Forward and inverse 2x3 affine transforms in ``(row, col)`` pixel-centre
coordinates (pixels of the source and output grids; no micrometre scaling is
involved), from which:

* float32 image channels (fluorescence and smooth ``noNorm`` derived priors) are
  bilinearly resampled on the affine grid (:func:`warp_image_bilinear`);
* binary segmentation and integer instance maps (``cilium_instances``,
  ``nucleus_instances``) are resampled by nearest-neighbour lookup on the same
  inverse coordinate grid, preserving every integer instance ID without
  blending or float rounding (:func:`build_nearest_sample_indices`,
  :func:`warp_label_map_nearest`);
* ``(row, col)`` basal-body evidence points are mapped with the 2x3 forward
  matrix before in-frame target re-derivation (:func:`warp_base_points_affine`);
* cilia truncated by the warped output patch boundary are identified from a
  1-pixel exterior ring around the output patch in the warped frame
  (:func:`truncated_cilium_ids_from_padded_patch`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ciliascope.training.objectives.base_orientation_target import BaseEvidencePoint

#: Default continuous spatial augmentation probabilities and ranges, matching
#: stock 2D nnU-Net ``SpatialTransform``.
DEFAULT_P_ROTATION: float = 0.2
DEFAULT_ROTATION_RANGE_RAD: tuple[float, float] = (-math.pi, math.pi)
DEFAULT_P_SCALING: float = 0.2
DEFAULT_SCALE_RANGE: tuple[float, float] = (0.7, 1.4)


@dataclass(frozen=True)
class AffineWarpSpec:
    """2D rotation + isotropic scaling between a source plane and an output patch.

    Attributes
    ----------
    angle_rad : float
        Rotation angle in radians; must be finite.
    scale : float
        Isotropic scale factor; must be finite and positive. ``scale > 1``
        enlarges objects (zooms in); ``scale < 1`` shrinks them (zooms out).
    src_center_rc : tuple[float, float]
        Source ``(row, col)`` that maps to ``out_center_rc``.
    out_center_rc : tuple[float, float]
        Output ``(row, col)`` of the rotation centre.
    out_shape : tuple[int, int]
        Output patch ``(H_out, W_out)``; both must be positive.

    Raises
    ------
    ValueError
        If any of those conditions fails.

    Notes
    -----
    The forward mapping takes a source pixel-centre coordinate
    ``p_src = (r, c)`` to an output pixel-centre coordinate ``p_out``::

        p_out = L @ (p_src - src_center_rc) + out_center_rc
        L = scale * [[cos(angle_rad), -sin(angle_rad)],
                     [sin(angle_rad),  cos(angle_rad)]]

    and the inverse is
    ``p_src = (1/scale) * R(-angle_rad) @ (p_out - out_center_rc) + src_center_rc``.
    """

    angle_rad: float
    scale: float
    src_center_rc: tuple[float, float]
    out_center_rc: tuple[float, float]
    out_shape: tuple[int, int]

    def __post_init__(self) -> None:
        if not math.isfinite(self.angle_rad):
            raise ValueError(f"angle_rad must be finite, got {self.angle_rad!r}")
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"scale must be finite and positive, got {self.scale!r}")
        h, w = int(self.out_shape[0]), int(self.out_shape[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"out_shape must be positive, got {self.out_shape!r}")


def sample_spatial_affine_params(
    rng: np.random.Generator,
    *,
    p_rotation: float = DEFAULT_P_ROTATION,
    rotation_range_rad: tuple[float, float] = DEFAULT_ROTATION_RANGE_RAD,
    p_scaling: float = DEFAULT_P_SCALING,
    scale_range: tuple[float, float] = DEFAULT_SCALE_RANGE,
) -> tuple[float, float]:
    """Draw ``(angle_rad, scale)`` from independent Bernoulli + uniform draws.

    Parameters
    ----------
    rng : np.random.Generator
        Source of every draw.
    p_rotation : float
        Probability of rotating.
    rotation_range_rad : tuple[float, float]
        Uniform range of the angle, in radians.
    p_scaling : float
        Probability of scaling.
    scale_range : tuple[float, float]
        Uniform range of the scale factor.

    Returns
    -------
    tuple[float, float]
        ``angle_rad`` (``0.0`` when not rotating) and ``scale`` (``1.0`` when
        not scaling). The draws are, in order: one ``rng.random()`` for the
        rotation decision, one uniform angle if it rotates, one
        ``rng.random()`` for the scaling decision, one uniform scale if it
        scales.
    """
    angle_rad = (
        float(rng.uniform(float(rotation_range_rad[0]), float(rotation_range_rad[1])))
        if float(rng.random()) < float(p_rotation)
        else 0.0
    )
    scale = (
        float(rng.uniform(float(scale_range[0]), float(scale_range[1])))
        if float(rng.random()) < float(p_scaling)
        else 1.0
    )
    return angle_rad, scale


def forward_matrix_2x3(spec: AffineWarpSpec) -> np.ndarray:
    """Return the ``(2, 3)`` float64 matrix mapping ``(row_src, col_src, 1) -> (row_out, col_out)``.

    ``[L | out_center_rc - L @ src_center_rc]`` with ``L`` as in
    :class:`AffineWarpSpec`.
    """
    cos_a = math.cos(spec.angle_rad)
    sin_a = math.sin(spec.angle_rad)
    s = float(spec.scale)
    l00, l01 = s * cos_a, -s * sin_a
    l10, l11 = s * sin_a, s * cos_a
    sr, sc = float(spec.src_center_rc[0]), float(spec.src_center_rc[1])
    orr, occ = float(spec.out_center_rc[0]), float(spec.out_center_rc[1])
    tr = orr - (l00 * sr + l01 * sc)
    tc = occ - (l10 * sr + l11 * sc)
    return np.array([[l00, l01, tr], [l10, l11, tc]], dtype=np.float64)


def inverse_matrix_2x3(spec: AffineWarpSpec) -> np.ndarray:
    """Return the ``(2, 3)`` float64 matrix mapping ``(row_out, col_out, 1) -> (row_src, col_src)``.

    ``[A | src_center_rc - A @ out_center_rc]`` with
    ``A = L^-1 = (1/scale) * [[cos, sin], [-sin, cos]]`` of ``angle_rad``,
    written in closed form rather than by numerical inversion.
    """
    cos_a = math.cos(spec.angle_rad)
    sin_a = math.sin(spec.angle_rad)
    inv_s = 1.0 / float(spec.scale)
    a00, a01 = inv_s * cos_a, inv_s * sin_a
    a10, a11 = -inv_s * sin_a, inv_s * cos_a
    sr, sc = float(spec.src_center_rc[0]), float(spec.src_center_rc[1])
    orr, occ = float(spec.out_center_rc[0]), float(spec.out_center_rc[1])
    br = sr - (a00 * orr + a01 * occ)
    bc = sc - (a10 * orr + a11 * occ)
    return np.array([[a00, a01, br], [a10, a11, bc]], dtype=np.float64)


def enclosing_source_box(
    out_shape: tuple[int, int],
    center_rc: tuple[float, float],
    angle_rad: float,
    scale: float,
    *,
    pad_out: int = 1,
    margin: int = 2,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Half-open ``((r0, r1), (c0, c1))`` source box enclosing the warped output patch.

    Parameters
    ----------
    out_shape : tuple[int, int]
        Output patch ``(H_out, W_out)``.
    center_rc : tuple[float, float]
        Source ``(row, col)`` mapped to the output centre
        ``((H_out - 1) / 2, (W_out - 1) / 2)``.
    angle_rad, scale : float
        As in :class:`AffineWarpSpec`.
    pad_out : int
        Output pixels added on every side of the output grid.
    margin : int
        Whole source pixels added on every side of the box.

    Returns
    -------
    tuple[tuple[int, int], tuple[int, int]]
        The box, in source pixels; it may extend past the source image.

    Raises
    ------
    ValueError
        As :class:`AffineWarpSpec`.

    Notes
    -----
    The box covers the four corners of the padded output grid
    ``[-pad_out, H_out - 1 + pad_out] x [-pad_out, W_out - 1 + pad_out]``
    mapped back into the source frame (floor of the minimum, ceiling of the
    maximum plus one), plus ``margin`` pixels on every side, so bilinear
    interpolation and nearest-neighbour exterior rings never touch an
    artificial crop edge inside the field.
    """
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    out_center = (0.5 * (out_h - 1), 0.5 * (out_w - 1))
    spec = AffineWarpSpec(
        angle_rad=angle_rad,
        scale=scale,
        src_center_rc=(float(center_rc[0]), float(center_rc[1])),
        out_center_rc=out_center,
        out_shape=(out_h, out_w),
    )
    m_inv = inverse_matrix_2x3(spec)
    p = float(pad_out)
    corners = np.array(
        [
            [-p, -p, 1.0],
            [-p, (out_w - 1) + p, 1.0],
            [(out_h - 1) + p, -p, 1.0],
            [(out_h - 1) + p, (out_w - 1) + p, 1.0],
        ],
        dtype=np.float64,
    )
    mapped = corners @ m_inv.T
    r0 = int(math.floor(float(mapped[:, 0].min()))) - int(margin)
    r1 = int(math.ceil(float(mapped[:, 0].max()))) + 1 + int(margin)
    c0 = int(math.floor(float(mapped[:, 1].min()))) - int(margin)
    c1 = int(math.ceil(float(mapped[:, 1].max()))) + 1 + int(margin)
    return (r0, r1), (c0, c1)


def build_nearest_sample_indices(
    spec: AffineWarpSpec,
    src_shape: tuple[int, int],
    *,
    pad_out: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build nearest-neighbour source indices ``(ri_safe, ci_safe, in_bounds)``.

    Parameters
    ----------
    spec : AffineWarpSpec
        The warp.
    src_shape : tuple[int, int]
        Source ``(H_src, W_src)``.
    pad_out : int
        Output pixels added on every side. With ``pad_out > 0`` the grid
        spans ``[-pad_out, H_out + pad_out) x [-pad_out, W_out + pad_out)``,
        so the inner ``[pad_out:-pad_out, pad_out:-pad_out]`` slice is the
        output patch and the outer ring holds the pixels immediately outside
        the patch border in the warped frame.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Integer row and column source indices, clipped into the source image,
        and a boolean map of which unclipped indices lie inside it; all of
        the (padded) output shape.

    Notes
    -----
    Each output pixel centre is mapped through :func:`inverse_matrix_2x3` in
    float64 and rounded with ``np.rint`` (half to even) to the nearest
    source pixel.
    """
    src_h, src_w = int(src_shape[0]), int(src_shape[1])
    out_h, out_w = int(spec.out_shape[0]), int(spec.out_shape[1])
    pad = int(pad_out)
    m_inv = inverse_matrix_2x3(spec)
    out_r = np.arange(-pad, out_h + pad, dtype=np.float64)
    out_c = np.arange(-pad, out_w + pad, dtype=np.float64)
    src_r = m_inv[0, 0] * out_r[:, None] + m_inv[0, 1] * out_c[None, :] + m_inv[0, 2]
    src_c = m_inv[1, 0] * out_r[:, None] + m_inv[1, 1] * out_c[None, :] + m_inv[1, 2]
    ri = np.rint(src_r).astype(np.intp)
    ci = np.rint(src_c).astype(np.intp)
    in_bounds = (ri >= 0) & (ri < src_h) & (ci >= 0) & (ci < src_w)
    ri_safe = np.clip(ri, 0, max(src_h - 1, 0))
    ci_safe = np.clip(ci, 0, max(src_w - 1, 0))
    return ri_safe, ci_safe, in_bounds


def warp_label_map_nearest(
    label_hw: np.ndarray,
    ri_safe: np.ndarray,
    ci_safe: np.ndarray,
    in_bounds: np.ndarray,
    *,
    fill_value: int = 0,
) -> np.ndarray:
    """Warp a 2D integer label/instance map using precomputed nearest-neighbor indices.

    Parameters
    ----------
    label_hw : np.ndarray
        2-D label map.
    ri_safe, ci_safe, in_bounds : np.ndarray
        From :func:`build_nearest_sample_indices`.
    fill_value : int
        Value of output pixels whose source lies outside the map.

    Returns
    -------
    np.ndarray
        C-contiguous map of the index shape and the input's dtype.

    Raises
    ------
    ValueError
        If ``label_hw`` is not 2-D.
    """
    arr = np.asarray(label_hw)
    if arr.ndim != 2:
        raise ValueError(f"label_hw must be 2-D, got shape {arr.shape}")
    if arr.size == 0:
        return np.full(ri_safe.shape, fill_value, dtype=arr.dtype)
    out = np.where(in_bounds, arr[ri_safe, ci_safe], fill_value).astype(arr.dtype, copy=False)
    return np.ascontiguousarray(out)


def truncated_cilium_ids_from_padded_patch(cilium_padded_hw: np.ndarray) -> frozenset[int]:
    """Return cilium IDs that cross the output patch border into the 1-px exterior ring.

    Parameters
    ----------
    cilium_padded_hw : np.ndarray
        Shape ``(H_out + 2, W_out + 2)``: ``[1:-1, 1:-1]`` is the warped output
        patch and the 1-pixel border ring holds the warped instance IDs
        immediately outside it (0 where outside the full image field).

    Returns
    -------
    frozenset[int]
        Nonzero IDs present both on an edge row or column of the patch and
        anywhere on the adjacent exterior ring line (corners included).
        Empty when the input is not 2-D or smaller than 3x3.
    """
    padded = np.asarray(cilium_padded_hw)
    if padded.ndim != 2 or padded.shape[0] < 3 or padded.shape[1] < 3:
        return frozenset()
    truncated: set[int] = set()
    border_pairs = (
        (padded[1, 1:-1], padded[0, :]),
        (padded[-2, 1:-1], padded[-1, :]),
        (padded[1:-1, 1], padded[:, 0]),
        (padded[1:-1, -2], padded[:, -1]),
    )
    for inner, outer in border_pairs:
        if not np.any(inner) or not np.any(outer):
            continue
        in_ids = set(int(v) for v in np.unique(inner) if v != 0)
        if not in_ids:
            continue
        out_ids = set(int(v) for v in np.unique(outer) if v != 0)
        truncated.update(in_ids & out_ids)
    return frozenset(truncated)


def warp_image_bilinear(image_chw: np.ndarray, spec: AffineWarpSpec) -> np.ndarray:
    """Warp a ``(C, H_src, W_src)`` float32 image onto ``(C, H_out, W_out)`` by bilinear sampling.

    Parameters
    ----------
    image_chw : np.ndarray
        ``(C, H_src, W_src)`` image, converted to float32.
    spec : AffineWarpSpec
        The warp.

    Returns
    -------
    np.ndarray
        C-contiguous float32 ``(C, H_out, W_out)``. Samples that fall outside
        the source read zero padding, blended bilinearly at the edge.

    Raises
    ------
    ValueError
        If the image is not 3-D, or a source or output spatial dimension is
        below 2.

    Notes
    -----
    Uses ``torch.nn.functional.affine_grid`` and ``grid_sample(...,
    mode='bilinear', padding_mode='zeros', align_corners=True)`` with
    ``theta`` built from :func:`inverse_matrix_2x3`, so each output pixel
    samples the source coordinate that :func:`build_nearest_sample_indices`
    rounds. ``theta`` and the grid are float32, so the two agree to float32
    rounding of the coordinates, not bit for bit with the float64 indices.
    """
    arr = np.ascontiguousarray(image_chw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"image_chw must be 3-D (C, H, W), got shape {arr.shape}")
    channels, src_h, src_w = arr.shape
    out_h, out_w = int(spec.out_shape[0]), int(spec.out_shape[1])
    if src_h < 2 or src_w < 2 or out_h < 2 or out_w < 2:
        raise ValueError(
            f"bilinear warp requires spatial dimensions >= 2, got src={(src_h, src_w)} out={(out_h, out_w)}"
        )

    m_inv = inverse_matrix_2x3(spec)
    # Output normalized [-1, 1] -> pixel coords:
    #   r_out = 0.5 * (out_h - 1) * y_out + 0.5 * (out_h - 1)
    #   c_out = 0.5 * (out_w - 1) * x_out + 0.5 * (out_w - 1)
    # Evaluate p_src = A_inv @ p_out + b_inv at center (x_out=0, y_out=0) and along axes:
    half_h = 0.5 * (out_h - 1)
    half_w = 0.5 * (out_w - 1)
    r_at_zero = m_inv[0, 0] * half_h + m_inv[0, 1] * half_w + m_inv[0, 2]
    c_at_zero = m_inv[1, 0] * half_h + m_inv[1, 1] * half_w + m_inv[1, 2]

    scale_x_denom = float(src_w - 1)
    scale_y_denom = float(src_h - 1)
    theta = torch.tensor(
        [
            [
                [
                    m_inv[1, 1] * (out_w - 1) / scale_x_denom,
                    m_inv[1, 0] * (out_h - 1) / scale_x_denom,
                    2.0 * c_at_zero / scale_x_denom - 1.0,
                ],
                [
                    m_inv[0, 1] * (out_w - 1) / scale_y_denom,
                    m_inv[0, 0] * (out_h - 1) / scale_y_denom,
                    2.0 * r_at_zero / scale_y_denom - 1.0,
                ],
            ]
        ],
        dtype=torch.float32,
    )
    src_t = torch.from_numpy(arr).unsqueeze(0)
    grid = F.affine_grid(theta, (1, channels, out_h, out_w), align_corners=True)
    warped = F.grid_sample(
        src_t,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return np.ascontiguousarray(warped[0].numpy(), dtype=np.float32)


def warp_base_points_affine(
    base_points: Iterable[BaseEvidencePoint],
    matrix_2x3: np.ndarray,
    out_shape: tuple[int, int],
) -> list[BaseEvidencePoint]:
    """Apply a ``(2, 3)`` forward affine matrix to ``(row_px, col_px)`` base evidence points.

    Parameters
    ----------
    base_points : Iterable[BaseEvidencePoint]
        Points in source pixels.
    matrix_2x3 : np.ndarray
        Forward matrix, as from :func:`forward_matrix_2x3`.
    out_shape : tuple[int, int]
        Output patch ``(H_out, W_out)``.

    Returns
    -------
    list[BaseEvidencePoint]
        Moved points in input order, ``cilium_id`` and ``source`` unchanged.
        A point whose transformed pixel-centre coordinate lies outside the
        output patch's pixel footprint
        ``[-0.5, H_out - 0.5] x [-0.5, W_out - 0.5]`` (closed) is dropped.

    Raises
    ------
    ValueError
        If ``matrix_2x3`` is not ``(2, 3)``.
    """
    m = np.asarray(matrix_2x3, dtype=np.float64)
    if m.shape != (2, 3):
        raise ValueError(f"matrix_2x3 must have shape (2, 3), got {m.shape}")
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    r_max = float(out_h) - 0.5
    c_max = float(out_w) - 0.5
    moved: list[BaseEvidencePoint] = []
    for point in base_points:
        r_new = float(m[0, 0] * point.row_px + m[0, 1] * point.col_px + m[0, 2])
        c_new = float(m[1, 0] * point.row_px + m[1, 1] * point.col_px + m[1, 2])
        if -0.5 <= r_new <= r_max and -0.5 <= c_new <= c_max:
            moved.append(
                BaseEvidencePoint(
                    cilium_id=point.cilium_id,
                    row_px=r_new,
                    col_px=c_new,
                    source=point.source,
                )
            )
    return moved


__all__ = [
    "AffineWarpSpec",
    "DEFAULT_P_ROTATION",
    "DEFAULT_P_SCALING",
    "DEFAULT_ROTATION_RANGE_RAD",
    "DEFAULT_SCALE_RANGE",
    "build_nearest_sample_indices",
    "enclosing_source_box",
    "forward_matrix_2x3",
    "inverse_matrix_2x3",
    "sample_spatial_affine_params",
    "truncated_cilium_ids_from_padded_patch",
    "warp_base_points_affine",
    "warp_image_bilinear",
    "warp_label_map_nearest",
]
