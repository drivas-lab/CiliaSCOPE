"""Endpoint matching for anchored cilium measurements."""

from __future__ import annotations

from typing import Literal

import numpy as np


class EndpointMatchError(ValueError):
    """Raised when an anchored endpoint cannot select one path end."""


def endpoint_match_atol_px(endpoint_a: np.ndarray, endpoint_b: np.ndarray) -> float:
    """Absolute tolerance for matching two endpoint coordinates.

    Anchored measurement endpoints are expected to be copies of one
    endpoint already present in the path, sometimes after conversion to
    ``float64`` or YAML round-tripping. No geometric computation is
    supposed to move them. The accepted error is therefore one
    representable ``float64`` spacing at the largest coordinate scale in
    the comparison, with a minimum scale of one pixel so coordinates near
    zero still tolerate one ordinary double-precision roundoff step.
    Larger differences are treated as biological or bookkeeping
    displacement, not numerical noise.
    """

    a = np.asarray(endpoint_a, dtype=np.float64)
    b = np.asarray(endpoint_b, dtype=np.float64)
    if a.shape != (2,) or b.shape != (2,):
        raise EndpointMatchError(
            f"endpoints must both have shape (2,), got {a.shape} and {b.shape}"
        )
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise EndpointMatchError("endpoint coordinates must be finite")
    max_abs = float(np.max(np.abs(np.concatenate([a, b]))))
    return float(np.spacing(max(1.0, max_abs)))


def endpoint_matches(endpoint_a: np.ndarray, endpoint_b: np.ndarray) -> bool:
    """Return whether two endpoint coordinates match within f64 roundoff."""

    a = np.asarray(endpoint_a, dtype=np.float64)
    b = np.asarray(endpoint_b, dtype=np.float64)
    atol = endpoint_match_atol_px(a, b)
    return bool(np.all(np.abs(a - b) <= atol))


def endpoint_position(
    path_px: np.ndarray,
    base_endpoint_px: np.ndarray,
    *,
    path_name: str = "path_px",
    endpoint_name: str = "base endpoint",
) -> Literal["start", "end"]:
    """Return which path endpoint matches, rejecting none or both."""

    path = _validated_path(path_px, path_name=path_name)
    endpoint = _validated_endpoint(base_endpoint_px, endpoint_name=endpoint_name)
    matches_start = endpoint_matches(endpoint, path[0])
    matches_end = endpoint_matches(endpoint, path[-1])
    if matches_start and not matches_end:
        return "start"
    if matches_end and not matches_start:
        return "end"
    raise EndpointMatchError(
        f"{endpoint_name} must match exactly one {path_name} endpoint "
        "within f64 endpoint roundoff"
    )


def orient_path_to_endpoint(
    path_px: np.ndarray,
    base_endpoint_px: np.ndarray,
    *,
    path_name: str = "path_px",
    endpoint_name: str = "base endpoint",
) -> np.ndarray:
    """Orient a path so index zero is the supplied endpoint."""

    path = _validated_path(path_px, path_name=path_name)
    position = endpoint_position(
        path,
        base_endpoint_px,
        path_name=path_name,
        endpoint_name=endpoint_name,
    )
    if position == "start":
        return path.copy()
    return path[::-1].copy()


def orient_profile_to_endpoint(
    *,
    path_px: np.ndarray,
    profile: np.ndarray,
    base_endpoint_px: np.ndarray,
    path_name: str = "path_px",
    endpoint_name: str = "base endpoint",
) -> tuple[np.ndarray, np.ndarray]:
    """Orient a sampled path and matching profile to the supplied endpoint."""

    path = _validated_path(path_px, path_name=path_name)
    values = np.asarray(profile, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != path.shape[0]:
        raise EndpointMatchError(
            "profile must be 1-D with the same length as path_px, "
            f"got profile shape {values.shape} and path shape {path.shape}"
        )
    position = endpoint_position(
        path,
        base_endpoint_px,
        path_name=path_name,
        endpoint_name=endpoint_name,
    )
    if position == "start":
        return path.copy(), values.copy()
    return path[::-1].copy(), values[::-1].copy()


def _validated_path(path_px: np.ndarray, *, path_name: str) -> np.ndarray:
    path = np.asarray(path_px, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2:
        raise EndpointMatchError(f"{path_name} must have shape (N, 2), got {path.shape}")
    if path.shape[0] < 2:
        raise EndpointMatchError(f"{path_name} must contain at least two points")
    if not np.all(np.isfinite(path)):
        raise EndpointMatchError(f"{path_name} contains a non-finite coordinate")
    return path


def _validated_endpoint(
    base_endpoint_px: np.ndarray,
    *,
    endpoint_name: str,
) -> np.ndarray:
    endpoint = np.asarray(base_endpoint_px, dtype=np.float64)
    if endpoint.shape != (2,):
        raise EndpointMatchError(
            f"{endpoint_name} must have shape (2,), got {endpoint.shape}"
        )
    if not np.all(np.isfinite(endpoint)):
        raise EndpointMatchError(f"{endpoint_name} contains a non-finite value")
    return endpoint
