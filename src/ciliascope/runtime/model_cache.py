"""Inspectable cache paths for upstream model weights."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR = "CELLPOSE_LOCAL_MODELS_PATH"


@dataclass(frozen=True)
class ModelCacheInfo:
    """Non-recursive status of one model cache directory.

    Attributes
    ----------
    path : Path
        The directory, with ``~`` expanded.
    exists : bool
        Whether the path exists.
    direct_file_count : int
        Files directly inside it; subdirectories are not entered.
    direct_size_bytes : int
        Total size of those files; a file whose size cannot be read is
        counted but adds nothing.
    """

    path: Path
    exists: bool
    direct_file_count: int
    direct_size_bytes: int


def default_cellpose_model_cache_dir(*, home: str | Path | None = None) -> Path:
    """Return Cellpose's upstream default model cache directory."""

    home_path = Path.home() if home is None else Path(home).expanduser()
    return home_path / ".cellpose" / "models"


def resolve_cellpose_model_cache_dir(
    *,
    environ: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the Cellpose model cache directory this process will use.

    ``CELLPOSE_LOCAL_MODELS_PATH`` when set and not blank, else
    ``~/.cellpose/models`` under ``home``.
    """

    env = os.environ if environ is None else environ
    env_path = _coerce_optional_path(env.get(CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR))
    if env_path is not None:
        return env_path
    return default_cellpose_model_cache_dir(home=home)


def ensure_cellpose_model_cache_dir_from_env_or_default(
    *,
    environ: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Create and return the Cellpose cache directory this process will use."""

    path = resolve_cellpose_model_cache_dir(environ=environ, home=home)
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_cache_info(path: str | Path) -> ModelCacheInfo:
    """Return cheap, non-recursive cache status for one model directory."""

    cache_path = Path(path).expanduser()
    exists = cache_path.exists()
    direct_file_count = 0
    direct_size_bytes = 0
    if cache_path.is_dir():
        for child in cache_path.iterdir():
            if not child.is_file():
                continue
            direct_file_count += 1
            try:
                direct_size_bytes += child.stat().st_size
            except OSError:
                continue
    return ModelCacheInfo(
        path=cache_path,
        exists=exists,
        direct_file_count=direct_file_count,
        direct_size_bytes=direct_size_bytes,
    )


def cellpose_model_cache_info(
    *,
    environ: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> ModelCacheInfo:
    """Return cheap status for the Cellpose cache directory."""

    return model_cache_info(
        resolve_cellpose_model_cache_dir(environ=environ, home=home)
    )


def _coerce_optional_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return Path(stripped).expanduser()
    return Path(value).expanduser()


__all__ = [
    "CELLPOSE_LOCAL_MODELS_PATH_ENV_VAR",
    "ModelCacheInfo",
    "cellpose_model_cache_info",
    "default_cellpose_model_cache_dir",
    "ensure_cellpose_model_cache_dir_from_env_or_default",
    "model_cache_info",
    "resolve_cellpose_model_cache_dir",
]
