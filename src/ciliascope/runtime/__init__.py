"""Supervised child-process execution for inference and training.

Coordinates runner dispatch, process-tree supervision, persistent workers, CPU
containment, device probing, memory preflight, and failure classification. Must stay
free of ``numpy`` at import time because children import this package before applying
CPU containment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from ciliascope.runtime.inference_dispatch import SupervisedInferenceHandle


def run_inference_on_arrays_async(
    *,
    runner_id: str,
    images: np.ndarray | Sequence[np.ndarray],
    pixel_size_um: float,
    **kwargs: object,
) -> SupervisedInferenceHandle:
    """Start supervised inference on one 2-D array or an ordered sequence of arrays on a
    daemon thread.

    Normalizes ``images`` to a tuple of arrays and forwards ``pixel_size_um`` (µm/px)
    and ``kwargs`` to ``run_supervised_inference_async``, returning a cancellable
    ``SupervisedInferenceHandle``.
    """

    import numpy as np

    from ciliascope.runtime.inference_dispatch import run_supervised_inference_async

    if isinstance(images, np.ndarray):
        normalized: tuple[np.ndarray, ...] = (images,)
    else:
        normalized = tuple(np.asarray(image) for image in images)
    return run_supervised_inference_async(
        runner_id=runner_id,
        images=normalized,
        pixel_size_um=pixel_size_um,
        **kwargs,  # type: ignore[arg-type]
    )


__all__ = ["run_inference_on_arrays_async"]
