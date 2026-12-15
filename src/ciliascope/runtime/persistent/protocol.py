"""Wire-format constants for the persistent supervised-inference IPC.

The persistent inference parent and child both need to agree on the
file names that make up a per-request directory. Defining those names
in their own dependency-free module keeps the parent's import surface
clean: importing :mod:`ciliascope.runtime.persistent.child`
from the parent would drag ``tifffile`` and the rest of the inference
stack into the parent process at module-load time, which the parent
does not need.

Both sides import from here.
"""

from __future__ import annotations

REQUEST_FILE_NAME = "request.yaml"
LABELS_FILE_NAME = "labels.ome.tif"
CHILD_RESULT_FILE_NAME = "child_result.yaml"
CANCEL_FILE_NAME = "cancel"


__all__ = [
    "CANCEL_FILE_NAME",
    "CHILD_RESULT_FILE_NAME",
    "LABELS_FILE_NAME",
    "REQUEST_FILE_NAME",
]
