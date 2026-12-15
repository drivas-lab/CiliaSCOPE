"""Shell-side wiring for the corpus batch-operation dispatcher.

The corpus surface applies confirmation-gated batch operations across the
selected sample packages: assigning annotators and conditions (handled entirely
by the core :class:`BatchOpsDispatcher`), running cilium inference over a batch,
and exporting a finalized-package summary. The confirmation prompt needs a Qt
parent, so it lives here in the shell; the finalized-package CSV export is pure
package I/O and lives in the headless core (:func:`export_finalized_sample_csv`).
The Workbench builds its dispatcher through ``build_corpus_batch_ops``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qtpy.QtWidgets import QMessageBox, QWidget

from ciliascope.finalization import export_finalized_sample_csv
from ciliascope.datasets.package_batch_ops import BatchCallback, BatchOpsDispatcher


def build_corpus_batch_ops(
    *,
    parent: QWidget,
    workspace_root_provider: Callable[[], Path],
    inference_runner: BatchCallback,
) -> BatchOpsDispatcher:
    """Assemble the corpus batch-operation dispatcher for a host surface.

    ``parent`` owns the confirmation dialog; ``workspace_root_provider`` yields
    the current workspace root at export time so the CSV lands under the live
    workspace even after the user changes it; ``inference_runner`` drives batch
    cilium inference (the sequential per-package coordinator).
    """

    return BatchOpsDispatcher(
        confirm=lambda message: _confirm_batch_operation(parent, message),
        inference_runner=inference_runner,
        export_runner=lambda package_dirs: export_finalized_sample_csv(
            workspace_root_provider(), package_dirs
        ),
    )


def _confirm_batch_operation(parent: QWidget, message: str) -> bool:
    return (
        QMessageBox.question(
            parent,
            "Confirm batch operation",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        == QMessageBox.Yes
    )
