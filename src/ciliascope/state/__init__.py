"""Annotation state for one open sample.

Per-object masks and records are the source of truth for overlapping
instances. The sample also retains relationships, calibration, predictions,
review decisions and the changes needed for undo.
"""

from ciliascope.state.object_store import ObjectStore

__all__ = ["ObjectStore"]
