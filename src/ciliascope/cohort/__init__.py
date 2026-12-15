"""Working state for an open folder of microscopy images.

A cohort associates the source folder with its experiment manifest and
per-field sample packages. The batch commands share the same package
layout. The workspace records measured runs for comparison.
"""
from __future__ import annotations

from ciliascope.cohort.experiment_identity import (
    cohort_output_dir_for,
    experiment_store_dir_for,
    initialize_experiment_manifest,
)
from ciliascope.cohort.session import CohortSession
from ciliascope.cohort.working_store import (
    CohortFieldSlot,
    CohortFieldStatus,
    CohortWorkingStore,
    ImageChannelLabels,
)

__all__ = [
    "CohortFieldSlot",
    "CohortFieldStatus",
    "CohortSession",
    "CohortWorkingStore",
    "ImageChannelLabels",
    "cohort_output_dir_for",
    "experiment_store_dir_for",
    "initialize_experiment_manifest",
]
