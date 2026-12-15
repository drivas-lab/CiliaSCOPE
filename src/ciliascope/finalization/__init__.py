"""Finalization tier: the full finalize gate and what is built on finalized samples.

The record-level finalization checks live in :mod:`ciliascope.io`. The
remaining check, that every cilium in the primary mask is
centerline-extractable, traverses the cilium mask through the
measurement layer, and the annotated-data builder assembles a dataset
manifest from the datasets layer. Both compositions reach across io,
measurement, data and datasets, so they sit here rather than in pure io.

Around the gate: recoverable finalize and unfinalize transactions, split
metadata derived from and repaired against the sample id, and the import of a
delivered annotation sample as a finalized package. On top of it: the
annotated export that zips a workspace's finalized packages for transport
(:mod:`~ciliascope.finalization.annotated_export`), and the dataset curation
that takes finalized packages in, whether as annotator export zips or as a
folder of packages, and turns them into a dataset manifest.
"""

from .annotated_data import (
    AnnotatedDataBuildResult,
    AnnotatedDataDiscovery,
    build_annotated_data_folder,
    create_annotated_data_zip,
    discover_annotated_data_packages,
)
from .annotator_export_intake import (
    AnnotatorExportIntakeResult,
    IntakeSourceArchive,
    TrainingReadinessReport,
    build_training_readiness_report,
    archives_needing_a_lab_named,
    intake_annotator_export_zips,
)
from .finalized_packages import (
    FinalizedPackageVerdict,
    export_finalized_sample_csv,
    finalized_package_verdict,
    package_is_finalized,
    validate_finalized_sample_package,
    validate_frozen_finalized_sample_package,
    write_finalization_block,
    write_finalization_block_with_verified_package,
)
from .annotation_import import (
    AnnotationImportResult,
    import_annotation_sample,
)

__all__ = [
    "AnnotatedDataBuildResult",
    "AnnotatedDataDiscovery",
    "AnnotationImportResult",
    "AnnotatorExportIntakeResult",
    "FinalizedPackageVerdict",
    "IntakeSourceArchive",
    "TrainingReadinessReport",
    "build_annotated_data_folder",
    "build_training_readiness_report",
    "create_annotated_data_zip",
    "discover_annotated_data_packages",
    "export_finalized_sample_csv",
    "finalized_package_verdict",
    "import_annotation_sample",
    "archives_needing_a_lab_named",
    "intake_annotator_export_zips",
    "package_is_finalized",
    "validate_finalized_sample_package",
    "validate_frozen_finalized_sample_package",
    "write_finalization_block",
    "write_finalization_block_with_verified_package",
]
