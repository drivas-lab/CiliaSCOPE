"""Public contract layer for modular datasets, jobs, models, and measurement runs.

Import convention: the aggregate contracts a caller constructs and serializes
(``SamplePackage``, ``DatasetManifest``, ``MeasurementProfile``,
``CohortManifest``, ``ModelProfileEntry``, and the like) are re-exported here and
imported as ``from ciliascope.contracts import X``. The vocabulary leaves (the
per-quantity column names and metric sets in ``measurement_output``, the
channel and mask-schema enums, the provenance predicates, the analysis-family
types) stay single-sourced in their own modules and are imported by module
path, as ``from ciliascope.contracts.measurement_output import ...``. The
fingerprint and atomic-write helpers live in ``serde`` and the field
validators in ``validators``; both are imported by module path from anywhere
in the package tree and neither is re-exported here. YAML files are read and
written through ``ciliascope.io.yaml_files``. Of the vocabulary
leaves, only three provenance predicates are also re-exported.
"""

from .analysis_endpoints import (
    AnalysisEndpointDeclaration,
    EndpointCapabilityRequest,
    get_analysis_endpoint_declaration,
)
from .analysis_families import (
    AnalysisFamily,
    ProjectLeadApprovalToken,
)
from .analysis_recipe import (
    AnalysisRecipe,
    EndpointRecipeBinding,
    RecipeVerificationBinding,
    validate_analysis_recipe_evidence,
)
from .cohort_manifest import (
    CohortManifest,
    CohortManifestRow,
    TopologyDisposition,
)
from .evaluation_records import (
    EvaluationRecord,
    evaluation_record_from_grouped_folds,
    load_evaluation_record,
    validate_evaluation_record_file,
)
from .experimental_hierarchy import (
    LEVEL_ROW_FIELDS,
    ExperimentalHierarchy,
    ExperimentalHierarchyLevel,
    RandomizationSpecification,
    validate_experimental_structure,
    validate_randomization,
)
from .measurement_profile import (
    ALL_QUANTITIES,
    CiliationEligibilityPolicy,
    LocalNucleusDensitySettings,
    MeasurementEstimator,
    MeasurementProfile,
)
from .measurement_run import (
    MeasurementArtifactSummary,
    MeasurementRunManifest,
    MeasurementRunSample,
    NucleusMeasurementIdentity,
)
from .measurement_status import (
    MeasurementPropertySummary,
    MeasurementQuantityStatus,
)
from .model_profiles import (
    ModelProfileEntry,
    ModelProfileRegistry,
    builtin_model_profile_registry,
)
from .model_releases import (
    ModelReleaseEntry,
    ModelReleaseManifest,
    load_model_release_manifest,
)
from .provenance import (
    is_iso_calendar_date,
    is_placeholder_provenance_text,
    is_unacceptable_annotator_identity,
)
from .sample_package import (
    BasalBodyAnnotation,
    CiliumPolyline,
    ImportedPredictionSource,
    ParentLink,
    SampleAnnotationStatus,
    SamplePackage,
)
from .sample_catalog import (
    DatasetEntry,
    DatasetManifest,
)
from .training_datasets import (
    SampleMetadataCatalog,
    SampleMetadataEntry,
    SplitAssignment,
    SplitManifest,
)

__all__ = [
    "ALL_QUANTITIES",
    "AnalysisEndpointDeclaration",
    "AnalysisFamily",
    "AnalysisRecipe",
    "BasalBodyAnnotation",
    "CiliationEligibilityPolicy",
    "CiliumPolyline",
    "CohortManifest",
    "CohortManifestRow",
    "DatasetEntry",
    "DatasetManifest",
    "EvaluationRecord",
    "ExperimentalHierarchy",
    "ExperimentalHierarchyLevel",
    "EndpointCapabilityRequest",
    "EndpointRecipeBinding",
    "ImportedPredictionSource",
    "is_iso_calendar_date",
    "is_placeholder_provenance_text",
    "is_unacceptable_annotator_identity",
    "LEVEL_ROW_FIELDS",
    "LocalNucleusDensitySettings",
    "MeasurementEstimator",
    "MeasurementArtifactSummary",
    "MeasurementPropertySummary",
    "MeasurementProfile",
    "MeasurementQuantityStatus",
    "MeasurementRunManifest",
    "MeasurementRunSample",
    "ModelProfileEntry",
    "ModelProfileRegistry",
    "ModelReleaseEntry",
    "ModelReleaseManifest",
    "NucleusMeasurementIdentity",
    "ProjectLeadApprovalToken",
    "RecipeVerificationBinding",
    "RandomizationSpecification",
    "ParentLink",
    "SampleAnnotationStatus",
    "SampleMetadataCatalog",
    "SampleMetadataEntry",
    "SamplePackage",
    "SplitAssignment",
    "SplitManifest",
    "TopologyDisposition",
    "builtin_model_profile_registry",
    "evaluation_record_from_grouped_folds",
    "get_analysis_endpoint_declaration",
    "load_evaluation_record",
    "load_model_release_manifest",
    "validate_evaluation_record_file",
    "validate_analysis_recipe_evidence",
    "validate_experimental_structure",
    "validate_randomization",
]
