"""Translate a comparison into the cohort manifest the analysis layer reduces and tests.

A comparison's images become manifest rows: each image is a field of view
nested in a biological replicate, the replicate is identified by group and
Replicate label, and the group is the condition.
"""

from __future__ import annotations

from collections.abc import Mapping

from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.contracts.analysis_endpoints import (
    EndpointCapabilityRequest,
    sole_request_for_endpoint,
)
from ciliascope.contracts.analysis_families import AnalysisFamily
from ciliascope.contracts.cohort_manifest import (
    CohortManifest,
    CohortManifestRow,
    TopologyDisposition,
)
from ciliascope.contracts.experimental_hierarchy import (
    ExperimentalHierarchy,
    ExperimentalHierarchyLevel,
    RandomizationSpecification,
)

from .project import AnalysisProject
from .run_folder import RunFolder


def replicate_unit_id(group: str, replicate: str) -> str:
    """Combine group and replicate labels for a cohort row.

    Parameters
    ----------
    group, replicate : str
        Group name and the replicate label within that group.

    Returns
    -------
    str
        ``"<group>/<replicate>"``. Matching across groups is declared
        separately by :attr:`~.project.ProjectSettings.replicates_matched`.
        The separator is unescaped, so labels containing slashes can
        make distinct pairs indistinguishable.
    """

    return f"{group}/{replicate}"


def cohort_sample_id(run_id: str, sample_id: str) -> str:
    """Identify a compared image by both its run and its sample name.

    Parameters
    ----------
    run_id, sample_id : str
        Run identifier and image name recorded by the run.

    Returns
    -------
    str
        The escaped identifiers joined by a single unescaped slash.

    Notes
    -----
    Two runs can measure images with the same name. To distinguish every
    pair, double each backslash and prefix each slash with a backslash
    in each part. The row also retains the original sample name.
    """

    return f"{_escaped(run_id)}/{_escaped(sample_id)}"


def _escaped(part: str) -> str:
    return part.replace("\\", "\\\\").replace("/", "\\/")


def endpoint_request_for(project: AnalysisProject, endpoint_id: str) -> EndpointCapabilityRequest:
    """Build the comparison's request for one endpoint.

    Parameters
    ----------
    project : AnalysisProject
        Comparison to analyze.
    endpoint_id : str
        Measurement family identifier.

    Returns
    -------
    EndpointCapabilityRequest
        The project's ciliation edge policy for ``percent_ciliated``, or
        :func:`~ciliascope.contracts.analysis_endpoints.sole_request_for_endpoint`
        for any other measurement.

    Raises
    ------
    TypeError
        If the endpoint identifier is not text.
    KeyError
        If the endpoint is unknown.
    ValueError
        If the identifier is blank or an endpoint other than percent
        ciliated needs an explicit choice of variant.
    """

    if endpoint_id == "percent_ciliated":
        return EndpointCapabilityRequest(
            endpoint_id=endpoint_id,
            ciliation_edge_policy=project.settings.ciliation_edge_policy,
        )
    return sole_request_for_endpoint(endpoint_id)


def derive_cohort_manifest(
    project: AnalysisProject,
    runs: Mapping[str, RunFolder],
    *,
    endpoint_id: str,
    include_assumed: bool = False,
) -> CohortManifest:
    """Nest fields within biological replicates for one exploratory scalar family. By
    default omit images without declared replicates. Including assumed replicates
    permits summaries but makes the design ineligible for inference. Mixed profiles
    require the saved profile files.
    """

    included = project.analyzed() if include_assumed else project.declared()
    rows: list[CohortManifestRow] = []
    used_runs: dict[str, RunFolder] = {}
    topology: dict[str, dict[str, str]] = {}
    assumed_present = False
    for image in included:
        run = runs[image.run_id]
        run_image = next(item for item in run.images if item.sample_id == image.sample_id)
        used_runs[image.run_id] = run
        replicate = image.summary_replicate
        assert image.group is not None and replicate is not None
        assumed_present = assumed_present or image.replicate_assumed
        unit_id = replicate_unit_id(image.group, replicate)
        key = cohort_sample_id(image.run_id, image.sample_id)
        rows.append(
            CohortManifestRow(
                sample_id=key,
                measured_sample_id=image.sample_id,
                package_dir=None,
                condition=image.group,
                biological_replicate_id=unit_id,
                measurement_run_manifest_path=run.run_manifest_path.resolve(),
                annotator=run_image.annotator,
            )
        )
        topology[key] = {
            "group": image.group,
            "replicate": replicate,
        }

    profile_groups: dict[str, list[str]] = {}
    profile_runs: dict[str, RunFolder] = {}
    for image in included:
        run = used_runs[image.run_id]
        if run.profile_fingerprint is None:
            raise ValueError(f"run {run.run_id!r} has no measurement profile fingerprint")
        profile_groups.setdefault(run.profile_fingerprint, []).append(
            cohort_sample_id(image.run_id, image.sample_id)
        )
        profile_runs.setdefault(run.profile_fingerprint, run)

    profile_fingerprint = None
    profile_path = None
    mixed = len(profile_groups) > 1
    profile_partition = None
    profile_paths = None
    if mixed:
        missing = next(
            (run for run in used_runs.values() if run.profile_path is None),
            None,
        )
        if missing is not None:
            raise ValueError(f"run {missing.run_id!r} has no measurement_profile.yaml")
        profile_partition = {key: tuple(value) for key, value in profile_groups.items()}
        profile_paths = {}
        for key in profile_groups:
            path = profile_runs[key].profile_path
            if path is None:
                raise ValueError(
                    f"run {profile_runs[key].run_id!r} has no measurement_profile.yaml"
                )
            profile_paths[key] = path.resolve()
    elif profile_groups:
        profile_fingerprint = next(iter(profile_groups))
        shared_run = profile_runs[profile_fingerprint]
        profile_path = (
            None if shared_run.profile_path is None else shared_run.profile_path.resolve()
        )

    source = (
        "compare_project_assumed_replicate" if assumed_present else "compare_project_declaration"
    )
    return CohortManifest(
        cohort_name=project.name,
        experimental_design="nested_biological_replicates",
        biological_unit_modality=None,
        analyses_by_family={
            "compare": AnalysisFamily(
                properties=(endpoint_id,),
                analysis_intent="exploratory",
                analysis_shape="scalar_family",
                mtc_method="bonferroni",
            )
        },
        samples=tuple(rows),
        hierarchy=ExperimentalHierarchy(
            (
                ExperimentalHierarchyLevel("fov", "sample_id"),
                ExperimentalHierarchyLevel("biological_replicate", "biological_replicate_id"),
            )
        ),
        randomization=RandomizationSpecification("biological_replicate"),
        topology_disposition=TopologyDisposition(
            status="unverifiable" if assumed_present else "verified_independent",
            reason_code=source,
            inference_eligible=not assumed_present,
            topology_receipt_semantic_sha256=fingerprint_payload(
                {"source": source, "sample_topology": topology}
            ),
        ),
        reference_condition=project.settings.reference_group,
        measurement_profile_fingerprint=profile_fingerprint,
        measurement_profile_path=profile_path,
        mixed_measurement_profile=mixed,
        profile_partition=profile_partition,
        profile_paths=profile_paths,
    )


__all__ = [
    "cohort_sample_id",
    "derive_cohort_manifest",
    "endpoint_request_for",
    "replicate_unit_id",
]
