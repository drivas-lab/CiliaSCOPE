"""The two-condition comparison step of a manifest-driven analysis run.

One condition is compared with a reference condition using biological
replicates as units of inference. A panel compares every property in the
family. A canonical comparison estimates only the first property.
The step writes a long-form per-cilium table, a per-property comparison
table, a figure and a caption record.
"""

from __future__ import annotations

import csv
import math
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ciliascope.analysis.aggregation import (
    AggregationMetric,
    measurement_status_columns,
    outlier_status_policy_for_rows,
    refuse_undefined_mean,
    row_inclusion_for_metric,
)
from ciliascope.analysis.manifest_run.analysis_step import AnalysisStep, register
from ciliascope.analysis.cohort_loader import Cohort, CohortLoader, join_manifest_metadata
from ciliascope.analysis.design_estimability import assess_two_group_design
from ciliascope.analysis.plots.comparison import (
    render_comparison_figure,
    save_comparison_figure,
)
from ciliascope.analysis.result import InferentialResult
from ciliascope.analysis.service import run_canonical_analysis
from ciliascope.analysis.specification import (
    CanonicalAnalysisSpecification,
    ComparisonFamilySpecification,
    ComparisonMember,
    ConfidenceSpecification,
    EndpointAnalysisSpecification,
    IndependentTwoGroupDesign,
    canonical_endpoint_contract,
    is_canonical_endpoint,
)
from ciliascope.analysis.statistics.multiple_testing import (
    MultipleTestingInput,
    adjust_p_values_by_family,
)
from ciliascope.analysis.statistics.tests import welch_t_test
from ciliascope.analysis.study_design import study_design_request_from_manifest
from ciliascope.analysis.unit_means import unit_means
from ciliascope.contracts.analysis_endpoints import EndpointCapabilityRequest
from ciliascope.contracts.cohort_manifest import CohortManifest
from ciliascope.contracts.validators import require_text
from ciliascope.io.csv_tables import open_csv_table
from ciliascope.io.yaml_files import write_yaml

_LONG_FORM_COLUMNS = (
    "metric",
    "stratum",
    "value",
    "sample_id",
    "cilium_id",
    "condition",
    "biological_replicate_id",
)
_COMPARISON_COLUMNS = (
    "analysis_family_id",
    "property_name",
    "group_a",
    "group_b",
    "n_group_a",
    "n_group_b",
    "statistic_name",
    "statistic",
    "raw_p_value",
    "effect_size_name",
    "effect_size",
    "ci_low",
    "ci_high",
    "adjusted_p_value",
    "reference_api",
)
_SAFE_ARTIFACT_CHARS = frozenset(string.ascii_letters + string.digits + "_-")
_PER_CILIUM_CSV = "per_cilium.csv"
# The comparison step tests condition means over biological replicates. The
# admission check compares this against what the cohort actually randomized
# and refuses the run when they disagree, so it is a declaration rather than
# an assumption about the cohort.
_RANDOMIZED_UNIT = "biological_replicate_id"
# A canonical family carries one member here; the member id names the
# comparison within the family rather than the endpoint it measures.
_CANONICAL_MEMBER_ID = "primary"


@register("comparison")
@dataclass(frozen=True)
class ComparisonStep(AnalysisStep):
    """Compare two conditions across biological replicates. Name each property in the
    family once. The step ID doubles as the output filename stem.
    """

    analysis_family_id: str
    property_names: tuple[str, ...]
    reference_condition: str
    condition: str
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        require_text(self.analysis_family_id, "analysis_family_id")
        require_text(self.reference_condition, "reference_condition")
        require_text(self.condition, "condition")
        if self.condition == self.reference_condition:
            raise ValueError("condition and reference_condition must differ")
        if isinstance(self.property_names, str) or not isinstance(
            self.property_names,
            Sequence,
        ):
            raise TypeError("property_names must be a non-empty sequence")
        property_names = tuple(require_text(item, "property_names") for item in self.property_names)
        if not property_names:
            raise ValueError("property_names must be non-empty")
        if len(set(property_names)) != len(property_names):
            raise ValueError("property_names must be unique")
        object.__setattr__(self, "property_names", property_names)
        if not isinstance(self.confidence_level, int | float):
            raise TypeError("confidence_level must be a real number")
        if not 0.0 < float(self.confidence_level) < 1.0:
            raise ValueError("confidence_level must lie in (0, 1)")
        object.__setattr__(self, "confidence_level", float(self.confidence_level))

    def run(self, context: Mapping[str, Any]) -> dict[str, object]:
        """Write tables, figures and a caption for condition minus reference. Only the
        two specified conditions may be present. Report excluded measurements by
        group and reject partial outlier_status columns.

        If all endpoints are canonical, estimate only the first on its declared
        scale. Otherwise use the whole panel so all p-values share one family
        adjustment. Give each eligible cilium equal weight within a replicate and use
        two-sided Welch tests with at least two replicates per group.
        """
        manifest = context.get("manifest")
        if not isinstance(manifest, CohortManifest):
            raise TypeError("comparison step requires a CohortManifest context")
        family = manifest.analyses_by_family.get(self.analysis_family_id)
        if family is None:
            raise ValueError(f"unknown analysis family {self.analysis_family_id!r}")
        family_properties = set(family.properties)
        step_properties = set(self.property_names)
        unknown_properties = step_properties - family_properties
        if unknown_properties:
            raise ValueError(
                "property_names must be declared by the analysis family: "
                f"{sorted(unknown_properties)}"
            )
        if step_properties != family_properties:
            raise ValueError(
                "comparison step must cover the complete analysis family: "
                f"{sorted(family_properties)}"
            )
        refuse_undefined_mean(self.property_names)
        if (
            family.requires_reference_condition
            and self.reference_condition != manifest.reference_condition
        ):
            raise ValueError("reference_condition must match the cohort manifest")
        _validate_manifest_conditions(
            manifest,
            reference_condition=self.reference_condition,
            condition=self.condition,
        )

        tables_dir = _context_path(context, "tables_dir")
        figures_dir = _context_path(context, "figures_dir")
        captions_dir = _context_path(context, "captions_dir")
        artifact_stem = _artifact_stem(self.step_id)
        design = IndependentTwoGroupDesign(
            randomized_unit=_RANDOMIZED_UNIT,
            reference_condition=self.reference_condition,
            condition=self.condition,
        )
        admission = assess_two_group_design(
            study_design=study_design_request_from_manifest(manifest),
            manifest=manifest,
            design=design,
        )
        if admission.status != "admitted":
            raise ValueError(f"{admission.reason_code}: {admission.detail}")

        canonical_route = all(is_canonical_endpoint(name) for name in self.property_names)
        if canonical_route:
            cohort = CohortLoader().load_verified(
                manifest,
                EndpointCapabilityRequest(self.property_names[0]),
            )
            source_rows = cohort.per_cilium_rows
        else:
            source_rows = _manifest_rows(manifest, self.property_names)
        rows, excluded = _compared_measurements(source_rows, self.property_names)

        long_form_path = tables_dir / f"{artifact_stem}_per_cilium_long.csv"
        comparison_table_path = tables_dir / f"{artifact_stem}_comparison_per_metric.csv"
        figure_stem = f"{artifact_stem}_comparison"
        caption_path = captions_dir / f"{figure_stem}.yaml"
        _write_long_form_csv(long_form_path, rows)

        if canonical_route:
            comparison_rows = self._canonical_comparison_rows(cohort, family.mtc_method)
        else:
            comparison_rows = self._panel_comparison_rows(rows, family.mtc_method)
        _write_comparison_csv(comparison_table_path, comparison_rows)
        figure = render_comparison_figure(comparison_rows)
        try:
            for suffix in ("svg", "pdf", "png"):
                save_comparison_figure(figure, figures_dir / f"{figure_stem}.{suffix}")
        finally:
            plt.close(figure.figure)
        write_yaml(
            caption_path,
            {
                "table": comparison_table_path.name,
                "figure": f"{figure_stem}.svg",
                "analysis_family_id": self.analysis_family_id,
                "reference_condition": self.reference_condition,
                "condition": self.condition,
                "unit_of_inference": "biological_replicate_mean",
                "test": "Welch t-test",
                "estimand": (
                    "declared canonical endpoint" if canonical_route else "per-replicate mean"
                ),
                "multiple_testing": family.mtc_method,
                "excluded_measurements": _exclusion_record(excluded),
            },
        )
        return {
            "comparison_table": f"tables/{comparison_table_path.name}",
            "per_cilium_long_table": f"tables/{long_form_path.name}",
            "comparison_figure": f"figures/{figure_stem}.svg",
            "comparison_caption": f"captions/{caption_path.name}",
        }

    def _canonical_comparison_rows(
        self,
        cohort: Cohort,
        adjustment_method: str,
    ) -> tuple[dict[str, object], ...]:
        """One row per member, estimated by the endpoint's declared estimand."""

        endpoint_id = self.property_names[0]
        canonical = run_canonical_analysis(
            {endpoint_id: cohort},
            _canonical_specification(self, adjustment_method),
        ).result_for_member(_CANONICAL_MEMBER_ID)
        if not isinstance(canonical, InferentialResult):
            raise ValueError(f"{canonical.reason_code}: {canonical.detail}")
        return (
            {
                "analysis_family_id": self.analysis_family_id,
                "property_name": endpoint_id,
                "group_a": self.condition,
                "group_b": self.reference_condition,
                "n_group_a": canonical.groups[1].randomized_unit_count,
                "n_group_b": canonical.groups[0].randomized_unit_count,
                "statistic_name": "t",
                "statistic": canonical.statistic,
                "raw_p_value": canonical.p_value,
                "effect_size_name": "mean difference",
                "effect_size": canonical.estimate,
                "ci_low": canonical.confidence_interval[0],
                "ci_high": canonical.confidence_interval[1],
                "adjusted_p_value": canonical.adjusted_p_value,
                "reference_api": "closed-form Welch-Satterthwaite with scipy.stats.t",
            },
        )

    def _panel_comparison_rows(
        self,
        rows: tuple[dict[str, str], ...],
        adjustment_method: str,
    ) -> tuple[dict[str, object], ...]:
        """One row per panel property, each tested on per-replicate means.

        The correction is applied over the family as a whole after every
        member's raw p-value exists, which is why the members are estimated
        first and adjusted second.
        """

        raw_results = tuple(
            _comparison_for_property(
                rows,
                analysis_family_id=self.analysis_family_id,
                property_name=property_name,
                condition=self.condition,
                reference_condition=self.reference_condition,
                confidence_level=self.confidence_level,
            )
            for property_name in self.property_names
        )
        adjusted = adjust_p_values_by_family(
            tuple(
                MultipleTestingInput(
                    hypothesis_id=result["property_name"],
                    mtc_family_id=self.analysis_family_id,
                    p_value=result["raw_p_value"],
                )
                for result in raw_results
            ),
            method_by_family={self.analysis_family_id: adjustment_method},
        )
        adjusted_by_property = {
            result.hypothesis_id: result.adjusted_p_value for result in adjusted
        }
        return tuple(
            {
                **{
                    column: result[column]
                    for column in _COMPARISON_COLUMNS
                    if column != "adjusted_p_value"
                },
                "adjusted_p_value": adjusted_by_property[result["property_name"]],
            }
            for result in raw_results
        )


def _context_path(context: Mapping[str, Any], key: str) -> Path:
    value = context.get(key)
    if not isinstance(value, Path):
        raise TypeError(f"context {key!r} must be a Path")
    return value


def _artifact_stem(step_id: str) -> str:
    stem = require_text(step_id, "step_id")
    if any(char not in _SAFE_ARTIFACT_CHARS for char in stem):
        raise ValueError(
            "comparison step_id must contain only ASCII letters, digits, underscores, or hyphens"
        )
    return stem


def _validate_manifest_conditions(
    manifest: CohortManifest,
    *,
    reference_condition: str,
    condition: str,
) -> None:
    expected = {reference_condition, condition}
    observed = {sample.condition for sample in manifest.samples}
    missing = expected - observed
    if missing:
        raise ValueError(
            "comparison step requires both declared conditions; "
            f"missing {sorted(missing)}"
        )
    unexpected = observed - expected
    if unexpected:
        raise ValueError(
            "comparison step refuses unmodeled cohort conditions; "
            f"unexpected {sorted(unexpected)}"
        )


def _manifest_rows(
    manifest: CohortManifest,
    property_names: tuple[str, ...],
) -> tuple[dict[str, str], ...]:
    """Per-cilium rows of every cohort sample, joined to its manifest metadata.

    The panel route's source: the ``per_cilium.csv`` beside each row's
    measurement run manifest, with metadata attached by
    ``join_manifest_metadata`` as the verified loader attaches it, so both
    routes hand the row-inclusion pass rows of one shape.
    """

    output: list[dict[str, str]] = []
    for sample in manifest.samples:
        path = Path(sample.measurement_run_manifest_path).parent / _PER_CILIUM_CSV
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"sample_id", "cilium_id", *property_names}
            if not required.issubset(set(reader.fieldnames or ())):
                raise ValueError(f"{path} is missing required comparison columns")
            rows = tuple(dict(row) for row in reader)
        # The table names the image as its run measured it, which a cohort
        # drawn from several runs may key under another identity.
        for row in rows:
            if row["sample_id"] != sample.producer_sample_id:
                raise ValueError(f"{path} contains an unexpected sample_id")
        output.extend(join_manifest_metadata(sample, rows))
    return tuple(output)


def _compared_measurements(
    rows: tuple[dict[str, str], ...],
    property_names: tuple[str, ...],
) -> tuple[tuple[dict[str, str], ...], tuple[dict[str, str], ...]]:
    """Long-form included rows, sorted, and the excluded measurements, sorted.

    Eligibility is a property of the rows, so both routes share this one pass.
    Exclusion rather than refusal is explained in :meth:`ComparisonStep.run`.
    Raises ``ValueError`` when no row survives, or when every measurement of
    some property was excluded; a malformed row raises in
    ``row_inclusion_for_metric``.
    """

    outlier_status_policy_active = (
        outlier_status_policy_for_rows(rows) == "excluded_when_column_present"
    )
    output: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    for property_name in property_names:
        metric = AggregationMetric(property_name=property_name)
        status_columns = measurement_status_columns(metric)
        for row in rows:
            inclusion = row_inclusion_for_metric(
                row,
                metric,
                outlier_status_policy_active=outlier_status_policy_active,
                object_id_column="cilium_id",
                status_columns=status_columns,
            )
            sample_id = require_text(row["sample_id"], "sample_id")
            cilium_id = require_text(row["cilium_id"], "cilium_id")
            condition = require_text(row["condition"], "condition")
            if not inclusion.included:
                excluded.append(
                    {
                        "sample_id": sample_id,
                        "cilium_id": cilium_id,
                        "condition": condition,
                        "metric": property_name,
                        "status": inclusion.exclusion_status,
                        "reason_code": inclusion.exclusion_reason_code,
                    }
                )
                continue
            output.append(
                {
                    "metric": property_name,
                    "stratum": "all",
                    "value": _float_text(inclusion.value),
                    "sample_id": sample_id,
                    "cilium_id": cilium_id,
                    "condition": condition,
                    "biological_replicate_id": require_text(
                        row["biological_replicate_id"],
                        "biological_replicate_id",
                    ),
                }
            )
    if not output:
        if excluded:
            raise ValueError(
                "every cilium was excluded; a comparison with no surviving "
                "measurement is not a result"
            )
        raise ValueError("comparison step found no per-cilium rows")
    empty_metrics = sorted(set(property_names) - {row["metric"] for row in output})
    if empty_metrics:
        raise ValueError(
            f"every cilium was excluded for {empty_metrics}; a comparison "
            "with no surviving measurement is not a result"
        )
    return (
        _sorted_long_form(output),
        tuple(
            sorted(
                excluded,
                key=lambda row: (row["metric"], row["sample_id"], row["cilium_id"]),
            )
        ),
    )


def _exclusion_record(excluded: tuple[dict[str, str], ...]) -> dict[str, object]:
    """Summarize excluded measurements for the figure caption.

    Counts by condition, metric and reason (``reason_code``, else ``status``)
    come first, so differential exclusion between the arms is visible at a
    glance; every excluded measurement follows, so a reader can return to the
    exact object.
    """

    by_condition: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    by_metric: dict[str, int] = {}
    for entry in excluded:
        by_condition[entry["condition"]] = by_condition.get(entry["condition"], 0) + 1
        reason = entry["reason_code"] or entry["status"]
        by_reason[reason] = by_reason.get(reason, 0) + 1
        by_metric[entry["metric"]] = by_metric.get(entry["metric"], 0) + 1
    return {
        "total": len(excluded),
        "by_condition": dict(sorted(by_condition.items())),
        "by_metric": dict(sorted(by_metric.items())),
        "by_reason": dict(sorted(by_reason.items())),
        "measurements": [dict(entry) for entry in excluded],
    }


def _comparison_for_property(
    rows: tuple[dict[str, str], ...],
    *,
    analysis_family_id: str,
    property_name: str,
    condition: str,
    reference_condition: str,
    confidence_level: float,
) -> dict[str, object]:
    values_by_group = _replicate_means(
        rows,
        property_name=property_name,
        condition=condition,
        reference_condition=reference_condition,
    )
    condition_values = values_by_group[condition]
    reference_values = values_by_group[reference_condition]
    test = welch_t_test(
        property_name,
        analysis_family_id,
        reference_condition,
        reference_values,
        condition,
        condition_values,
        confidence_level=confidence_level,
    )
    effect_size = _required_test_value(test.mean_difference, "mean difference")
    ci_low = _required_test_value(test.ci_low, "confidence interval lower bound")
    ci_high = _required_test_value(test.ci_high, "confidence interval upper bound")
    if not ci_low <= effect_size <= ci_high:
        raise RuntimeError("Welch confidence interval does not contain mean difference")
    return {
        "analysis_family_id": analysis_family_id,
        "property_name": property_name,
        "group_a": condition,
        "group_b": reference_condition,
        "n_group_a": test.n_by_group[0],
        "n_group_b": test.n_by_group[1],
        "statistic_name": test.statistic_name,
        "statistic": test.statistic,
        "raw_p_value": test.p_value,
        "effect_size_name": "mean difference",
        "effect_size": effect_size,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "reference_api": test.reference_api,
    }


def _required_test_value(value: float | None, label: str) -> float:
    if value is None:
        raise ValueError(f"Welch t {label} is required for a comparison row")
    return float(value)


def _replicate_means(
    rows: tuple[dict[str, str], ...],
    *,
    property_name: str,
    condition: str,
    reference_condition: str,
) -> dict[str, np.ndarray]:
    """Reduce each biological replicate to the mean of its measurements.

    The panel route's reduction. Every included row of the property in either
    group counts; nothing is refused on the strength of an outcome or a
    variance. Replicates are ordered by id; fewer than two in a group raises
    ``ValueError``.
    """

    means = unit_means(
        (
            (row["condition"], row["biological_replicate_id"]),
            _finite_measurement(row["value"], property_name),
        )
        for row in rows
        if row["metric"] == property_name
        and row["condition"] in (condition, reference_condition)
    )
    output: dict[str, np.ndarray] = {}
    for group_name in (condition, reference_condition):
        replicate_values = [
            value for (group, _replicate), value in sorted(means.items()) if group == group_name
        ]
        if len(replicate_values) < 2:
            raise ValueError(
                f"comparison requires at least two biological replicates for {group_name!r}"
            )
        output[group_name] = np.asarray(replicate_values, dtype=np.float64)
    return output


def _canonical_specification(
    step: ComparisonStep,
    adjustment_method: str,
) -> CanonicalAnalysisSpecification:
    endpoint_id = step.property_names[0]
    reducer_id, unit_value_scale, contrast_scale = canonical_endpoint_contract(endpoint_id)
    return CanonicalAnalysisSpecification(
        endpoints=(
            EndpointAnalysisSpecification(
                endpoint_request=EndpointCapabilityRequest(endpoint_id),
                reducer_id=reducer_id,
                unit_value_scale=unit_value_scale,
                contrast_scale=contrast_scale,
            ),
        ),
        design=IndependentTwoGroupDesign(
            randomized_unit=_RANDOMIZED_UNIT,
            reference_condition=step.reference_condition,
            condition=step.condition,
        ),
        family=ComparisonFamilySpecification(
            family_id=step.analysis_family_id,
            members=(ComparisonMember(_CANONICAL_MEMBER_ID, endpoint_id),),
            adjustment_method=adjustment_method,
        ),
        confidence=ConfidenceSpecification(level=step.confidence_level),
    )


def _sorted_long_form(rows: list[dict[str, str]]) -> tuple[dict[str, str], ...]:
    return tuple(
        sorted(rows, key=lambda row: tuple(row[column] for column in _LONG_FORM_COLUMNS))
    )


def _write_long_form_csv(path: Path, rows: tuple[dict[str, str], ...]) -> None:
    with open_csv_table(path, _LONG_FORM_COLUMNS) as writer:
        writer.writerows({column: row[column] for column in _LONG_FORM_COLUMNS} for row in rows)


def _write_comparison_csv(
    path: Path,
    rows: tuple[dict[str, object], ...],
) -> None:
    with open_csv_table(path, _COMPARISON_COLUMNS) as writer:
        for row in rows:
            writer.writerow(
                {
                    column: (
                        _float_text(row[column])
                        if column
                        in {
                            "statistic",
                            "raw_p_value",
                            "effect_size",
                            "ci_low",
                            "ci_high",
                            "adjusted_p_value",
                        }
                        else row[column]
                    )
                    for column in _COMPARISON_COLUMNS
                }
            )


def _finite_measurement(value: object, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _float_text(value: object) -> str:
    return format(_finite_measurement(value, "value"), ".17g")


__all__ = ["ComparisonStep"]
