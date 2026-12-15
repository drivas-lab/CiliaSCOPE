"""Multiple-testing correction for cohort hypothesis families."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ciliascope.contracts.validators import require_text
from ciliascope.contracts.analysis_families import AnalysisIntent, AnalysisShape

MtcCorrectionMethod = Literal["holm", "bonferroni", "bh", "by"]
_STATSMODELS_METHOD: dict[MtcCorrectionMethod, str] = {
    "holm": "holm",
    "bonferroni": "bonferroni",
    "bh": "fdr_bh",
    "by": "fdr_by",
}


@dataclass(frozen=True)
class MultipleTestingInput:
    """A raw p-value with a hypothesis ID unique within its correction family."""

    hypothesis_id: str
    mtc_family_id: str
    p_value: float


@dataclass(frozen=True)
class MultipleTestingResult:
    """Raw and adjusted p-values and the rejection decision at the family’s alpha."""

    hypothesis_id: str
    mtc_family_id: str
    raw_p_value: float
    adjusted_p_value: float
    reject: bool
    correction_method: MtcCorrectionMethod
    alpha: float
    reference_api: str


def default_mtc_method_for(
    intent: AnalysisIntent,
    shape: AnalysisShape,
) -> MtcCorrectionMethod:
    """Use Holm for confirmatory scalars and Benjamini–Hochberg for exploratory scalars.
    Correlated positions along a profile use Benjamini–Yekutieli for either intent.
    """

    if shape == "pointwise_profile":
        return "by"
    if shape != "scalar_family":
        raise ValueError("shape must be 'scalar_family' or 'pointwise_profile'")
    if intent == "confirmatory":
        return "holm"
    if intent == "exploratory":
        return "bh"
    raise ValueError("intent must be 'confirmatory' or 'exploratory'")


def adjust_p_values(
    p_values: Sequence[float] | np.ndarray,
    *,
    method: MtcCorrectionMethod,
    alpha: float = 0.05,
    hypothesis_ids: Sequence[str] | None = None,
    mtc_family_id: str | None = None,
) -> tuple[MultipleTestingResult, ...]:
    """Adjust one family in input order. Supply ``mtc_family_id`` explicitly. Omitted
    hypothesis IDs become ``h0``, ``h1``, …
    """

    # Importing the result types alone need not load statsmodels.
    from statsmodels.stats.multitest import multipletests

    p_array = _p_value_array(p_values)
    _validate_alpha(alpha)
    method_name = _statsmodels_method(method)
    if mtc_family_id is None:
        raise ValueError("mtc_family_id must be provided explicitly")
    family_id = require_text(mtc_family_id, "mtc_family_id")
    ids = _hypothesis_ids(hypothesis_ids, n_values=p_array.size)
    reject, adjusted_p, _, _ = multipletests(
        p_array,
        alpha=float(alpha),
        method=method_name,
    )
    adjusted = _p_value_array(adjusted_p)
    return tuple(
        MultipleTestingResult(
            hypothesis_id=ids[index],
            mtc_family_id=family_id,
            raw_p_value=float(p_array[index]),
            adjusted_p_value=float(adjusted[index]),
            reject=bool(reject[index]),
            correction_method=method,
            alpha=float(alpha),
            reference_api=(
                "statsmodels.stats.multitest.multipletests"
                f"(method='{method_name}')"
            ),
        )
        for index in range(p_array.size)
    )


def adjust_p_values_by_family(
    records: Sequence[MultipleTestingInput],
    *,
    method_by_family: Mapping[str, MtcCorrectionMethod],
    alpha_by_family: Mapping[str, float] | None = None,
) -> tuple[MultipleTestingResult, ...]:
    """Correct each family separately and return results in input order. Every family
    needs a method. Alpha defaults to 0.05 per family. Both mappings reject unknown
    families.
    """

    if not records:
        raise ValueError("no p-values were provided")
    grouped: dict[str, list[tuple[int, MultipleTestingInput]]] = defaultdict(list)
    for index, record in enumerate(records):
        _validate_record(record)
        grouped[record.mtc_family_id].append((index, record))
    family_ids = set(grouped)
    _validate_family_config(method_by_family, family_ids=family_ids)
    if alpha_by_family is not None:
        _validate_alpha_config(alpha_by_family, family_ids=family_ids)

    output: list[MultipleTestingResult | None] = [None] * len(records)
    for family_id, family_records in grouped.items():
        if family_id not in method_by_family:
            raise ValueError(f"missing correction method for MTC family {family_id!r}")
        method = method_by_family[family_id]
        alpha = 0.05
        if alpha_by_family is not None and family_id in alpha_by_family:
            alpha = alpha_by_family[family_id]
        family_results = adjust_p_values(
            [record.p_value for _, record in family_records],
            method=method,
            alpha=alpha,
            hypothesis_ids=[record.hypothesis_id for _, record in family_records],
            mtc_family_id=family_id,
        )
        for (original_index, _), result in zip(
            family_records,
            family_results,
            strict=True,
        ):
            output[original_index] = result

    if any(result is None for result in output):
        raise RuntimeError("multiple-testing correction did not produce all rows")
    return tuple(result for result in output if result is not None)


def _validate_record(record: MultipleTestingInput) -> None:
    if not isinstance(record, MultipleTestingInput):
        raise TypeError("records must contain MultipleTestingInput values")
    require_text(record.hypothesis_id, "hypothesis_id")
    require_text(record.mtc_family_id, "mtc_family_id")
    _validate_p_value(record.p_value)


def _validate_family_config(
    method_by_family: Mapping[str, MtcCorrectionMethod],
    *,
    family_ids: set[str],
) -> None:
    for family_id, method in method_by_family.items():
        family = require_text(family_id, "mtc_family_id")
        if family not in family_ids:
            raise ValueError(f"unknown MTC family {family!r} in correction methods")
        _statsmodels_method(method)


def _validate_alpha_config(
    alpha_by_family: Mapping[str, float],
    *,
    family_ids: set[str],
) -> None:
    for family_id, alpha in alpha_by_family.items():
        family = require_text(family_id, "mtc_family_id")
        if family not in family_ids:
            raise ValueError(f"unknown MTC family {family!r} in correction alphas")
        _validate_alpha(alpha)


def _p_value_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("p_values must be non-empty one-dimensional values")
    for value in array:
        _validate_p_value(float(value))
    return array


def _validate_p_value(value: float) -> None:
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError("p_values must be finite values between 0 and 1")


def _validate_alpha(alpha: float) -> None:
    if not isinstance(alpha, int | float):
        raise TypeError("alpha must be a real number")
    if not math.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in the open interval (0, 1)")


def _statsmodels_method(method: MtcCorrectionMethod) -> str:
    if method not in _STATSMODELS_METHOD:
        raise ValueError("method must be 'holm', 'bonferroni', 'bh', or 'by'")
    return _STATSMODELS_METHOD[method]


def _hypothesis_ids(
    hypothesis_ids: Sequence[str] | None,
    *,
    n_values: int,
) -> tuple[str, ...]:
    if hypothesis_ids is None:
        return tuple(f"h{index}" for index in range(n_values))
    ids = tuple(require_text(value, "hypothesis_id") for value in hypothesis_ids)
    if len(ids) != n_values:
        raise ValueError("hypothesis_ids length must match p_values")
    if len(set(ids)) != len(ids):
        raise ValueError("hypothesis_ids must be unique within a correction call")
    return ids
