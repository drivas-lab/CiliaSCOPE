"""Canonical scientific identity for loaded portable validation contracts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import yaml

_MEMBER_STATUS_MATRIX: dict[str, object] = {
    "precedence": [
        "invalid_identity",
        "unavailable_endpoint",
        "unsupported_topology",
        "invalid_unit_membership",
        "insufficient_eligible_units",
        "empty_endpoint",
        "zero_spread",
        "non_estimable_design",
        "method_guardrail",
        "ready",
    ],
    "observed_service_lanes": ["canonical_two_group", "multigroup"],
    "state_consequences": {
        state: {
            "receipt_valid": False,
            "descriptive_export_allowed": False,
            "inference_allowed": False,
        }
        for state in (
            "package_identity",
            "post_freeze_duplicates",
            "stale_profile_or_source",
            "independent_check_mismatch",
            "partial_transaction",
        )
    }
    | {
        state: {
            "receipt_valid": True,
            "descriptive_export_allowed": True,
            "inference_allowed": False,
        }
        for state in (
            "unsupported_topology",
            "insufficient_eligible_units",
            "zero_spread",
            "empty_endpoint",
            "non_estimable_design",
        )
    }
    | {
        "calibration_cell_failure": {
            "receipt_valid": True,
            "matching_operating_profile_claim_allowed": False,
            "other_operating_profile_claims_unchanged": True,
        }
    },
    "service_outcomes": {
        "unavailable_endpoint": {
            "canonical_two_group": {
                "status": "refused",
                "reason_code": "group_endpoint_unavailable",
            },
            "multigroup": {
                "status": "refused",
                "reason_code": "group_endpoint_unavailable",
            },
        },
        "unsupported_topology": {
            "canonical_two_group": {
                "status": "refused",
                "reason_code": "unsupported_randomization",
            },
            "multigroup": {
                "status": "refused",
                "reason_code": "unsupported_randomization",
            },
        },
        "invalid_unit_membership": {
            "canonical_two_group": {
                "status": "invalid",
                "reason_code": "randomization_unit_mismatch",
            },
            "multigroup": {
                "status": "invalid",
                "reason_code": "randomization_unit_mismatch",
            },
        },
        "insufficient_eligible_units": {
            "canonical_two_group": {
                "status": "descriptive_only",
                "reason_code": "insufficient_randomized_units",
            },
            "multigroup": {
                "status": "descriptive_only",
                "reason_code": "insufficient_units",
            },
        },
        "empty_endpoint": {
            "canonical_two_group": {
                "status": "refused",
                "reason_code": "group_endpoint_unavailable",
            },
            "multigroup": {
                "status": "descriptive_only",
                "reason_code": "insufficient_units",
            },
        },
        "zero_spread": {
            "canonical_two_group": {
                "status": "descriptive_only",
                "reason_code": "degenerate_variance",
            },
            "multigroup": [
                {"status": "descriptive_only", "reason_code": "all_ties"},
                {
                    "status": "descriptive_only",
                    "reason_code": "zero_variance_group",
                },
                {
                    "status": "descriptive_only",
                    "reason_code": "zero_contrast_variance",
                },
            ],
        },
        "non_estimable_design": {
            "canonical_two_group": {
                "status": "refused",
                "reason_code": "separate_design_model_required",
            },
            "multigroup": {
                "status": "refused",
                "reason_code": "nonindependent_design",
            },
        },
        "method_guardrail": {
            "canonical_two_group": None,
            "multigroup": {
                "status": "refused",
                "reason_code": "count_model_required",
            },
        },
        "ready": {
            "canonical_two_group": {"status": "inferential", "reason_code": None},
            "multigroup": {"status": "inferential", "reason_code": None},
        },
    },
    "additional_public_reason_codes": {
        "invalid_unit_membership": [
            "duplicate_sample_id",
            "missing_randomized_unit",
            "randomized_unit_condition_conflict",
            "undeclared_source_sample",
            "declared_condition_absent",
            "reference_condition_mismatch",
        ],
        "method_guardrail": ["malformed_family", "invalid_input"],
    },
}

_REAL_DATA_VALIDATION_CONTRACT: dict[str, object] = {
    "schema_version": "ciliascope-analysis-real-data-validation-v1",
    "group_order": ["g0", "g1", "g2", "g3"],
    "two_group": {
        "group_ids": ["g0", "g2"],
        "contrast_orientation": "condition_minus_reference",
    },
    "multi_group": {
        "ordered_condition": False,
        "planned_contrasts": {
            "g1_vs_g0": [-1, 1, 0, 0],
            "g2_vs_g0": [-1, 0, 1, 0],
            "g3_vs_g0": [-1, 0, 0, 1],
        },
    },
    "endpoint_families": {
        "length": {
            "family_id": "validation:length:planned-v1",
            "endpoint_id": "length_um",
            "family_scope": "planned_reference_contrasts",
            "members": ["g1_vs_g0", "g2_vs_g0", "g3_vs_g0"],
        },
        "percent_ciliation": {
            "family_id": "validation:percent_ciliation:planned-v1",
            "endpoint_id": "percent_ciliated",
            "family_scope": "planned_reference_contrasts",
            "members": ["g1_vs_g0", "g2_vs_g0", "g3_vs_g0"],
        },
    },
    "topology": {
        "allowed_dispositions": [
            "verified_independent",
            "verified_blocked",
            "unverifiable",
        ],
        "independent_inference_dispositions": ["verified_independent"],
    },
    "member_status_matrix": _MEMBER_STATUS_MATRIX,
    "privacy": {
        "prohibited_public_key_patterns": [
            r"(^|_)sample_names?$",
            r"(^|_)(local|absolute)_paths?$",
            r"(^|_)(package|image|mask|content)_sha256$",
            r"(^|_)condition_labels?$",
            r"(^|_)real_(estimate|effect|result)s?$",
            r"(^|_)(p_value|pvalue)s?$",
            r"(^|_)(plot|figure)_(path|locator|uri)s?$",
        ],
        "biological_interpretation": "prohibited",
    },
}


def canonical_validation_contract_sha256(payload: Mapping[str, object]) -> str:
    """Hash a loaded contract independently of YAML formatting on disk."""

    if not isinstance(payload, Mapping):
        raise TypeError("validation contract payload must be a mapping")
    encoded = yaml.safe_dump(
        _expanded_loaded_value(payload),
        allow_unicode=True,
        default_flow_style=False,
        line_break="\n",
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_analysis_real_data_validation_contract(
    payload: Mapping[str, object],
) -> None:
    """Require the complete portable real-data validation contract."""

    if not isinstance(payload, Mapping):
        raise TypeError("validation contract payload must be a mapping")
    actual = _expanded_loaded_value(payload)
    difference = _first_contract_difference(
        actual,
        _REAL_DATA_VALIDATION_CONTRACT,
        "contract",
    )
    if difference is not None:
        raise ValueError(f"{difference}: does not match the registered portable contract")


def _expanded_loaded_value(value: object) -> object:
    """Copy a loaded YAML value without preserving anchor object identity."""

    if isinstance(value, Mapping):
        expanded: dict[str, object] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("validation contract mappings must use string keys")
            expanded[key] = _expanded_loaded_value(child)
        return expanded
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_expanded_loaded_value(child) for child in value]
    return value


def _first_contract_difference(actual: object, expected: object, path: str) -> str | None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return path
        actual_keys = set(actual)
        expected_keys = set(expected)
        unknown = sorted(actual_keys - expected_keys)
        if unknown:
            return f"{path}.{unknown[0]}"
        missing = sorted(expected_keys - actual_keys)
        if missing:
            return f"{path}.{missing[0]}"
        for key, expected_child in expected.items():
            difference = _first_contract_difference(
                actual[key],
                expected_child,
                f"{path}.{key}",
            )
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return path
        for index, (actual_child, expected_child) in enumerate(zip(actual, expected, strict=True)):
            difference = _first_contract_difference(
                actual_child,
                expected_child,
                f"{path}[{index}]",
            )
            if difference is not None:
                return difference
        return None
    if type(actual) is not type(expected) or actual != expected:
        return path
    return None


__all__ = [
    "canonical_validation_contract_sha256",
    "validate_analysis_real_data_validation_contract",
]
