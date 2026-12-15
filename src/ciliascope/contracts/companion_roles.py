"""Registry of semantic roles attached to companion masks.

Roles cover mask payloads only; channel semantics live in the marker
library. The module registers the five built-in roles at import: the
annotated ``nucleus`` mask, the raw ``cilium_predicted`` and
``nucleus_predicted`` model outputs, and the two
``*_imported_from_prediction`` workflow masks. Registration order is the
order :func:`list_companion_roles` reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PayloadKind = Literal["mask"]

_ROLE_KINDS: tuple[PayloadKind, ...] = ("mask",)


@dataclass(frozen=True)
class CompanionRole:
    """One named semantic role used by sample packages and the napari UI.

    ``predicted`` marks mask roles produced by a model-inference step
    rather than by a human annotator. Sample packages carrying a
    companion mask with a predicted role must also carry a matching
    entry in ``prediction_source_model_ids`` so the prediction on disk
    is traceable to the model that produced it.
    """

    role_id: str
    kind: PayloadKind
    schema_id: str | None
    description: str
    allowed_payload_kinds: tuple[PayloadKind, ...] | None = None
    predicted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError(
                f"role_id must be a non-empty string, got {self.role_id!r}"
            )
        if self.kind not in _ROLE_KINDS:
            raise ValueError(
                f"kind must be one of {_ROLE_KINDS}, got {self.kind!r}"
            )
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(
                f"description must be a non-empty string, got {self.description!r}"
            )
        allowed = (
            (self.kind,)
            if self.allowed_payload_kinds is None
            else tuple(self.allowed_payload_kinds)
        )
        if not allowed:
            raise ValueError("allowed_payload_kinds must not be empty")
        for payload_kind in allowed:
            if payload_kind not in _ROLE_KINDS:
                raise ValueError(
                    "allowed_payload_kinds entries must be one of "
                    f"{_ROLE_KINDS}, got {payload_kind!r}"
                )
        if self.kind not in allowed:
            raise ValueError(
                f"kind {self.kind!r} must be present in allowed_payload_kinds "
                f"{allowed!r}"
            )
        object.__setattr__(self, "allowed_payload_kinds", allowed)

        if self.schema_id is None:
            raise ValueError(
                f"mask role {self.role_id!r} requires a schema_id"
            )
        from ciliascope.contracts.mask_schemas import get_mask_schema

        try:
            get_mask_schema(self.schema_id)
        except KeyError as err:
            raise ValueError(
                "schema_id must be a registered mask schema, got "
                f"{self.schema_id!r}"
            ) from err

    def allows(self, payload_kind: PayloadKind) -> bool:
        return payload_kind in self.allowed_payload_kinds


_REGISTRY: dict[str, CompanionRole] = {}


def register_companion_role(role: CompanionRole) -> None:
    if role.role_id in _REGISTRY:
        raise ValueError(
            f"companion role {role.role_id!r} is already registered"
        )
    _REGISTRY[role.role_id] = role


def get_companion_role(role_id: str) -> CompanionRole:
    try:
        return _REGISTRY[role_id]
    except KeyError as err:
        known = sorted(_REGISTRY)
        raise KeyError(
            f"unknown companion role {role_id!r}; registered roles: {known}"
        ) from err


def list_companion_roles() -> tuple[CompanionRole, ...]:
    return tuple(_REGISTRY.values())


def validate_mask_role(role_id: str) -> None:
    role = get_companion_role(role_id)
    if not role.allows("mask"):
        raise ValueError(f"role {role_id!r} is not valid for companion masks")


def list_predicted_mask_role_ids() -> frozenset[str]:
    """Return the set of registered mask role ids marked as predicted."""
    return frozenset(
        role.role_id
        for role in _REGISTRY.values()
        if role.predicted and role.allows("mask")
    )


register_companion_role(
    CompanionRole(
        role_id="nucleus",
        kind="mask",
        schema_id="nucleus-instance",
        description=(
            "Nucleus instance mask carried alongside the primary cilium "
            "annotation."
        ),
    )
)

register_companion_role(
    CompanionRole(
        role_id="cilium_predicted",
        kind="mask",
        schema_id="cilium-instance",
        predicted=True,
        description=(
            "Unedited cilium instance mask produced by a model-inference "
            "run, carried alongside the annotator-corrected final mask "
            "so the annotator's edits can be reconstructed."
        ),
    )
)

register_companion_role(
    CompanionRole(
        role_id="nucleus_imported_from_prediction",
        kind="mask",
        schema_id="nucleus-instance",
        description=(
            "Annotator workflow mask marking nucleus prediction pixels "
            "accepted from a raw model prediction so refresh can preserve "
            "them without redefining the raw predicted companion."
        ),
    )
)

register_companion_role(
    CompanionRole(
        role_id="cilium_imported_from_prediction",
        kind="mask",
        schema_id="cilium-instance",
        description=(
            "Annotator workflow mask marking cilium prediction pixels "
            "accepted from a raw model prediction so refresh can preserve "
            "them without redefining the raw predicted companion."
        ),
    )
)

register_companion_role(
    CompanionRole(
        role_id="nucleus_predicted",
        kind="mask",
        schema_id="nucleus-instance",
        predicted=True,
        description=(
            "Unedited nucleus instance mask produced by a model-inference "
            "run, carried alongside the annotator-corrected final nucleus "
            "mask."
        ),
    )
)
