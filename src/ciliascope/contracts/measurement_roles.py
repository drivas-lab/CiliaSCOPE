"""Declarative per-channel measurement-role bindings.

A ``MeasurementRoleBinding`` names a measurement a declared channel (selected
by ``marker_id``) performs against a target geometry. It is the general form of
the per-marker ``BasalBodyRecipe`` precedent, extended to reference object
geometry. The numerical work lives in ``ciliascope.numerics``; this contract
only names the channel, the geometry, and the parameters. Target geometry is
referenced through a closed selector over the two persisted object types and
their derivations, never an object class, the seam that keeps this layer
independent of the frozen two-type object contract.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Literal

from ciliascope.knowledge.markers import MarkerLibrary, bundled_marker_library

from .serde import ContractMixin
from .validators import require_non_empty_text

GeometrySelector = Literal[
    "nucleus-mask",
    "cilium-centerline",
    "cilium-boundary",
    "cilium-mask",
]

GEOMETRY_SELECTORS: tuple[str, ...] = (
    "nucleus-mask",
    "cilium-centerline",
    "cilium-boundary",
    "cilium-mask",
)


_ROLE_BINDING_KEYS = frozenset({"role_kind", "marker_id", "geometry", "parameters", "version"})


class UnreadProfileSetting(ValueError):
    """A measurement profile sets a key this version of CiliaSCOPE does not read."""

    def __init__(self, keys: str) -> None:
        self.keys = keys
        super().__init__(f"The measurement profile {self.clause}.")

    @property
    def clause(self) -> str:
        """The refusal as a clause whose subject is the profile."""

        return (
            f"sets {self.keys}, which this version of CiliaSCOPE does not read; "
            "remove it or write a new profile"
        )


def refuse_unread_profile_settings(
    payload: Mapping[str, object],
    read: Collection[str],
    *,
    named: str = "{key}",
) -> None:
    """Refuse a measurement profile setting any key its reader does not read.

    A key the reader does not act on would be dropped and the profile measured
    as if it said nothing. ``named`` places each key in the profile for the
    person reading the refusal.
    """

    unread = sorted(str(key) for key in payload if key not in read)
    if unread:
        raise UnreadProfileSetting(
            " and ".join(named.format(key=key) for key in unread)
        )


@dataclass(frozen=True)
class MeasurementRoleBinding(ContractMixin):
    """Declarative binding of one measurement role to one declared channel.

    Attributes
    ----------
    role_kind : str
        An entry in the role-kind registry.
    marker_id : str
        Selects the channel on each sample by scanning that sample's channel
        assignments, as ``BasalBodyRecipe`` resolves its channel.
    geometry : GeometrySelector
        The target geometry, one of the closed ``GEOMETRY_SELECTORS``.
    parameters : dict[str, object]
        The exact dict the role executor receives. Copied at construction,
        so later mutation of the caller's dict cannot change the binding's
        identity.
    version : str
        A semver-like string a caller bumps when the binding's numerical
        contract changes. It has no default, because a silent default would
        hide a missing bump.
    """

    role_kind: str
    marker_id: str
    geometry: GeometrySelector
    parameters: dict[str, object]
    version: str

    def __post_init__(self) -> None:
        require_non_empty_text(self.role_kind, "role_kind")
        require_non_empty_text(self.marker_id, "marker_id")
        require_non_empty_text(self.version, "version")
        if self.geometry not in GEOMETRY_SELECTORS:
            raise ValueError(
                f"geometry must be one of {GEOMETRY_SELECTORS}, "
                f"got {self.geometry!r}"
            )
        if not isinstance(self.parameters, dict):
            raise TypeError(
                f"parameters must be a dict, got {type(self.parameters).__name__}"
            )
        for key in self.parameters:
            if not isinstance(key, str):
                raise TypeError(
                    f"parameters keys must be str, got {type(key).__name__}"
                )
        object.__setattr__(self, "parameters", dict(self.parameters))

    def to_dict(self) -> dict[str, object]:
        return {
            "role_kind": self.role_kind,
            "marker_id": self.marker_id,
            "geometry": self.geometry,
            "parameters": dict(self.parameters),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MeasurementRoleBinding:
        refuse_unread_profile_settings(
            payload, _ROLE_BINDING_KEYS, named="role_bindings.{key}"
        )
        raw_parameters = payload.get("parameters", {})
        if not isinstance(raw_parameters, Mapping):
            raise TypeError(
                f"parameters must be a mapping, got {type(raw_parameters).__name__}"
            )
        return cls(
            role_kind=str(payload["role_kind"]),
            marker_id=str(payload["marker_id"]),
            geometry=str(payload["geometry"]),  # type: ignore[arg-type]
            parameters=dict(raw_parameters),
            version=str(payload["version"]),
        )


@dataclass(frozen=True)
class RoleKind:
    """Registry descriptor for one measurement-role kind.

    Attributes
    ----------
    role_kind_id : str
        The id bindings name in ``role_kind``.
    accepted_geometries : tuple[str, ...]
        The closed subset of ``GEOMETRY_SELECTORS`` a binding of this kind
        may target.
    accepted_marker_categories : tuple[str, ...] | None
        The marker categories that may play the role, or ``None`` when any
        bindable marker may: a signal channel profiled along a geometry is
        not bound to one biological category.
    required_parameter_keys : tuple[str, ...]
        The parameter keys a binding of this kind must supply. A missing key
        is a misconfiguration, not something to fill with a default.
    """

    role_kind_id: str
    accepted_geometries: tuple[str, ...]
    accepted_marker_categories: tuple[str, ...] | None
    required_parameter_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        require_non_empty_text(self.role_kind_id, "role_kind_id")
        for geometry in self.accepted_geometries:
            if geometry not in GEOMETRY_SELECTORS:
                raise ValueError(
                    f"RoleKind.accepted_geometries entry {geometry!r} is not a "
                    f"known geometry selector {GEOMETRY_SELECTORS}"
                )


_ROLE_KIND_REGISTRY: dict[str, RoleKind] = {}


def register_role_kind(kind: RoleKind) -> None:
    """Register a role kind, refusing to overwrite an existing id.

    A duplicate id would let a later registration silently redefine which
    geometries and parameters a role kind accepts, so it raises instead.
    """

    if kind.role_kind_id in _ROLE_KIND_REGISTRY:
        raise ValueError(
            f"role kind {kind.role_kind_id!r} is already registered"
        )
    _ROLE_KIND_REGISTRY[kind.role_kind_id] = kind


def get_role_kind(role_kind_id: str) -> RoleKind:
    """Return the registered role kind, raising ``KeyError`` if unknown."""

    return _ROLE_KIND_REGISTRY[role_kind_id]


def validate_role_binding(
    binding: MeasurementRoleBinding,
    *,
    library: MarkerLibrary | None = None,
) -> None:
    """Validate a binding against its registered role kind and marker library.

    Raises ``KeyError`` when the binding names an unregistered role kind, and
    ``ValueError`` when the binding targets a geometry the kind does not
    accept, omits a parameter key the kind requires, selects a marker the
    library does not know or has marked non-bindable, or, when the kind
    restricts marker categories, selects a marker whose category is outside
    that set.

    ``library`` defaults to the bundled core marker library, matching the
    basal-body recipe registry, which validates against the core scope with no
    sample in hand; marker existence and bindability are library properties,
    not sample properties. Pass a merged library to validate a binding against
    user- or cohort-scoped markers when that scope is known.
    """

    kind = validate_role_binding_shape(binding)
    resolved_library = bundled_marker_library() if library is None else library
    entry = resolved_library.get(binding.marker_id)
    if entry is None:
        raise ValueError(
            f"role binding references unknown marker_id {binding.marker_id!r}; "
            f"the marker library must register the marker before a binding "
            f"selects it"
        )
    if not entry.bindable:
        raise ValueError(
            f"role binding refuses to bind against non-bindable marker_id "
            f"{binding.marker_id!r}"
        )
    if (
        kind.accepted_marker_categories is not None
        and entry.category not in kind.accepted_marker_categories
    ):
        raise ValueError(
            f"role kind {binding.role_kind!r} accepts marker categories "
            f"{kind.accepted_marker_categories}, but marker "
            f"{binding.marker_id!r} has category {entry.category!r}"
        )


def validate_role_binding_shape(binding: MeasurementRoleBinding) -> RoleKind:
    """Validate a binding against its registered role kind, apart from the marker it names.

    Raises ``KeyError`` for an unregistered role kind and ``ValueError`` for
    a geometry the kind does not accept or a missing or unread parameter;
    returns the kind. Whether the marker exists, may be bound and is of a
    category the kind accepts depends on the library a sample is read with,
    which holds the lab's own markers and those its package carries
    (:func:`validate_role_binding` with that library). A measurement profile
    holds no sample, so it checks only this.
    """

    kind = get_role_kind(binding.role_kind)
    if binding.geometry not in kind.accepted_geometries:
        raise ValueError(
            f"role kind {binding.role_kind!r} accepts geometries "
            f"{kind.accepted_geometries}, got {binding.geometry!r}"
        )
    missing = [
        key for key in kind.required_parameter_keys if key not in binding.parameters
    ]
    if missing:
        raise ValueError(
            f"role kind {binding.role_kind!r} requires parameters "
            f"{kind.required_parameter_keys}; missing {sorted(missing)}"
        )
    refuse_unread_profile_settings(
        binding.parameters,
        kind.required_parameter_keys,
        named=f"parameters.{{key}} of the {binding.role_kind} role binding",
    )
    return kind


register_role_kind(
    RoleKind(
        role_kind_id="intensity_along_centerline",
        accepted_geometries=("cilium-centerline",),
        accepted_marker_categories=None,  # any bindable marker may be a signal
        required_parameter_keys=("radius_um", "endpoint_fraction", "end_window_um"),
    )
)
register_role_kind(
    RoleKind(
        # Reductions of a declared channel over the pixels of each cilium's
        # mask. No centerline and no parameters: the mask alone fixes which
        # pixels are read.
        role_kind_id="intensity_within_mask",
        accepted_geometries=("cilium-mask",),
        accepted_marker_categories=None,  # any bindable marker may be measured
        required_parameter_keys=(),
    )
)
register_role_kind(
    RoleKind(
        # A declared channel's local background, taken from a ring around
        # each cilium's mask, and its intensities with that background
        # subtracted. The four lengths fix the grown region, the ring and the
        # bins along the centerline; they are the profile's own for the
        # segmentation channel, so every channel of a cilium is measured over
        # the same pixels.
        role_kind_id="background_subtracted_intensity",
        accepted_geometries=("cilium-mask",),
        accepted_marker_categories=None,  # any bindable marker may be measured
        required_parameter_keys=("growth_um", "ring_gap_um", "ring_width_um", "bin_um"),
    )
)
