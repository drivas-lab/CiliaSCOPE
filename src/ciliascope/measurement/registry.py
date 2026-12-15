"""Module-level registry of concrete estimator builders.

Each measurable quantity is a slot that one or more estimator
implementations may register under. A builder is a callable that accepts
the parameter dict declared in a `MeasurementEstimator` and returns the
concrete estimator callable used at measurement time.

Registration declares the exact parameter keys an estimator accepts, and
`build_estimator` refuses a declaration whose parameters differ from them
before the builder runs: a missing key cannot be defaulted silently, and an
extra key would record provenance for a setting that execution ignores.

The registry fails closed on duplicate registrations so that a name
collision between two estimators cannot silently mask one of them. It
is module-level state; `clear_registry()` exists for test isolation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    NOT_MEASURED_ESTIMATOR_ID,
    MeasurementEstimator,
)
from ciliascope.errors import InputRefusal

# A builder takes the parameter payload declared in a
# `MeasurementEstimator` and returns the concrete estimator callable, whose
# signature is quantity-specific (a skeleton-path estimator takes a mask and
# returns an ordered path; a width estimator takes a path plus a mask and
# returns an array of widths) and is documented on each builder.
EstimatorBuilder = Callable[[dict], Callable]


@dataclass(frozen=True)
class EstimatorOutputSchema:
    """What a registered estimator writes and which parameters it takes.

    Attributes
    ----------
    scalar_columns : tuple[str, ...]
        Per-cilium scalar output columns.
    profile_columns : tuple[str, ...]
        Per-sample profile output columns; disjoint from ``scalar_columns``.
    parameter_keys : tuple[str, ...]
        The exact parameter names a profile must declare for the estimator.
    """

    scalar_columns: tuple[str, ...] = ()
    profile_columns: tuple[str, ...] = ()
    parameter_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class _EstimatorRegistration:
    builder: EstimatorBuilder
    schema: EstimatorOutputSchema


_REGISTRY: dict[tuple[str, str], _EstimatorRegistration] = {}


class UnregisteredEstimator(KeyError):
    """A profile names an estimator nothing is registered under for its quantity.

    The profile is refused rather than measured with some other estimator,
    which would measure the cilia differently from what it says. The sentence
    names the estimators the quantity has; ``not_measured`` is named only when
    no other estimator measures the quantity, since choosing it leaves the
    quantity out rather than correcting the profile.
    """

    def __init__(self, quantity: str, estimator_id: str) -> None:
        super().__init__(quantity, estimator_id)
        self.quantity = quantity
        self.estimator_id = estimator_id
        registered = sorted(_registered_ids(quantity))
        measuring = [
            registered_id
            for registered_id in registered
            if registered_id != NOT_MEASURED_ESTIMATOR_ID
        ]
        self.choices = tuple(measuring or registered)

    def __str__(self) -> str:
        opening = (
            f"the {self.quantity} estimator {self.estimator_id} is not one this "
            "version of CiliaSCOPE provides"
        )
        if not self.choices:
            return f"{opening}, nor any other {self.quantity} estimator"
        if len(self.choices) == 1:
            named = self.choices[0]
        else:
            named = f"one of {', '.join(self.choices[:-1])} or {self.choices[-1]}"
        return f"{opening}; name {named} for {self.quantity} in the profile"


def _registered_ids(quantity: str) -> Iterator[str]:
    for registered_quantity, estimator_id in _REGISTRY:
        if registered_quantity == quantity:
            yield estimator_id


def _registration(quantity: str, estimator_id: str) -> _EstimatorRegistration:
    try:
        return _REGISTRY[(quantity, estimator_id)]
    except KeyError:
        raise UnregisteredEstimator(quantity, estimator_id) from None


def register_estimator(
    quantity: str,
    estimator_id: str,
    builder: EstimatorBuilder,
    *,
    scalar_columns: tuple[str, ...] = (),
    profile_columns: tuple[str, ...] = (),
    parameter_keys: tuple[str, ...] = (),
) -> None:
    """Register a builder under ``(quantity, estimator_id)``.

    Parameters
    ----------
    quantity : str
        One of the measurable quantities.
    estimator_id : str
        Non-empty estimator name, unique within ``quantity``.
    builder : EstimatorBuilder
        Callable that takes the declared parameter dict and returns the
        estimator callable.
    scalar_columns : tuple[str, ...]
        Per-cilium scalar output columns.
    profile_columns : tuple[str, ...]
        Per-sample profile output columns.
    parameter_keys : tuple[str, ...]
        The exact set of parameter names the builder accepts;
        :func:`build_estimator` enforces it.

    Raises
    ------
    ValueError
        If ``quantity`` is not a measurable quantity, ``estimator_id`` is
        empty, the pair is already registered, or a column or parameter name
        is empty, repeated, or both a scalar and a profile column.
    """

    if quantity not in ALL_QUANTITIES:
        raise ValueError(
            f"quantity must be one of {ALL_QUANTITIES}, got {quantity!r}"
        )
    if not estimator_id:
        raise ValueError("estimator_id must be non-empty")
    key = (quantity, estimator_id)
    if key in _REGISTRY:
        raise ValueError(
            f"estimator_id {estimator_id!r} is already registered under "
            f"quantity {quantity!r}"
        )
    schema = _validated_output_schema(
        scalar_columns=scalar_columns,
        profile_columns=profile_columns,
        parameter_keys=parameter_keys,
    )
    _REGISTRY[key] = _EstimatorRegistration(builder=builder, schema=schema)


def build_estimator(estimator: MeasurementEstimator) -> Callable:
    """Resolve ``(estimator.quantity, estimator.estimator_id)`` to a callable.

    Parameters
    ----------
    estimator : MeasurementEstimator
        The profile's declaration; its parameters are checked against the
        registered parameter keys and then passed to the registered builder.

    Returns
    -------
    Callable
        The estimator callable the builder returns.

    Raises
    ------
    UnregisteredEstimator
        If nothing is registered for the pair.
    InputRefusal
        If the declared parameter keys differ from the registered ones.
    """

    registration = _registration(estimator.quantity, estimator.estimator_id)
    parameters = dict(estimator.parameters)
    _require_exact_parameter_keys(
        parameters,
        estimator_name=f"{estimator.quantity}/{estimator.estimator_id}",
        required_keys=registration.schema.parameter_keys,
    )
    return registration.builder(parameters)


def describe_estimator(quantity: str, estimator_id: str) -> EstimatorOutputSchema:
    """Return the declared output schema for a registered estimator.

    Parameters
    ----------
    quantity : str
        The measured quantity.
    estimator_id : str
        The estimator's name within ``quantity``.

    Returns
    -------
    EstimatorOutputSchema
        The columns and parameter keys declared at registration.

    Raises
    ------
    UnregisteredEstimator
        If nothing is registered for the pair.
    """

    return _registration(quantity, estimator_id).schema


def iter_registered(quantity: str | None = None) -> Iterator[tuple[str, str]]:
    """Yield registered ``(quantity, estimator_id)`` pairs.

    Parameters
    ----------
    quantity : str or None
        When given, only pairs for this quantity are yielded.

    Yields
    ------
    tuple[str, str]
        ``(quantity, estimator_id)`` in registration order.

    Raises
    ------
    ValueError
        If ``quantity`` is given and is not a measurable quantity.
    """

    if quantity is not None and quantity not in ALL_QUANTITIES:
        raise ValueError(
            f"quantity must be one of {ALL_QUANTITIES}, got {quantity!r}"
        )
    for registered_quantity, estimator_id in _REGISTRY.keys():
        if quantity is None or registered_quantity == quantity:
            yield registered_quantity, estimator_id


def clear_registry() -> None:
    """Drop every registered builder. Intended for test isolation."""

    _REGISTRY.clear()


def _require_exact_parameter_keys(
    parameters: dict,
    *,
    estimator_name: str,
    required_keys: tuple[str, ...],
) -> None:
    # The parameters are written by the person in a measurement profile, so a
    # refusal names the estimator and the parameters as the profile spells them.
    declared = set(parameters)
    required = set(required_keys)
    missing = sorted(required - declared)
    if missing:
        noun, pronoun = ("parameter", "it") if len(missing) == 1 else ("parameters", "them")
        raise InputRefusal(
            f"The {estimator_name} estimator needs the {noun} {', '.join(missing)}; "
            f"state {pronoun} in the measurement profile."
        )
    unexpected = sorted(declared - required)
    if unexpected:
        noun, pronoun = ("parameter", "it") if len(unexpected) == 1 else ("parameters", "them")
        raise InputRefusal(
            f"The {estimator_name} estimator does not take the {noun} "
            f"{', '.join(unexpected)}; remove {pronoun} from the measurement profile."
        )


def _validated_output_schema(
    *,
    scalar_columns,
    profile_columns,
    parameter_keys,
) -> EstimatorOutputSchema:
    scalar = tuple(scalar_columns)
    profile = tuple(profile_columns)
    parameters = tuple(parameter_keys)
    for name in (*scalar, *profile):
        if not isinstance(name, str) or not name:
            raise ValueError("output column names must be non-empty strings")
    for name in parameters:
        if not isinstance(name, str) or not name:
            raise ValueError("parameter names must be non-empty strings")
    if len(set(scalar)) != len(scalar):
        raise ValueError("scalar output column names must be unique")
    if len(set(profile)) != len(profile):
        raise ValueError("profile output column names must be unique")
    if len(set(parameters)) != len(parameters):
        raise ValueError("parameter names must be unique")
    overlap = set(scalar) & set(profile)
    if overlap:
        overlap_text = ", ".join(sorted(overlap))
        raise ValueError(
            "scalar and profile output columns must not overlap: "
            f"{overlap_text}"
        )
    return EstimatorOutputSchema(
        scalar_columns=scalar,
        profile_columns=profile,
        parameter_keys=parameters,
    )
