"""Selection and review of cilia and nuclei.

Cilia and nuclei can share numeric IDs. Component seeds therefore use
both target and ID. Listeners receive the selected IDs only when their
ordered tuple changes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType

from ciliascope.state.registry_arguments import label_id

_VALID_TARGETS = frozenset({"cilium", "nucleus"})
_MISSING = object()


@dataclass(frozen=True)
class SelectionSnapshotToken:
    """Frozen undo snapshot of ordered ``selected_ids``, ``(target, id) -> (row, col)``
    seed pixels, ``active_annotate_target``, and active review IDs.
    """

    selected_ids: tuple[int, ...]
    selected_instance_seeds_yx: Mapping[tuple[str, int], tuple[int, int]]
    active_annotate_target: str | None
    active_cilium_id: int | None
    active_nucleus_object_id: int | None


@dataclass(frozen=True)
class SelectionStateView:
    """Read-only view of ordered ``selected_ids``, ``(target, id) -> (row, col)`` seed
    pixels, ``active_annotate_target``, and active review IDs.
    """

    selected_ids: tuple[int, ...]
    selected_instance_seeds_yx: Mapping[tuple[str, int], tuple[int, int]]
    active_annotate_target: str | None
    active_cilium_id: int | None
    active_nucleus_object_id: int | None


@dataclass
class SelectionRegistry:
    """Current object selection, component seeds and review targets."""

    _selected_ids: tuple[int, ...] = ()
    _selected_instance_seeds_yx: dict[tuple[str, int], tuple[int, int]] = field(
        default_factory=dict
    )
    _active_annotate_target: str | None = None
    _active_cilium_id: int | None = None
    _active_nucleus_object_id: int | None = None
    _seeds_view: MappingProxyType | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _selected_ids_listeners: list[Callable[[tuple[int, ...]], None]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    @property
    def selected_ids(self) -> tuple[int, ...]:
        """Selected identifiers in selection order."""
        return self._selected_ids

    @property
    def selected_instance_seeds_yx(self) -> MappingProxyType:
        """Read-only map from type and ID to seed pixel."""
        if self._seeds_view is None:
            self._seeds_view = MappingProxyType(self._selected_instance_seeds_yx)
        return self._seeds_view

    @property
    def active_annotate_target(self) -> str | None:
        """Type currently selected for editing."""
        return self._active_annotate_target

    @property
    def active_cilium_id(self) -> int | None:
        """Cilium under review, if any."""
        return self._active_cilium_id

    @property
    def active_nucleus_object_id(self) -> int | None:
        """Nucleus under review, if any."""
        return self._active_nucleus_object_id

    def view(self) -> SelectionStateView:
        """Current selection and review identifiers in a frozen view."""
        return SelectionStateView(
            selected_ids=self._selected_ids,
            selected_instance_seeds_yx=self.selected_instance_seeds_yx,
            active_annotate_target=self._active_annotate_target,
            active_cilium_id=self._active_cilium_id,
            active_nucleus_object_id=self._active_nucleus_object_id,
        )

    def has_selection(self) -> bool:
        """Whether any instance IDs are selected."""
        return bool(self._selected_ids)

    def selected_set(self) -> set[int]:
        """Copy of the selected IDs without order."""
        return set(self._selected_ids)

    def seed_for(
        self, target: str, instance_id: int
    ) -> tuple[int, int] | None:
        """Return the ``(row, col)`` seed pixel for ``(target, instance_id)``, or
        ``None`` if absent.
        """
        return self._selected_instance_seeds_yx.get(
            (_coerce_target(target), label_id(instance_id, "instance_id"))
        )

    def set_active_target(self, target: str | None) -> None:
        """Set or clear ``active_annotate_target`` (``"cilium"``, ``"nucleus"``, or
        ``None``) without altering selected IDs.
        """
        self._active_annotate_target = _coerce_optional_target(target)

    def arm_target(self, target: str) -> None:
        """Set ``active_annotate_target`` to ``"cilium"`` or ``"nucleus"`` and clear
        selections, seeds, and active review IDs.
        """
        self._active_annotate_target = _coerce_target(target)
        self._replace_selection_state(
            selected_ids=(),
            seeds={},
            active_cilium_id=None,
            active_nucleus_object_id=None,
        )

    def clear_selection(self, *, clear_target: bool = False) -> None:
        """Clear selected IDs, seeds, and active review IDs, and also clear
        ``active_annotate_target`` when ``clear_target=True``.
        """
        if clear_target:
            self._active_annotate_target = None
        self._replace_selection_state(
            selected_ids=(),
            seeds={},
            active_cilium_id=None,
            active_nucleus_object_id=None,
        )

    def replace_selection(
        self,
        target: str,
        selected_ids: Iterable[int],
        *,
        seed_yx_by_id: Mapping[int, tuple[int, int]] | None = None,
        active_instance_id: int | None = None,
        active_annotate_target: str | None | object = _MISSING,
    ) -> None:
        """Replace selected IDs (deduplicated in first-appearance order), seeds, and
        active review ID (defaulting to the last selected ID) for ``"cilium"`` or
        ``"nucleus"``, optionally updating or clearing ``active_annotate_target``.

        Raises ``ValueError`` on unknown target, nonpositive ID, or an active ID or
        seed key outside ``selected_ids``.
        """
        coerced_target = _coerce_target(target)
        ids = _coerce_selected_ids(selected_ids)
        seeds = _seed_mapping_for_ids(coerced_target, seed_yx_by_id or {}, ids)
        active_id = (
            _coerce_optional_instance_id(active_instance_id, "active_instance_id")
            if active_instance_id is not None
            else (ids[-1] if ids else None)
        )
        if active_id is not None and active_id not in ids:
            raise ValueError("active_instance_id must be present in selected_ids")
        if active_annotate_target is not _MISSING:
            self._active_annotate_target = _coerce_optional_target(
                active_annotate_target
            )
        self._replace_selection_for_target(coerced_target, ids, seeds, active_id)

    def select_one(
        self,
        target: str,
        instance_id: int,
        *,
        seed_yx: tuple[int, int] | None = None,
        active_annotate_target: str | None | object = _MISSING,
    ) -> None:
        """Select a single ``"cilium"`` or ``"nucleus"`` instance as active with
        optional ``(row, col)`` ``seed_yx`` and optional ``active_annotate_target``
        update.
        """
        instance = label_id(instance_id, "instance_id")
        seed_map = {instance: seed_yx} if seed_yx is not None else {}
        self.replace_selection(
            target,
            (instance,),
            seed_yx_by_id=seed_map,
            active_instance_id=instance,
            active_annotate_target=active_annotate_target,
        )

    def toggle_one(
        self, target: str, instance_id: int, *, seed_yx: tuple[int, int] | None = None
    ) -> None:
        """Add or remove ``instance_id`` (and its target-specific seed) in
        ``selected_ids``, activating the last remaining ID for ``target``.
        """
        coerced_target = _coerce_target(target)
        instance = label_id(instance_id, "instance_id")
        current = self._selected_ids
        seeds = dict(self._selected_instance_seeds_yx)
        if instance in current:
            next_ids = tuple(value for value in current if value != instance)
            seeds.pop((coerced_target, instance), None)
        else:
            next_ids = current + (instance,)
            if seed_yx is not None:
                seeds[(coerced_target, instance)] = _coerce_seed(seed_yx, "seed_yx")
        active_id = next_ids[-1] if next_ids else None
        self._replace_selection_for_target(coerced_target, next_ids, seeds, active_id)

    def remove_one(self, target: str, instance_id: int) -> None:
        """Remove ``instance_id`` and its target-specific seed from the selection,
        activating the last remaining ID for ``target``.
        """
        coerced_target = _coerce_target(target)
        instance = label_id(instance_id, "instance_id")
        next_ids = tuple(value for value in self._selected_ids if value != instance)
        seeds = dict(self._selected_instance_seeds_yx)
        seeds.pop((coerced_target, instance), None)
        active_id = next_ids[-1] if next_ids else None
        self._replace_selection_for_target(coerced_target, next_ids, seeds, active_id)

    def record_seed(self, target: str, instance_id: int, row: int, col: int) -> None:
        """Store integer ``(row, col)`` seed pixel for ``(target, instance_id)``."""
        key = (
            _coerce_target(target),
            label_id(instance_id, "instance_id"),
        )
        seeds = dict(self._selected_instance_seeds_yx)
        seeds[key] = (
            _coerce_coordinate(row, "row"),
            _coerce_coordinate(col, "col"),
        )
        self._replace_seeds(seeds)

    def clear_seeds_for_target(self, target: str) -> None:
        """Remove all component seeds belonging to ``"cilium"`` or ``"nucleus"``."""
        coerced_target = _coerce_target(target)
        self._replace_seeds({
            key: seed
            for key, seed in self._selected_instance_seeds_yx.items()
            if key[0] != coerced_target
        })

    def clear_seeds_for_ids(self, target: str, instance_ids: Iterable[int]) -> None:
        """Remove component seeds for ``instance_ids`` under ``target``."""
        coerced_target = _coerce_target(target)
        ids = {
            label_id(instance_id, "instance_ids")
            for instance_id in instance_ids
        }
        if not ids:
            return
        self._replace_seeds({
            key: seed
            for key, seed in self._selected_instance_seeds_yx.items()
            if not (key[0] == coerced_target and key[1] in ids)
        })

    def prune_seeds(self, live_ids_by_target: Mapping[str, Iterable[int]]) -> None:
        """Keep only seeds whose ``(target, id)`` appears in ``live_ids_by_target``.
        Omitted targets lose all their seeds.
        """
        live: dict[str, set[int]] = {}
        for raw_target, raw_ids in live_ids_by_target.items():
            target = _coerce_target(raw_target)
            live[target] = {
                label_id(instance_id, "live_ids")
                for instance_id in raw_ids
            }
        self._replace_seeds({
            key: seed
            for key, seed in self._selected_instance_seeds_yx.items()
            if key[0] in live and key[1] in live[key[0]]
        })

    def set_active_cilium(self, cilium_id: int | None) -> None:
        """Set ``active_cilium_id`` (clearing ``active_nucleus_object_id`` when
        non-``None``), or clear only ``active_cilium_id`` when ``None``.
        """
        self._active_cilium_id = _coerce_optional_instance_id(cilium_id, "cilium_id")
        if self._active_cilium_id is not None:
            self._active_nucleus_object_id = None

    def set_active_nucleus_object(self, nucleus_id: int | None) -> None:
        """Set ``active_nucleus_object_id`` (clearing ``active_cilium_id`` when
        non-``None``), or clear only ``active_nucleus_object_id`` when ``None``.
        """
        self._active_nucleus_object_id = _coerce_optional_instance_id(
            nucleus_id, "nucleus_id"
        )
        if self._active_nucleus_object_id is not None:
            self._active_cilium_id = None

    def select_cilium_for_review(
        self, cilium_id: int, *, seed_yx: tuple[int, int] | None = None
    ) -> None:
        """Clear ``active_annotate_target`` and select a single cilium with optional
        ``(row, col)`` ``seed_yx``.
        """
        self._active_annotate_target = None
        self.select_one("cilium", cilium_id, seed_yx=seed_yx)

    def select_nucleus_for_review(
        self, nucleus_id: int, *, seed_yx: tuple[int, int] | None = None
    ) -> None:
        """Clear ``active_annotate_target`` and select a single nucleus with optional
        ``(row, col)`` ``seed_yx``.
        """
        self._active_annotate_target = None
        self.select_one("nucleus", nucleus_id, seed_yx=seed_yx)

    def record_snapshot(self) -> SelectionSnapshotToken:
        """Capture selection and review IDs along with a shallow copy of the seed
        mapping.
        """
        return SelectionSnapshotToken(
            selected_ids=self._selected_ids,
            selected_instance_seeds_yx=dict(self._selected_instance_seeds_yx),
            active_annotate_target=self._active_annotate_target,
            active_cilium_id=self._active_cilium_id,
            active_nucleus_object_id=self._active_nucleus_object_id,
        )

    def restore_snapshot(self, token: SelectionSnapshotToken) -> None:
        """Validate and restore selection, seeds, editing target, and review IDs from
        ``token``. Raises ``TypeError`` or ``ValueError`` on invalid token, targets,
        seeds, or IDs.
        """
        snapshot = _coerce_snapshot_token(token)
        seeds = _coerce_seed_mapping(snapshot.selected_instance_seeds_yx)
        self._active_annotate_target = _coerce_optional_target(
            snapshot.active_annotate_target
        )
        self._replace_selection_state(
            selected_ids=_coerce_selected_ids(snapshot.selected_ids),
            seeds=seeds,
            active_cilium_id=_coerce_optional_instance_id(
                snapshot.active_cilium_id, "active_cilium_id"
            ),
            active_nucleus_object_id=_coerce_optional_instance_id(
                snapshot.active_nucleus_object_id, "active_nucleus_object_id"
            ),
        )

    def add_selected_ids_listener(
        self, callback: Callable[[tuple[int, ...]], None]
    ) -> None:
        """Subscribe ``callback`` once to receive the ordered ``selected_ids`` tuple
        whenever it changes.
        """
        if callback not in self._selected_ids_listeners:
            self._selected_ids_listeners.append(callback)

    def remove_selected_ids_listener(
        self, callback: Callable[[tuple[int, ...]], None]
    ) -> None:
        """Unsubscribe ``callback`` if registered (no-op if absent)."""
        self._selected_ids_listeners = [
            existing
            for existing in self._selected_ids_listeners
            if existing != callback
        ]

    def _replace_selection_for_target(
        self,
        target: str,
        selected_ids: tuple[int, ...],
        seeds: dict[tuple[str, int], tuple[int, int]],
        active_instance_id: int | None,
    ) -> None:
        if target == "cilium":
            self._replace_selection_state(
                selected_ids=selected_ids,
                seeds=seeds,
                active_cilium_id=active_instance_id,
                active_nucleus_object_id=None,
            )
            return
        self._replace_selection_state(
            selected_ids=selected_ids,
            seeds=seeds,
            active_cilium_id=None,
            active_nucleus_object_id=active_instance_id,
        )

    def _replace_selection_state(
        self,
        *,
        selected_ids: tuple[int, ...],
        seeds: dict[tuple[str, int], tuple[int, int]],
        active_cilium_id: int | None,
        active_nucleus_object_id: int | None,
    ) -> None:
        previous_ids = self._selected_ids
        self._selected_ids = selected_ids
        self._selected_instance_seeds_yx = seeds
        self._seeds_view = None
        self._active_cilium_id = active_cilium_id
        self._active_nucleus_object_id = active_nucleus_object_id
        if previous_ids != selected_ids:
            self._notify_selected_ids_changed()

    def _replace_seeds(self, seeds: dict[tuple[str, int], tuple[int, int]]) -> None:
        self._selected_instance_seeds_yx = seeds
        self._seeds_view = None

    def _notify_selected_ids_changed(self) -> None:
        for callback in tuple(self._selected_ids_listeners):
            callback(self._selected_ids)


def _coerce_target(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"target must be str, got {type(value).__name__}")
    if value not in _VALID_TARGETS:
        raise ValueError(f"target must be 'cilium' or 'nucleus', got {value!r}")
    return value


def _coerce_optional_target(value: object) -> str | None:
    if value is None:
        return None
    return _coerce_target(value)


def _coerce_optional_instance_id(value: object, name: str) -> int | None:
    if value is None:
        return None
    return label_id(value, name)


def _coerce_selected_ids(values: Iterable[int]) -> tuple[int, ...]:
    selected: list[int] = []
    for value in values:
        coerced = label_id(value, "selected_ids")
        if coerced not in selected:
            selected.append(coerced)
    return tuple(selected)


def _coerce_coordinate(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    return int(value)


def _coerce_seed(value: tuple[int, int], name: str) -> tuple[int, int]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be a (row, col) tuple")
    row, col = value
    return (_coerce_coordinate(row, f"{name}.row"), _coerce_coordinate(col, f"{name}.col"))


def _seed_mapping_for_ids(
    target: str,
    seed_yx_by_id: Mapping[int, tuple[int, int]],
    selected_ids: tuple[int, ...],
) -> dict[tuple[str, int], tuple[int, int]]:
    seeds: dict[tuple[str, int], tuple[int, int]] = {}
    selected = set(selected_ids)
    for raw_id, raw_seed in seed_yx_by_id.items():
        instance_id = label_id(raw_id, "seed_yx_by_id")
        if instance_id not in selected:
            raise ValueError("seed_yx_by_id keys must be present in selected_ids")
        seeds[(target, instance_id)] = _coerce_seed(raw_seed, "seed_yx")
    return seeds


def _coerce_seed_mapping(
    seeds: Mapping[tuple[str, int], tuple[int, int]]
) -> dict[tuple[str, int], tuple[int, int]]:
    coerced: dict[tuple[str, int], tuple[int, int]] = {}
    for raw_key, raw_seed in seeds.items():
        if not isinstance(raw_key, tuple) or len(raw_key) != 2:
            raise TypeError("seed keys must be (target, instance_id) tuples")
        target, instance_id = raw_key
        coerced[(_coerce_target(target), label_id(instance_id, "seed key"))] = (
            _coerce_seed(raw_seed, "seed")
        )
    return coerced


def _coerce_snapshot_token(token: SelectionSnapshotToken) -> SelectionSnapshotToken:
    if not isinstance(token, SelectionSnapshotToken):
        raise TypeError(
            f"token must be SelectionSnapshotToken, got {type(token).__name__}"
        )
    return token
