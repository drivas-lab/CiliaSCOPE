"""Semantic layer transactions for napari viewer mutation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Any

from ciliascope_napari.shared.layers.points import set_sliced_layer_data


class LayerTransaction(StrEnum):
    """Named reasons for mutating the napari layer list."""

    USER_LAYER_EDIT = "user_layer_edit"
    SAMPLE_RETIREMENT = "sample_retirement"
    SAMPLE_LOAD = "sample_load"
    WORKING_COPY_RESTORE = "working_copy_restore"
    READER_LAYER_ADOPTION = "reader_layer_adoption"
    TRANSIENT_OVERLAY = "transient_overlay"

    @classmethod
    def coerce(cls, value: LayerTransaction | str) -> LayerTransaction:
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError as exc:
            allowed = ", ".join(item.value for item in cls)
            raise ValueError(
                f"Unknown layer transaction {value!r}; expected one of: {allowed}"
            ) from exc


class ViewerLayerController:
    """Own programmatic napari layer-list and active-layer writes.

    The controller is intentionally narrow. It keeps transaction context
    available while layer-list events emit, so lifecycle subscribers can
    distinguish sample teardown from reader adoption or transient overlay churn.
    """

    def __init__(
        self,
        viewer: Any,
        *,
        interaction_controller: Any | None = None,
        default_owner_id: str = "annotate_selection",
    ) -> None:
        self.viewer = viewer
        self._interaction_controller = interaction_controller
        self._default_owner_id = default_owner_id
        self._transaction_stack: list[LayerTransaction] = []
        self._reason_stack: list[str] = []

    @property
    def current_transaction(self) -> LayerTransaction | None:
        return self._transaction_stack[-1] if self._transaction_stack else None

    @property
    def current_reason(self) -> str:
        return self._reason_stack[-1] if self._reason_stack else ""

    @property
    def interaction_controller(self) -> Any | None:
        return self._interaction_controller

    def set_active_layer(
        self,
        layer: Any,
        *,
        mode: str | None = None,
        selected_label: int | None = None,
        owner_id: str | None = None,
        reason: str = "",
    ) -> Any:
        self._assert_active_write_allowed(
            layer, owner_id=owner_id, reason=reason or "set active layer"
        )
        if selected_label is not None:
            self.set_selected_label(
                layer, selected_label, owner_id=owner_id, reason=reason
            )
        if mode is not None:
            self.set_layer_mode(layer, mode, owner_id=owner_id, reason=reason)
        self.viewer.layers.selection.active = layer
        return layer

    def set_layer_mode(
        self,
        layer: Any,
        mode: str,
        *,
        owner_id: str | None = None,
        reason: str = "",
    ) -> Any:
        self._assert_active_write_allowed(
            layer, owner_id=owner_id, reason=reason or "set layer mode"
        )
        layer.mode = mode
        return layer

    def set_selected_label(
        self,
        layer: Any,
        label: int,
        *,
        owner_id: str | None = None,
        reason: str = "",
    ) -> Any:
        self._assert_active_write_allowed(
            layer, owner_id=owner_id, reason=reason or "set selected label"
        )
        layer.selected_label = int(label)
        return layer

    def _add_layer(
        self,
        kind: str,
        data: Any,
        *,
        name: Any,
        transaction: LayerTransaction | str,
        role: str | None = None,
        **kwargs: Any,
    ) -> Any:
        tx = LayerTransaction.coerce(transaction)
        reason = kwargs.pop("reason", "")
        if tx is LayerTransaction.TRANSIENT_OVERLAY:
            existing = self._live_overlay_layer(name, kind)
            if existing is not None:
                self._update_overlay_in_place(existing, kind, data, kwargs)
                self._annotate_layers(existing, transaction=tx, role=role)
                return existing
        adder = getattr(self.viewer, f"add_{kind}")
        with self._transaction(tx, reason):
            result = adder(data, name=name, **kwargs)
        self._annotate_layers(result, transaction=tx, role=role)
        return result

    def _live_overlay_layer(self, name: Any, kind: str) -> Any | None:
        """Return a live same-named, same-kind overlay layer, if any.

        A transient overlay is reconciled against the viewer by its stable
        name rather than by a consumer's cached reference: a napari ``removed``
        event during a sample reopen can null a consumer's handle while the
        layer is still in the viewer, so a blind re-add would stack a duplicate
        over the orphan. Adopting the live layer instead keeps exactly one
        overlay of that name.
        """
        try:
            layers = list(self.viewer.layers)
        except Exception:
            return None
        for layer in layers:
            if getattr(layer, "name", None) != name:
                continue
            if _layer_matches_kind(layer, kind):
                return layer
        return None

    @staticmethod
    def _update_overlay_in_place(
        layer: Any, kind: str, data: Any, visual_kwargs: dict[str, Any]
    ) -> None:
        """Refresh an adopted overlay's data and visuals without removal.

        ``data`` is assigned first: a napari Shapes layer rejects a per-shape
        property list (``edge_width``/``edge_color``/``face_color``) whose
        length does not match the current shape count, and assigning ``data``
        is what resizes the layer to the new count. Removal is deliberately
        avoided because it re-enters the ``removed``-event handler mid-refresh, the
        re-entrant cascade this reconciliation exists to prevent.

        Points and Vectors are re-sliced with the new data even while
        hidden, so the visual writes that follow do not read view indices
        left over from a longer data array.
        """
        if kind in ("points", "vectors"):
            set_sliced_layer_data(layer, data)
        else:
            layer.data = data
        for attr, value in visual_kwargs.items():
            setattr(layer, attr, value)

    def add_image_layer(
        self,
        data: Any,
        *,
        name: Any,
        transaction: LayerTransaction | str,
        **kwargs: Any,
    ) -> Any:
        return self._add_layer(
            "image", data, name=name, transaction=transaction, **kwargs
        )

    def add_labels_layer(
        self,
        data: Any,
        *,
        name: str,
        transaction: LayerTransaction | str,
        schema_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return self._add_layer(
            "labels",
            data,
            name=name,
            transaction=transaction,
            role=schema_id,
            **kwargs,
        )

    def add_points_layer(
        self,
        data: Any,
        *,
        name: str,
        transaction: LayerTransaction | str,
        **kwargs: Any,
    ) -> Any:
        return self._add_layer(
            "points", data, name=name, transaction=transaction, **kwargs
        )

    def add_shapes_layer(
        self,
        data: Any,
        *,
        name: str,
        transaction: LayerTransaction | str,
        **kwargs: Any,
    ) -> Any:
        return self._add_layer(
            "shapes", data, name=name, transaction=transaction, **kwargs
        )

    def add_vectors_layer(
        self,
        data: Any,
        *,
        name: str,
        transaction: LayerTransaction | str,
        **kwargs: Any,
    ) -> Any:
        return self._add_layer(
            "vectors", data, name=name, transaction=transaction, **kwargs
        )

    def adopt_existing_layer(
        self,
        layer: Any,
        *,
        transaction: LayerTransaction | str,
        role: str | None = None,
        reason: str | None = None,
    ) -> Any:
        self._annotate_layers(layer, transaction=transaction, role=role)
        if not _layer_in_layers(layer, self.viewer.layers):
            with self._transaction(
                transaction,
                reason
                if reason is not None
                else f"adopt {getattr(layer, 'name', '')}",
            ):
                self.viewer.layers.append(layer)
        return layer

    def remove_layer(
        self,
        layer_or_name: Any,
        *,
        transaction: LayerTransaction | str,
        reason: str = "",
        missing_ok: bool = True,
    ) -> Any | None:
        layer = self._resolve_layer(layer_or_name)
        if layer is None:
            if missing_ok:
                return None
            raise KeyError(layer_or_name)
        with self._transaction(transaction, reason):
            self.viewer.layers.remove(layer)
        return layer

    def clear_layers(
        self,
        *,
        transaction: LayerTransaction | str,
        preserve: tuple[Any, ...] = (),
        reason: str = "",
    ) -> tuple[Any, ...]:
        preserve_ids = {id(layer) for layer in preserve if not isinstance(layer, str)}
        preserve_names = {layer for layer in preserve if isinstance(layer, str)}
        removed: list[Any] = []
        for layer in tuple(self.viewer.layers):
            if (
                id(layer) in preserve_ids
                or getattr(layer, "name", None) in preserve_names
            ):
                continue
            with self._transaction(transaction, reason):
                self.viewer.layers.remove(layer)
            removed.append(layer)
        return tuple(removed)

    def set_visible(
        self,
        layer: Any,
        visible: bool,
        *,
        fallback_active_layer: Any | None = None,
        owner_id: str | None = None,
        reason: str = "",
    ) -> Any:
        layer.visible = bool(visible)
        if (
            not visible
            and self._active_layer() is layer
            and fallback_active_layer is not None
        ):
            self.set_active_layer(
                fallback_active_layer, owner_id=owner_id, reason=reason
            )
        return layer

    @contextmanager
    def _transaction(
        self, transaction: LayerTransaction | str, reason: str = ""
    ) -> Iterator[LayerTransaction]:
        tx = LayerTransaction.coerce(transaction)
        self._transaction_stack.append(tx)
        self._reason_stack.append(reason)
        try:
            yield tx
        finally:
            self._reason_stack.pop()
            self._transaction_stack.pop()

    def _resolve_layer(self, layer_or_name: Any) -> Any | None:
        if isinstance(layer_or_name, str):
            try:
                return self.viewer.layers[layer_or_name]
            except (KeyError, IndexError, TypeError, AttributeError):
                return None
        if _layer_in_layers(layer_or_name, self.viewer.layers):
            return layer_or_name
        return None

    def _active_layer(self) -> Any | None:
        try:
            return self.viewer.layers.selection.active
        except (AttributeError, RuntimeError, ReferenceError, TypeError):
            return None

    def _assert_active_write_allowed(
        self, layer: Any, *, owner_id: str | None, reason: str
    ) -> None:
        ctrl = self._interaction_controller
        if ctrl is None:
            return
        current_owner_id = getattr(ctrl, "current_owner_id", None)
        if owner_id is not None:
            if hasattr(ctrl, "is_owner") and ctrl.is_owner(owner_id):
                return
            raise RuntimeError(
                f"Layer write for owner {owner_id!r} rejected while "
                f"{current_owner_id!r} owns the canvas: {reason}"
            )
        if current_owner_id in {None, self._default_owner_id}:
            return
        spec = getattr(
            getattr(ctrl, "current_owner", None),
            "active_layer_spec",
            lambda: None,
        )()
        if spec is None or getattr(spec, "layer", None) is layer:
            return
        expected = getattr(getattr(spec, "layer", None), "name", None)
        actual = getattr(layer, "name", None)
        raise RuntimeError(
            f"Layer write rejected while {current_owner_id!r} owns the canvas; "
            f"expected active layer {expected!r}, requested {actual!r}: {reason}"
        )

    @staticmethod
    def _annotate_layers(
        layer_or_layers: Any, *, transaction: LayerTransaction | str, role: str | None
    ) -> None:
        tx = LayerTransaction.coerce(transaction)
        layers = (
            layer_or_layers
            if isinstance(layer_or_layers, list)
            else [layer_or_layers]
        )
        for layer in layers:
            metadata = getattr(layer, "metadata", None)
            if not isinstance(metadata, dict):
                try:
                    layer.metadata = {}
                    metadata = layer.metadata
                except Exception:
                    metadata = None
            if isinstance(metadata, dict):
                metadata["ciliascope_last_transaction"] = tx.value
                if role is not None:
                    metadata["ciliascope_role"] = role


def _unwrap_layer(layer: Any) -> Any:
    """Return the underlying layer behind napari's plugin-facing proxy.

    napari hands a dock widget its viewer wrapped in a ``PublicOnlyProxy``
    (a ``wrapt`` object proxy) and mints a fresh proxy on each layer
    access. A layer tracked through the proxy is therefore never ``is``
    the raw entry held in ``viewer.layers``, nor ``is`` a second proxy
    over the same layer. Comparing the unwrapped objects restores a
    stable identity. Raw layers have no ``__wrapped__`` attribute and pass
    through unchanged.
    """
    return getattr(layer, "__wrapped__", layer)


def _layer_matches_kind(layer: Any, kind: str) -> bool:
    """True when ``layer`` is a napari layer of the given ``add_<kind>`` family.

    Real napari layers expose ``_type_string`` (``"shapes"``, ``"points"``,
    ``"vectors"``, ...). The offscreen test stand-ins do not, so fall back to a
    class-name match (``_FakeShapesLayer`` carries ``shapes``).
    """
    type_string = getattr(layer, "_type_string", None)
    if isinstance(type_string, str):
        return type_string == kind
    return kind in type(layer).__name__.lower()


def _layer_in_layers(layer: Any, layers: Any) -> bool:
    target = _unwrap_layer(layer)
    try:
        for existing in layers:
            if _unwrap_layer(existing) is target:
                return True
    except Exception:
        return False
    return False
