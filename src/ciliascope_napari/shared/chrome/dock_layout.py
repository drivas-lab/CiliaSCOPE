"""Qt layout helpers shared by dock sections."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractSpinBox,
    QFormLayout,
    QLabel,
    QLayout,
    QSizePolicy,
    QWidget,
)


def allow_narrow_width(widget: QWidget) -> None:
    """Let a dock child shrink to the scroll area's viewport width."""

    policy = widget.sizePolicy()
    policy.setHorizontalPolicy(QSizePolicy.Ignored)
    widget.setSizePolicy(policy)
    widget.setMinimumWidth(0)


def zero_margins(layout: QLayout) -> QLayout:
    """Remove layout margins for dock children nested inside an outer frame."""

    layout.setContentsMargins(0, 0, 0, 0)
    return layout


def configure_wrapping_label(label: QLabel) -> QLabel:
    """Make a label wrap and shrink inside the narrow napari dock."""

    label.setWordWrap(True)
    allow_narrow_width(label)
    return label


def configure_dock_form(form: QFormLayout) -> QFormLayout:
    """Apply the standard wrapping form behavior used inside dock groups."""

    zero_margins(form)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return form


def center_spinbox(spin: QAbstractSpinBox) -> None:
    """Center the editable numeric text in a spinbox."""

    spin.setAlignment(Qt.AlignCenter)


def make_subsection_caption(
    text: str, parent: QWidget | None = None
) -> QLabel:
    """Return a QLabel styled as a sub-section caption.

    Sub-section captions name a cluster of rows inside a single top-level
    bordered QGroupBox, standing in for a nested border so the hierarchy
    reads without one. They sit one rank below the section header in weight
    and size, and inherit color and metrics from the dock stylesheet's
    ``QLabel[subsection_caption="true"]`` rule.
    """

    label = QLabel(text, parent)
    label.setProperty("subsection_caption", True)
    label.setWordWrap(True)
    allow_narrow_width(label)
    return label
