"""Comparison summary figures for cohort-level analyses."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ciliascope.analysis.plots._common import canonical_table, rows_from_mappings
from ciliascope.analysis.plots.style import OKABE_ITO_COLORS, apply_ciliascope_style
from ciliascope.contracts.validators import require_finite_float

_TEXT_FIELDS = (
    "analysis_family_id",
    "property_name",
    "group_a",
    "group_b",
    "effect_size_name",
)
_NUMERIC_FIELDS = ("effect_size", "ci_low", "ci_high", "adjusted_p_value")
_CANONICAL_HEADER = (*_TEXT_FIELDS, *_NUMERIC_FIELDS)
_REQUIRED_EXPORT_SUFFIXES = {".svg", ".pdf", ".png"}


@dataclass(frozen=True)
class ComparisonRow:
    """One validated comparison summary row.

    Attributes
    ----------
    analysis_family_id : str
        Analysis family identifier.
    property_name : str
        Property under comparison.
    group_a : str
        First group.
    group_b : str
        Second group.
    effect_size_name : str
        Effect measure shared by the table.
    effect_size : float
        Estimated effect.
    ci_low : float
        Lower confidence limit.
    ci_high : float
        Upper confidence limit.
    adjusted_p_value : float
        Adjusted p-value in (0, 1].
    """

    analysis_family_id: str
    property_name: str
    group_a: str
    group_b: str
    effect_size_name: str
    effect_size: float
    ci_low: float
    ci_high: float
    adjusted_p_value: float


@dataclass(frozen=True)
class ComparisonTable:
    """Deterministic comparison table used by rendered figures.

    Attributes
    ----------
    rows : tuple[ComparisonRow, ...]
        Validated comparisons in canonical order.
    table_sha256 : str
        SHA-256 of the UTF-8 table.
    """

    rows: tuple[ComparisonRow, ...]
    table_sha256: str


@dataclass(frozen=True)
class ComparisonFigure:
    """Rendered comparison figure plus the table it visualizes.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure.
    axes : dict[str, Axes]
        Panels named ``effect_size`` and ``adjusted_p``.
    table : ComparisonTable
        Validated comparisons shown.
    """

    figure: Figure
    axes: dict[str, Axes]
    table: ComparisonTable


def build_comparison_table(rows: Sequence[Mapping[str, object]]) -> ComparisonTable:
    """Validate comparison rows and compute a deterministic table hash.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        One mapping per comparison with all :class:`ComparisonRow` fields.

    Returns
    -------
    ComparisonTable
        Comparisons sorted by family, property, groups and effect name, with the
        digest of their canonical table.

    Raises
    ------
    TypeError
        The input is a single mapping, a row is not a mapping or a field has an
        invalid type.
    KeyError
        A required field is absent or ``None``.
    ValueError
        Rows are empty, fields are invalid, adjusted p lies outside (0, 1], a
        confidence interval fails to bracket its effect, a comparison repeats or
        effect names differ.
    """

    if not rows:
        raise ValueError("rows must be non-empty")
    if isinstance(rows, Mapping):
        raise TypeError("rows must be a sequence of row mappings")
    built = rows_from_mappings(
        rows,
        text_fields=_TEXT_FIELDS,
        numeric_fields=_NUMERIC_FIELDS,
        build=lambda fields: ComparisonRow(**fields),
    )
    # Checked in the order the caller supplied them, so the row an error names
    # is the first bad one they wrote rather than the first one that sorts.
    for row in built:
        _require_adjusted_p(row.adjusted_p_value)
        if not row.ci_low <= row.effect_size <= row.ci_high:
            raise ValueError("confidence interval must be ordered around effect_size")
    validated = tuple(sorted(built, key=_row_sort_key))
    _reject_duplicate_rows(validated)
    _require_single_effect_size_name(validated)
    canonical = _canonical_table(validated)
    return ComparisonTable(
        rows=validated,
        table_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


def render_comparison_figure(
    rows: Sequence[Mapping[str, object]],
) -> ComparisonFigure:
    """Render effect-size and adjusted-p-value comparison panels.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        One mapping per comparison with all :class:`ComparisonRow` fields.

    Returns
    -------
    ComparisonFigure
        Effects with confidence intervals alongside -log10(adjusted p) for each row,
        plus the validated table.

    Raises
    ------
    TypeError
        The input is a single mapping, a row is not a mapping or a field has an
        invalid type.
    KeyError
        A required field is absent or ``None``.
    ValueError
        The comparisons fail :func:`build_comparison_table` validation.
    """

    table = build_comparison_table(rows)
    effect_label = table.rows[0].effect_size_name
    apply_ciliascope_style(column_width="double", aspect_ratio=0.68)
    fig, axes_array = plt.subplots(
        1,
        2,
        sharey=True,
        gridspec_kw={"width_ratios": [2.0, 1.0]},
        constrained_layout=True,
    )
    axes = {"effect_size": axes_array[0], "adjusted_p": axes_array[1]}
    _draw_effect_size_panel(axes["effect_size"], table, effect_label)
    _draw_adjusted_p_panel(axes["adjusted_p"], table)
    return ComparisonFigure(figure=fig, axes=axes, table=table)


def save_comparison_figure(result: ComparisonFigure, path: str | Path) -> None:
    """Write or replace an SVG, PDF or PNG comparison figure.

    Parameters
    ----------
    result : ComparisonFigure
        Rendered comparison figure.
    path : str | Path
        Destination path whose parent directories are created if needed.

    Raises
    ------
    TypeError
        The result is not a ComparisonFigure.
    ValueError
        The filename lacks a supported suffix.

    Notes
    -----
    PDF output omits creation and modification dates.
    """

    if not isinstance(result, ComparisonFigure):
        raise TypeError("result must be a ComparisonFigure")
    output = Path(path)
    if output.suffix.lower() not in _REQUIRED_EXPORT_SUFFIXES:
        raise ValueError("comparison figures must be saved as SVG, PDF, or PNG")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"CreationDate": None, "ModDate": None}
    if output.suffix.lower() == ".pdf":
        result.figure.savefig(output, metadata=metadata)
    else:
        result.figure.savefig(output)


def _require_adjusted_p(value: object) -> float:
    result = require_finite_float(value, "adjusted_p_value")
    if not 0.0 < result <= 1.0:
        raise ValueError("adjusted_p_value must be in the interval (0, 1]")
    return result


def _row_sort_key(
    row: ComparisonRow,
) -> tuple[str, str, str, str, str]:
    return (
        row.analysis_family_id,
        row.property_name,
        row.group_a,
        row.group_b,
        row.effect_size_name,
    )


def _reject_duplicate_rows(rows: tuple[ComparisonRow, ...]) -> None:
    seen: set[tuple[str, str, str, str, str]] = set()
    for row in rows:
        key = _row_sort_key(row)
        if key in seen:
            raise ValueError("comparison rows must not contain duplicate comparisons")
        seen.add(key)


def _require_single_effect_size_name(rows: tuple[ComparisonRow, ...]) -> None:
    effect_size_names = {row.effect_size_name for row in rows}
    if len(effect_size_names) != 1:
        raise ValueError("comparison figures require a single effect_size_name")


def _canonical_table(rows: tuple[ComparisonRow, ...]) -> str:
    return canonical_table(_CANONICAL_HEADER, (astuple(row) for row in rows))


def _draw_effect_size_panel(
    axis: Axes,
    table: ComparisonTable,
    effect_label: str,
) -> None:
    y_positions = list(range(len(table.rows)))
    axis.axvline(0.0, color="black", linewidth=0.8, zorder=1)
    for row_index, row in enumerate(table.rows):
        color = OKABE_ITO_COLORS[row_index % len(OKABE_ITO_COLORS)]
        axis.plot(
            [row.ci_low, row.ci_high],
            [row_index, row_index],
            color=color,
            linewidth=1.1,
            zorder=2,
        )
        axis.scatter(
            row.effect_size,
            row_index,
            s=46,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
    axis.set_yticks(y_positions)
    axis.set_yticklabels([_row_label(row) for row in table.rows])
    axis.set_xlabel(effect_label)
    axis.set_ylabel("Property")
    axis.set_title("Effect size")
    axis.invert_yaxis()


def _draw_adjusted_p_panel(axis: Axes, table: ComparisonTable) -> None:
    y_positions = list(range(len(table.rows)))
    heights = [-math.log10(row.adjusted_p_value) for row in table.rows]
    axis.barh(
        y_positions,
        heights,
        color=[OKABE_ITO_COLORS[index % len(OKABE_ITO_COLORS)] for index in y_positions],
        zorder=2,
    )
    axis.set_yticks(y_positions)
    axis.set_yticklabels([_row_label(row) for row in table.rows])
    axis.set_xlabel("-log10(adjusted p)")
    axis.set_title("Adjusted p")
    axis.invert_yaxis()


def _row_label(row: ComparisonRow) -> str:
    return (
        f"property={row.property_name!r}\n"
        f"family={row.analysis_family_id!r}\n"
        f"group_a={row.group_a!r}, group_b={row.group_b!r}"
    )


__all__ = [
    "ComparisonFigure",
    "ComparisonRow",
    "ComparisonTable",
    "build_comparison_table",
    "render_comparison_figure",
    "save_comparison_figure",
]
