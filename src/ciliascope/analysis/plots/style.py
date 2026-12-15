"""Matplotlib style primitives for cohort analysis figures."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import matplotlib as mpl
from matplotlib import font_manager

ColumnWidth = Literal["single", "double"]

SINGLE_COLUMN_WIDTH_MM = 85.0
DOUBLE_COLUMN_WIDTH_MM = 174.0
MM_PER_INCH = 25.4

LIBERATION_SANS_REGULAR_SHA256 = "76d04c18ea243f426b7de1f3ad208e927008f961dc5945e5aad352d0dfde8ee8"

OKABE_ITO_COLORS: tuple[str, ...] = (
    "#000000",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
)

REDUNDANT_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "P", "X", "v", "<")

_FONT_FILE = "LiberationSans-Regular.ttf"
_FONT_FAMILY = "Liberation Sans"


@dataclass(frozen=True)
class AppliedPlotStyle:
    """Record of the concrete plot style values applied to Matplotlib.

    Attributes
    ----------
    font_path : Path
        Liberation Sans Regular font file.
    colors : tuple[str, ...]
        Okabe-Ito colour cycle.
    markers : tuple[str, ...]
        Parallel marker cycle for redundant encoding.
    figure_size_inches : tuple[float, float]
        Width and height in inches.
    """

    font_path: Path
    colors: tuple[str, ...]
    markers: tuple[str, ...]
    figure_size_inches: tuple[float, float]


def vendored_font_path() -> Path:
    """Return the vendored Liberation Sans Regular font path.

    Returns
    -------
    Path
        Path to the packaged regular face.

    Raises
    ------
    FileNotFoundError
        The packaged font file is missing.
    """

    font_resource = resources.files(__package__) / "fonts" / _FONT_FILE
    with resources.as_file(font_resource) as path:
        font_path = Path(path)
        if not font_path.is_file():
            raise FileNotFoundError(f"vendored plot font not found: {font_path}")
        return font_path


def figure_size_inches(
    column_width: ColumnWidth,
    *,
    aspect_ratio: float = 0.75,
) -> tuple[float, float]:
    """Return a journal-column figure size in inches.

    Parameters
    ----------
    column_width : ColumnWidth
        Single or double journal column.
    aspect_ratio : float
        Figure height divided by width.

    Returns
    -------
    tuple[float, float]
        Width and height in inches. Convert the single (85 mm) or double (174 mm)
        width using 25.4 mm per inch.

    Raises
    ------
    ValueError
        The width is unknown or the aspect ratio is nonpositive.
    """

    if aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio must be > 0")
    if column_width == "single":
        width_mm = SINGLE_COLUMN_WIDTH_MM
    elif column_width == "double":
        width_mm = DOUBLE_COLUMN_WIDTH_MM
    else:
        raise ValueError("column_width must be 'single' or 'double'")
    return (width_mm / MM_PER_INCH, width_mm * aspect_ratio / MM_PER_INCH)


def apply_ciliascope_style(
    *,
    column_width: ColumnWidth = "single",
    aspect_ratio: float = 0.75,
) -> AppliedPlotStyle:
    """Load the vendored font and apply CiliaSCOPE cohort-figure rcParams.

    Parameters
    ----------
    column_width : ColumnWidth
        Single or double journal column.
    aspect_ratio : float
        Figure height divided by width.

    Returns
    -------
    AppliedPlotStyle
        Font path, colours, markers and figure size applied to global Matplotlib
        settings.

    Raises
    ------
    FileNotFoundError
        The packaged font file is missing.
    ValueError
        The width is unknown or the aspect ratio is nonpositive.

    Notes
    -----
    Register Liberation Sans and update the font, SVG and PDF font handling, figure
    size and paired colour and marker cycle.
    """

    font_path = vendored_font_path()
    font_manager.fontManager.addfont(str(font_path))
    size = figure_size_inches(column_width, aspect_ratio=aspect_ratio)
    mpl.rcParams.update(
        {
            "font.family": ["sans-serif"],
            "font.sans-serif": [_FONT_FAMILY],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.figsize": list(size),
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO_COLORS)
            + mpl.cycler(marker=REDUNDANT_MARKERS),
        }
    )
    return AppliedPlotStyle(
        font_path=font_path,
        colors=OKABE_ITO_COLORS,
        markers=REDUNDANT_MARKERS,
        figure_size_inches=size,
    )


__all__ = [
    "AppliedPlotStyle",
    "DOUBLE_COLUMN_WIDTH_MM",
    "LIBERATION_SANS_REGULAR_SHA256",
    "OKABE_ITO_COLORS",
    "REDUNDANT_MARKERS",
    "SINGLE_COLUMN_WIDTH_MM",
    "apply_ciliascope_style",
    "figure_size_inches",
    "vendored_font_path",
]
