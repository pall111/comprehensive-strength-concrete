"""
Configuration and style defaults for publication-quality EDA plots.

Centralizes font sizes, color palettes, figure dimensions, and DPI
settings so all visualizations maintain a consistent professional look.
"""

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Figure dimensions (width, height in inches)
# ---------------------------------------------------------------------------
FIGSIZE_SINGLE: Tuple[float, float] = (8, 6)
FIGSIZE_WIDE: Tuple[float, float] = (12, 6)
FIGSIZE_TALL: Tuple[float, float] = (8, 10)
FIGSIZE_SQUARE: Tuple[float, float] = (8, 8)
FIGSIZE_PAIRPLOT: Tuple[float, float] = (14, 14)
FIGSIZE_HEATMAP: Tuple[float, float] = (10, 8)

# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
DPI_SCREEN: int = 100
DPI_PUBLICATION: int = 300

# ---------------------------------------------------------------------------
# Font sizes (points)
# ---------------------------------------------------------------------------
FONT_TITLE: int = 14
FONT_AXIS_LABEL: int = 12
FONT_TICK: int = 10
FONT_LEGEND: int = 10
FONT_ANNOTATION: int = 9

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
# Primary palette suitable for colorblind-friendly publication figures
PALETTE: List[str] = [
    "#2C3E50",  # dark blue-grey
    "#E74C3C",  # red
    "#3498DB",  # blue
    "#2ECC71",  # green
    "#F39C12",  # orange
    "#9B59B6",  # purple
    "#1ABC9C",  # teal
    "#E67E22",  # dark orange
    "#34495E",  # charcoal
    "#16A085",  # dark teal
]

# Single-color defaults
COLOR_PRIMARY: str = "#2C3E50"
COLOR_ACCENT: str = "#E74C3C"
COLOR_FILL: str = "#3498DB"
COLOR_OUTLIER: str = "#E74C3C"
COLOR_GRID: str = "#ECEFF1"

# Heatmap colormap
CMAP_HEATMAP: str = "RdBu_r"
CMAP_SEQUENTIAL: str = "YlOrRd"

# ---------------------------------------------------------------------------
# Matplotlib RC params for publication style
# ---------------------------------------------------------------------------
PUBLICATION_RC: Dict[str, object] = {
    "font.family": "serif",
    "font.size": FONT_TICK,
    "axes.titlesize": FONT_TITLE,
    "axes.labelsize": FONT_AXIS_LABEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "figure.dpi": DPI_SCREEN,
    "savefig.dpi": DPI_PUBLICATION,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "figure.constrained_layout.use": True,
}

# ---------------------------------------------------------------------------
# Default save format
# ---------------------------------------------------------------------------
SAVE_FORMAT: str = "png"
SAVE_TRANSPARENT: bool = False
