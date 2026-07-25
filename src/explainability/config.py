"""
Configuration and styling defaults for the explainability module.

Centralizes figure dimensions, color maps, font sizes, and DPI
settings for consistent publication-quality output.
"""

from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Figure dimensions (width, height in inches)
# ---------------------------------------------------------------------------
FIGSIZE_SUMMARY: Tuple[float, float] = (10, 7)
FIGSIZE_BAR: Tuple[float, float] = (9, 6)
FIGSIZE_DEPENDENCE: Tuple[float, float] = (8, 6)
FIGSIZE_INTERACTION: Tuple[float, float] = (9, 7)
FIGSIZE_PDP: Tuple[float, float] = (8, 6)
FIGSIZE_ICE: Tuple[float, float] = (8, 6)
FIGSIZE_IMPORTANCE: Tuple[float, float] = (9, 6)

# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
DPI: int = 300

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
COLOR_PRIMARY: str = "#2C3E50"
COLOR_ACCENT: str = "#E74C3C"
COLOR_BAR: str = "#3498DB"
COLOR_ICE_LINE: str = "#BDBDBD"
COLOR_PDP_LINE: str = "#E74C3C"
CMAP_SHAP: str = "coolwarm"

# ---------------------------------------------------------------------------
# SHAP settings
# ---------------------------------------------------------------------------
SHAP_MAX_DISPLAY: int = 20  # Max features to display in plots

# ---------------------------------------------------------------------------
# Matplotlib RC overrides for explainability plots
# ---------------------------------------------------------------------------
EXPLAINABILITY_RC: Dict[str, object] = {
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.constrained_layout.use": False,
}
