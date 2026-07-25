"""
Shared plotting utilities for the EDA module.

Provides helpers for applying publication styles, saving figures,
and common axis formatting operations.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.eda.config import (
    DPI_PUBLICATION,
    FIGSIZE_SINGLE,
    PUBLICATION_RC,
    SAVE_FORMAT,
    SAVE_TRANSPARENT,
)

logger = logging.getLogger(__name__)


def apply_publication_style() -> None:
    """Apply publication-quality matplotlib RC parameters globally.

    Call once at the start of an analysis session to ensure all
    subsequent plots use consistent styling.
    """
    plt.rcParams.update(PUBLICATION_RC)
    logger.debug("Applied publication style RC parameters.")


def create_figure(
    figsize: Optional[Tuple[float, float]] = None,
    nrows: int = 1,
    ncols: int = 1,
) -> Tuple[Figure, object]:
    """Create a figure with publication styling applied.

    Parameters
    ----------
    figsize : tuple of float, optional
        Figure dimensions (width, height) in inches. Defaults to
        FIGSIZE_SINGLE from config.
    nrows : int
        Number of subplot rows.
    ncols : int
        Number of subplot columns.

    Returns
    -------
    tuple of (Figure, Axes)
        Matplotlib figure and axes objects.
    """
    apply_publication_style()
    if figsize is None:
        figsize = FIGSIZE_SINGLE

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    return fig, axes


def save_figure(
    fig: Figure,
    filepath: Union[str, Path],
    dpi: Optional[int] = None,
    fmt: Optional[str] = None,
    transparent: Optional[bool] = None,
) -> Path:
    """Save a matplotlib figure to disk.

    Parameters
    ----------
    fig : Figure
        Matplotlib figure to save.
    filepath : str or Path
        Output file path. Extension determines format if *fmt* is None.
    dpi : int, optional
        Resolution in dots per inch. Defaults to DPI_PUBLICATION.
    fmt : str, optional
        File format (e.g., 'png', 'pdf', 'svg'). Defaults to SAVE_FORMAT.
    transparent : bool, optional
        Whether background should be transparent.

    Returns
    -------
    Path
        The resolved output path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if dpi is None:
        dpi = DPI_PUBLICATION
    if fmt is None:
        fmt = filepath.suffix.lstrip(".") or SAVE_FORMAT
    if transparent is None:
        transparent = SAVE_TRANSPARENT

    fig.savefig(
        filepath,
        dpi=dpi,
        format=fmt,
        transparent=transparent,
        bbox_inches="tight",
    )
    logger.info("Figure saved: %s (dpi=%d, format=%s)", filepath, dpi, fmt)
    return filepath


def format_axis(
    ax: matplotlib.axes.Axes,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    rotate_xticks: Optional[float] = None,
) -> None:
    """Apply common formatting to an axes object.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to format.
    title : str, optional
        Axes title.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    rotate_xticks : float, optional
        Rotation angle for x-tick labels.
    """
    if title:
        ax.set_title(title, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if rotate_xticks is not None:
        ax.tick_params(axis="x", rotation=rotate_xticks)
