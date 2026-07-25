"""
Candidate mix generation with interpolation.

Generates a fine-grained search space of concrete mixes based on
user constraints, supporting arbitrary increments for both fly ash
replacement percentage and water-cement ratio.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.inverse_design.constraints import (
    REPLACEMENT_MIN,
    WC_RATIO_MAX,
    WC_RATIO_MIN,
    DesignConstraints,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default increment
# ---------------------------------------------------------------------------
DEFAULT_REPLACEMENT_STEP: float = 0.1  # 0.1% increments
DEFAULT_WC_STEP: float = 0.01  # 0.01 increments


def generate_candidates(
    constraints: DesignConstraints,
    replacement_step: float = DEFAULT_REPLACEMENT_STEP,
    wc_step: float = DEFAULT_WC_STEP,
) -> pd.DataFrame:
    """Generate candidate concrete mixes for the given constraints.

    Produces a grid of (Replacement_Percentage, Water_Cement_Ratio, Age)
    combinations within the user-specified bounds.

    Parameters
    ----------
    constraints : DesignConstraints
        User-defined engineering requirements.
    replacement_step : float
        Increment for fly ash replacement percentage.
    wc_step : float
        Increment for water-cement ratio.

    Returns
    -------
    pd.DataFrame
        Candidate mixes with columns:
        Replacement_Percentage, Water_Cement_Ratio, Age.
    """
    # Replacement percentage range
    replacement_values = np.arange(
        REPLACEMENT_MIN,
        constraints.max_replacement_pct + replacement_step / 2,
        replacement_step,
    )
    replacement_values = np.round(replacement_values, 4)

    # Water-cement ratio range
    if constraints.wc_ratio is not None:
        wc_values = np.array([constraints.wc_ratio])
    elif constraints.wc_ratio_range is not None:
        lo, hi = constraints.wc_ratio_range
        wc_values = np.arange(lo, hi + wc_step / 2, wc_step)
        wc_values = np.round(wc_values, 4)
    else:
        wc_values = np.arange(WC_RATIO_MIN, WC_RATIO_MAX + wc_step / 2, wc_step)
        wc_values = np.round(wc_values, 4)

    # Fixed age
    age = constraints.curing_age

    # Generate grid
    replacement_grid, wc_grid = np.meshgrid(replacement_values, wc_values)
    replacement_flat = replacement_grid.ravel()
    wc_flat = wc_grid.ravel()

    candidates = pd.DataFrame({
        "Replacement_Percentage": replacement_flat,
        "Water_Cement_Ratio": wc_flat,
        "Age": age,
    })

    logger.info(
        "Generated %d candidate mixes "
        "(replacement: %.1f-%.1f%%, step=%.2f | "
        "W/C: %.3f-%.3f, step=%.3f | age=%d days).",
        len(candidates),
        replacement_values.min(),
        replacement_values.max(),
        replacement_step,
        wc_values.min(),
        wc_values.max(),
        wc_step,
        age,
    )
    return candidates
