"""
User input constraints and validation for the inverse design engine.

Defines the DesignConstraints dataclass and validation logic for
user-specified engineering requirements.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------
ALLOWED_AGES: List[int] = [3, 7, 28]

# Experimental limits from the dataset
REPLACEMENT_MIN: float = 0.0
REPLACEMENT_MAX: float = 30.0

WC_RATIO_MIN: float = 0.35
WC_RATIO_MAX: float = 0.45

# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class DesignConstraints:
    """Encapsulates user-defined engineering requirements.

    Attributes
    ----------
    target_strength : float
        Desired compressive strength in MPa.
    curing_age : int
        Curing age in days (3, 7, or 28).
    max_replacement_pct : float
        Maximum allowable fly ash replacement percentage.
    wc_ratio : float or None
        Exact water-cement ratio. If None, search automatically.
    wc_ratio_range : tuple of (float, float) or None
        Range to search if wc_ratio is None.
    max_error : float
        Maximum acceptable prediction error in MPa.
    top_k : int
        Number of recommendations to return.
    """

    target_strength: float
    curing_age: int
    max_replacement_pct: float
    wc_ratio: Optional[float] = None
    wc_ratio_range: Optional[Tuple[float, float]] = None
    max_error: float = 0.5
    top_k: int = 5

    def __post_init__(self) -> None:
        """Validate constraints after initialization."""
        self.validate()

    def validate(self) -> None:
        """Validate all constraint values.

        Raises
        ------
        ValueError
            If any constraint is invalid.
        """
        if self.target_strength <= 0:
            raise ValueError(
                f"Target strength must be positive, got {self.target_strength}"
            )

        if self.curing_age not in ALLOWED_AGES:
            raise ValueError(
                f"Curing age must be one of {ALLOWED_AGES}, got {self.curing_age}"
            )

        if self.max_replacement_pct < REPLACEMENT_MIN:
            raise ValueError(
                f"Max replacement % must be >= {REPLACEMENT_MIN}, "
                f"got {self.max_replacement_pct}"
            )
        if self.max_replacement_pct > REPLACEMENT_MAX:
            logger.warning(
                "Max replacement %.1f%% exceeds experimental limit %.1f%%. "
                "Results are extrapolated.",
                self.max_replacement_pct,
                REPLACEMENT_MAX,
            )

        if self.wc_ratio is not None:
            if not (WC_RATIO_MIN <= self.wc_ratio <= WC_RATIO_MAX):
                logger.warning(
                    "W/C ratio %.3f is outside experimental range [%.2f, %.2f]. "
                    "Results may be less reliable.",
                    self.wc_ratio,
                    WC_RATIO_MIN,
                    WC_RATIO_MAX,
                )

        if self.wc_ratio_range is not None:
            lo, hi = self.wc_ratio_range
            if lo >= hi:
                raise ValueError(
                    f"W/C ratio range invalid: min ({lo}) >= max ({hi})"
                )

        if self.max_error <= 0:
            raise ValueError(
                f"Max error must be positive, got {self.max_error}"
            )

        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        logger.debug("Constraints validated: %s", self)
