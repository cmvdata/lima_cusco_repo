"""Shared analysis helpers for the Lima-Cusco project."""

from .theme import AIRLINE_COLORS, apply_matplotlib_theme
from .analysis import (
    DATA_2012,
    s_curve,
    hhi,
    classify_hhi,
    fit_alpha_lsq,
    bootstrap_alpha,
    fit_alpha_mle,
    fit_alpha_logratio,
    estimate_hub_premium,
    counterfactual_latam_minus,
    counterfactual_new_lcc,
)
from .data import load_clean_csv, frequency_shares

__all__ = [
    "AIRLINE_COLORS",
    "apply_matplotlib_theme",
    "DATA_2012",
    "s_curve",
    "hhi",
    "classify_hhi",
    "fit_alpha_lsq",
    "bootstrap_alpha",
    "fit_alpha_mle",
    "fit_alpha_logratio",
    "estimate_hub_premium",
    "counterfactual_latam_minus",
    "counterfactual_new_lcc",
    "load_clean_csv",
    "frequency_shares",
]
