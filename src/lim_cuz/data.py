"""Data loading helpers."""

from __future__ import annotations

import os
import pandas as pd

DEFAULT_CSV_REL = os.path.join("data", "vuelos_lim_cuz.csv")
RAW_GITHUB = (
    "https://raw.githubusercontent.com/cmvdata/airline-competition-lima-cusco/"
    "main/data/vuelos_lim_cuz.csv"
)


def _resolve_local_csv(start: str | None = None) -> str | None:
    here = start or os.getcwd()
    for _ in range(5):
        candidate = os.path.join(here, DEFAULT_CSV_REL)
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return None


def load_clean_csv(path: str | None = None) -> pd.DataFrame:
    """Load the corrected vuelos_lim_cuz.csv. Falls back to GitHub raw."""
    if path is None:
        path = _resolve_local_csv() or RAW_GITHUB
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["fecha_vuelo"] = df["fecha_vuelo"].astype(str)
    df["aerolinea"] = df["aerolinea"].astype(str)
    return df


def frequency_shares(df: pd.DataFrame, only_direct: bool = True) -> pd.DataFrame:
    sub = df[df["escalas"] == 0] if only_direct else df
    out = sub.groupby("aerolinea").size().rename("n_vuelos").reset_index()
    out["share"] = out["n_vuelos"] / out["n_vuelos"].sum()
    return out.sort_values("n_vuelos", ascending=False).reset_index(drop=True)
