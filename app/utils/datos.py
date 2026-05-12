"""Data loaders for the Streamlit app — local first, GitHub raw fallback."""

from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_CSV = os.path.join(ROOT, "data", "vuelos_lim_cuz.csv")
GITHUB_CSV = (
    "https://raw.githubusercontent.com/cmvdata/airline-competition-lima-cusco/"
    "main/data/vuelos_lim_cuz.csv"
)

DATA_2012 = pd.DataFrame({
    "aerolinea": ["LAN Peru", "TACA Peru", "Star Peru", "Peruvian Airlines"],
    "cuota_frecuencias": [0.45, 0.25, 0.20, 0.10],
    "cuota_pasajeros":   [0.58, 0.22, 0.14, 0.06],
    "precio_medio_usd":  [145, 130, 110, 95],
})


@st.cache_data(show_spinner=False)
def load_panel() -> pd.DataFrame:
    path = LOCAL_CSV if os.path.exists(LOCAL_CSV) else GITHUB_CSV
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["fecha_vuelo"] = df["fecha_vuelo"].astype(str)
    df["aerolinea"] = df["aerolinea"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def frequency_table(df: pd.DataFrame, only_direct: bool = True) -> pd.DataFrame:
    sub = df[df["escalas"] == 0] if only_direct else df
    out = sub.groupby("aerolinea").size().rename("n_vuelos").reset_index()
    out["share"] = out["n_vuelos"] / out["n_vuelos"].sum()
    return out.sort_values("n_vuelos", ascending=False).reset_index(drop=True)
