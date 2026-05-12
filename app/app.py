"""Lima-Cusco airline competition — Streamlit app entry point.

Run from the repo root:
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import streamlit as st

# Make the repo root importable so `from app.utils...` works
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.utils.estilos import apply_matplotlib_theme, inject_css  # noqa: E402
from app.components import (  # noqa: E402
    seccion_counterfactuals,
    seccion_datos,
    seccion_mercado,
    seccion_premium,
    seccion_scurve,
)

st.set_page_config(
    page_title="Lima-Cusco · Airline Competition",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_matplotlib_theme()
inject_css()

# ---------------------------------------------------------------- HEADER
st.markdown(
    "<h1 style='margin-bottom:0;'>Lima–Cusco · Competencia y estructura de mercado</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p class='small-note'>"
    "Análisis interactivo basado en el panel de Skyscanner + Google Flights (abril 2026) "
    "y el baseline calibrado DGAC-MTC 2012. Replica los resultados del paper "
    "<i>Frequency Competition and Market Structure on the Lima-Cusco Route</i>."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# ---------------------------------------------------------------- SIDEBAR
with st.sidebar:
    st.markdown("### Sobre este análisis")
    st.markdown(
        "- **271 observaciones** de búsqueda, 7 fechas, 5 aerolíneas.\n"
        "- **3 carriers directos**: LATAM, JetSMART, Sky Airline.\n"
        "- **Headline:** α≈1.66, hub premium +44%, HHI freq 3,953."
    )
    st.markdown("### Recursos")
    st.markdown(
        "- 📓 Notebook maestro: `notebooks/00_lima_cusco_master.ipynb`\n"
        "- 📄 Paper: `paper/lima_cusco_paper.tex`\n"
        "- 📂 Dataset: `data/vuelos_lim_cuz.csv`"
    )
    st.markdown("### Limitaciones")
    st.markdown(
        "- `days_advance = 0` en todas las búsquedas (no hay control "
        "de antelación)."
    )

# ---------------------------------------------------------------- TABS
tabs = st.tabs([
    "📊 Datos",
    "🏛 Estructura de mercado",
    "📈 S-Curve",
    "💰 Hub premium",
    "🔮 Counterfactuals",
])

with tabs[0]:
    seccion_datos.render()

with tabs[1]:
    seccion_mercado.render()

with tabs[2]:
    seccion_scurve.render()

with tabs[3]:
    seccion_premium.render()

with tabs[4]:
    seccion_counterfactuals.render()
