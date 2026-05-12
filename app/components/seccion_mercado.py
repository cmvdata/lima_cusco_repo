"""Section 2: market structure 2012 vs 2026."""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from app.utils.datos import DATA_2012, frequency_table, load_panel
from app.utils.estilos import airline_color


def hhi(shares):
    return float(np.sum((np.asarray(shares) * 100) ** 2))


def classify(h):
    if h < 1500:
        return "COMPETITIVO"
    if h < 2500:
        return "MODERADAMENTE CONCENTRADO"
    return "ALTAMENTE CONCENTRADO"


def render() -> None:
    st.subheader("Estructura de mercado: 2012 vs 2026")
    st.caption(
        "El 2012 viene de DGAC-MTC Perú (calibrado, 4 carriers). El 2026 "
        "es el panel scrapeado, restringido a vuelos directos."
    )

    df = load_panel()
    freq_2026 = frequency_table(df, only_direct=True)

    hhi_freq_2012 = hhi(DATA_2012["cuota_frecuencias"].values)
    hhi_pax_2012 = hhi(DATA_2012["cuota_pasajeros"].values)
    hhi_freq_2026 = hhi(freq_2026["share"].values)

    c1, c2, c3 = st.columns(3)
    c1.metric("HHI freq 2012", f"{hhi_freq_2012:,.0f}", classify(hhi_freq_2012))
    c2.metric("HHI freq 2026", f"{hhi_freq_2026:,.0f}", classify(hhi_freq_2026))
    delta = hhi_freq_2026 - hhi_freq_2012
    c3.metric("Δ HHI 2012→2026", f"{delta:+,.0f}",
              "más concentrado" if delta > 0 else "menos concentrado")

    st.divider()

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Cuotas 2012 (DGAC-MTC)**")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        cols = [airline_color(a) for a in DATA_2012["aerolinea"]]
        ax.pie(
            DATA_2012["cuota_frecuencias"],
            labels=DATA_2012["aerolinea"],
            colors=cols,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"color": "#0F172A", "fontsize": 10, "fontweight": "bold"},
        )
        st.pyplot(fig, width='stretch')

    with right:
        st.markdown("**Cuotas 2026 (vuelos directos)**")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        cols = [airline_color(a) for a in freq_2026["aerolinea"]]
        ax.pie(
            freq_2026["share"],
            labels=freq_2026["aerolinea"],
            colors=cols,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"color": "#0F172A", "fontsize": 10, "fontweight": "bold"},
        )
        st.pyplot(fig, width='stretch')

    st.divider()

    st.markdown("**Concentración (HHI) — comparación**")
    fig, ax = plt.subplots(figsize=(8, 4))
    cats = ["HHI freq 2012", "HHI pax 2012", "HHI freq 2026"]
    vals = [hhi_freq_2012, hhi_pax_2012, hhi_freq_2026]
    bars = ax.bar(cats, vals, color=["#94A3B8", "#475569", "#1E3A8A"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 80,
                f"{v:,.0f}", ha="center", fontweight="bold", color="#0F172A")
    ax.axhline(2500, ls="--", color="#C8102E", lw=1.4,
               label="Umbral alta concentración (2,500)")
    ax.axhline(1500, ls=":", color="#475569", lw=1, label="Umbral competitivo (1,500)")
    ax.set_ylabel("HHI")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.legend()
    st.pyplot(fig, width='stretch')
