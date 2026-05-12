"""Section 1: data overview."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.utils.datos import frequency_table, load_panel
from app.utils.estilos import airline_color


def render() -> None:
    st.subheader("Datos del panel 2026")
    st.caption(
        "271 observaciones de búsqueda en Skyscanner + Google Flights, 7 fechas "
        "entre 2026-04-23 y 2026-05-28, 5 aerolíneas. Las 48 filas LATAM con "
        "fecha_vuelo corrupta fueron reconstruidas parsing el campo `salida`."
    )

    df = load_panel()
    direct = df[df["escalas"] == 0]
    freq = frequency_table(df, only_direct=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total observaciones", f"{len(df):,}")
    c2.metric("Vuelos directos", f"{len(direct):,}")
    c3.metric("Aerolíneas únicas", f"{df['aerolinea'].nunique()}")
    c4.metric("Fechas de vuelo", f"{df['fecha_vuelo'].nunique()}")

    st.divider()

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Cuotas de frecuencia (vuelos directos)**")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        cols = [airline_color(a) for a in freq["aerolinea"]]
        ax.bar(freq["aerolinea"], freq["share"] * 100, color=cols, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(freq["share"] * 100):
            ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontweight="bold", color="#0F172A")
        ax.set_ylabel("Frequency share (%)")
        ax.set_ylim(0, freq["share"].max() * 100 * 1.2)
        st.pyplot(fig, width='stretch')

    with right:
        st.markdown("**Tarifas medias (USD)**")
        price = (
            direct.dropna(subset=["precio_usd"])
            .groupby("aerolinea")["precio_usd"]
            .mean()
            .reindex(freq["aerolinea"])
        )
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        cols = [airline_color(a) for a in price.index]
        ax.bar(price.index, price.values, color=cols, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(price.values):
            if pd.notna(v):
                ax.text(i, v + 1, f"${v:.0f}", ha="center", fontweight="bold", color="#0F172A")
        ax.set_ylabel("USD / one-way")
        ax.set_ylim(0, max(price.dropna()) * 1.2)
        st.pyplot(fig, width='stretch')

    st.divider()

    st.markdown("**Resumen por aerolínea (vuelos directos)**")
    summary = (
        direct.groupby("aerolinea")
        .agg(
            n_vuelos=("aerolinea", "size"),
            precio_medio=("precio_usd", "mean"),
            precio_mediana=("precio_usd", "median"),
            precio_min=("precio_usd", "min"),
            precio_max=("precio_usd", "max"),
        )
        .round(2)
        .sort_values("n_vuelos", ascending=False)
    )
    st.dataframe(summary, width='stretch')
