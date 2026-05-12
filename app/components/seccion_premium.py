"""Section 4: hub premium."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st

from app.utils.datos import load_panel
from app.utils.estilos import airline_color


def render() -> None:
    st.subheader("Hub premium LATAM")
    st.caption(
        "Headline: OLS de log(precio) sobre dummy LATAM con efectos fijos de fecha. "
        "Errores estándar HC3 robustos. Sensibilidad: ratios simples y promedio dentro de fecha."
    )

    df = load_panel()
    direct_p = df[(df["escalas"] == 0) & df["precio_usd"].notna()].copy()
    direct_p["is_latam"] = (direct_p["aerolinea"] == "LATAM").astype(float)

    y = np.log(direct_p["precio_usd"])
    X = pd.get_dummies(direct_p["fecha_vuelo"], prefix="date", drop_first=True).astype(float)
    X["is_latam"] = direct_p["is_latam"].values
    X = sm.add_constant(X)
    res = sm.OLS(y, X).fit(cov_type="HC3")
    coef = float(res.params["is_latam"])
    se = float(res.bse["is_latam"])
    prem = (np.exp(coef) - 1) * 100
    ci_lo = (np.exp(coef - 1.96 * se) - 1) * 100
    ci_hi = (np.exp(coef + 1.96 * se) - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Premium (OLS, headline)", f"+{prem:.1f}%")
    c2.metric("CI 95% inf", f"+{ci_lo:.1f}%")
    c3.metric("CI 95% sup", f"+{ci_hi:.1f}%")
    c4.metric("R² / N", f"{res.rsquared:.2f} / {int(res.nobs)}")

    st.divider()

    lat = direct_p[direct_p["is_latam"] == 1]["precio_usd"]
    lcc = direct_p[direct_p["aerolinea"].isin(["JetSMART", "Sky Airline"])]["precio_usd"]
    within = []
    for d, sub in direct_p.groupby("fecha_vuelo"):
        if "LATAM" in sub["aerolinea"].values and sub["aerolinea"].isin(
            ["JetSMART", "Sky Airline"]
        ).any():
            l = sub[sub["aerolinea"] == "LATAM"]["precio_usd"].mean()
            c = sub[sub["aerolinea"].isin(["JetSMART", "Sky Airline"])]["precio_usd"].mean()
            within.append({"date": d, "premium": (l / c - 1) * 100})
    wd = pd.DataFrame(within)

    left, right = st.columns([3, 4], gap="large")
    with left:
        st.markdown("**Tabla de definiciones**")
        sens = pd.DataFrame([
            {"definición": "OLS log-precio + date FE (headline)",
             "premium %": round(prem, 2),
             "nota": f"N={int(res.nobs)}, R²={res.rsquared:.2f}"},
            {"definición": "Pooled mean LATAM/LCC",
             "premium %": round((lat.mean() / lcc.mean() - 1) * 100, 2),
             "nota": f"LATAM ${lat.mean():.0f}, LCC ${lcc.mean():.0f}"},
            {"definición": "Mediana LATAM/LCC",
             "premium %": round((lat.median() / lcc.median() - 1) * 100, 2),
             "nota": f"LATAM ${lat.median():.0f}, LCC ${lcc.median():.0f}"},
            {"definición": "Promedio dentro de fecha",
             "premium %": round(wd["premium"].mean(), 2),
             "nota": f"{len(wd)} fechas con LATAM y LCC"},
        ])
        st.dataframe(sens, width='stretch', hide_index=True)

    with right:
        st.markdown("**Distribución de tarifas**")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        data, labels, cols = [], [], []
        for a in ["LATAM", "JetSMART", "Sky Airline"]:
            sub = direct_p[direct_p["aerolinea"] == a]["precio_usd"].values
            if len(sub):
                data.append(sub); labels.append(a); cols.append(airline_color(a))
        bp = ax.boxplot(data, patch_artist=True, tick_labels=labels,
                        medianprops={"color": "white", "linewidth": 2})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.92)
        ax.set_ylabel("USD / one-way")
        st.pyplot(fig, width='stretch')

    st.divider()

    st.markdown("**Premium dentro de cada fecha**")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(wd["date"], wd["premium"], color="#1E3A8A", edgecolor="white", linewidth=1.5)
    for i, v in enumerate(wd["premium"]):
        ax.text(i, v + 1.2, f"+{v:.0f}%", ha="center", fontweight="bold", color="#0F172A")
    ax.axhline(wd["premium"].mean(), ls="--", color="#C8102E",
               label=f"Promedio +{wd['premium'].mean():.1f}%")
    ax.set_ylabel("LATAM / LCC premium (%)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    st.pyplot(fig, width='stretch')
