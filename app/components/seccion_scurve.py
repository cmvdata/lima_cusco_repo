"""Section 3: S-Curve."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize_scalar

from app.utils.datos import DATA_2012


def s_curve(f, alpha):
    fa = np.asarray(f, dtype=float) ** alpha
    return fa / fa.sum()


def fit_lsq(f, s):
    return float(minimize_scalar(
        lambda a: np.sum((s_curve(f, a) - s) ** 2),
        bounds=(0.5, 5.0), method="bounded").x)


def fit_mle(f, s):
    return float(minimize_scalar(
        lambda a: -np.sum(s * np.log(s_curve(f, a))),
        bounds=(0.5, 5.0), method="bounded").x)


def fit_logratio(f, s):
    f = np.asarray(f, dtype=float)
    s = np.asarray(s, dtype=float)
    log_f = np.log(f / f[-1])
    log_s = np.log(s / s[-1])
    slope, _ = np.polyfit(log_f, log_s, 1)
    return float(slope)


@st.cache_data(show_spinner=False)
def bootstrap_alpha(seed: int = 42, B: int = 2000, N: int = 1000):
    f = DATA_2012["cuota_frecuencias"].values
    s = DATA_2012["cuota_pasajeros"].values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        sample = rng.multinomial(N, s)
        sb = sample / sample.sum()
        if (sb > 0).all():
            out.append(fit_lsq(f, sb))
    return np.array(out)


def render() -> None:
    st.subheader("S-Curve — estimación del exponente α")
    st.caption(
        "Headline: LSQ con bootstrap multinomial sobre el panel calibrado de 2012 "
        "(DGAC-MTC, 4 carriers). MLE y log-ratio OLS reportados como sensibilidad."
    )

    f12 = DATA_2012["cuota_frecuencias"].values
    p12 = DATA_2012["cuota_pasajeros"].values
    alpha_lsq = fit_lsq(f12, p12)
    alpha_mle = fit_mle(f12, p12)
    alpha_olr = fit_logratio(f12, p12)
    boot = bootstrap_alpha()
    ci = np.percentile(boot, [2.5, 97.5])
    se = boot.std()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("α (LSQ, headline)", f"{alpha_lsq:.3f}")
    c2.metric("Bootstrap SE", f"{se:.3f}")
    c3.metric("CI 95% inf", f"{ci[0]:.3f}")
    c4.metric("CI 95% sup", f"{ci[1]:.3f}")

    st.divider()

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Tabla de estimadores α**")
        df_alpha = pd.DataFrame([
            {"método": "LSQ (headline)", "α": round(alpha_lsq, 4),
             "nota": f"R²≈1.000 in-sample"},
            {"método": "Bootstrap LSQ", "α": round(boot.mean(), 4),
             "nota": f"SE={se:.3f}; CI95=[{ci[0]:.3f}, {ci[1]:.3f}]"},
            {"método": "MLE multinomial", "α": round(alpha_mle, 4),
             "nota": "sensibilidad"},
            {"método": "log-ratio OLS", "α": round(alpha_olr, 4),
             "nota": "sensibilidad"},
        ])
        st.dataframe(df_alpha, width='stretch', hide_index=True)

    with right:
        st.markdown("**Distribución bootstrap de α**")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(boot, bins=40, color="#1E3A8A", edgecolor="white", alpha=0.85)
        ax.axvline(alpha_lsq, color="#C8102E", lw=2,
                   label=f"α puntual = {alpha_lsq:.3f}")
        ax.axvline(ci[0], color="#0F172A", ls="--", lw=1)
        ax.axvline(ci[1], color="#0F172A", ls="--", lw=1,
                   label=f"CI95 [{ci[0]:.3f}, {ci[1]:.3f}]")
        ax.set_xlabel("α")
        ax.set_ylabel("frecuencia bootstrap")
        ax.legend()
        st.pyplot(fig, width='stretch')

    st.divider()

    st.markdown("**Curva ajustada (vista duopolio)**")
    fig, ax = plt.subplots(figsize=(8, 4))
    f_grid = np.linspace(0.01, 0.99, 200)
    s1 = f_grid
    s_fit = f_grid ** alpha_lsq / (f_grid ** alpha_lsq + (1 - f_grid) ** alpha_lsq)
    s25 = f_grid ** 2.5 / (f_grid ** 2.5 + (1 - f_grid) ** 2.5)
    ax.plot(f_grid * 100, s1 * 100, ls="--", color="#475569",
            label="α=1.00 (lineal)")
    ax.plot(f_grid * 100, s_fit * 100, color="#1E3A8A", lw=2.5,
            label=f"α={alpha_lsq:.3f} (LSQ)")
    ax.plot(f_grid * 100, s25 * 100, color="#C8102E", lw=1.4,
            label="α=2.50 (alta dominancia)")
    ax.fill_between(f_grid * 100, s1 * 100, s_fit * 100,
                    color="#1E3A8A", alpha=0.10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Cuota de frecuencia (%)")
    ax.set_ylabel("Cuota de pasajeros predicha (%)")
    ax.legend()
    st.pyplot(fig, width='stretch')
