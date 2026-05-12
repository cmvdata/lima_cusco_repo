"""Section 5: interactive counterfactuals (sliders)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.utils.datos import frequency_table, load_panel
from app.utils.estilos import airline_color


def hhi(shares):
    return float(np.sum((np.asarray(shares) * 100) ** 2))


def s_curve(f, alpha):
    fa = np.asarray(f, dtype=float) ** alpha
    return fa / fa.sum()


def render() -> None:
    st.subheader("Simulador interactivo de counterfactuals")
    st.caption(
        "Mueve los sliders para alterar frecuencias semanales o introducir un nuevo LCC. "
        "El simulador recalcula HHI freq y HHI pax con la S-Curve estimada."
    )

    df = load_panel()
    freq_2026 = frequency_table(df, only_direct=True)

    base_n = freq_2026.set_index("aerolinea")["n_vuelos"].to_dict()
    base_share = freq_2026.set_index("aerolinea")["share"].to_dict()
    airlines = list(base_n.keys())

    cfg_col, res_col = st.columns([2, 3], gap="large")

    with cfg_col:
        st.markdown("##### Parámetro α de la S-Curve")
        alpha = st.slider(
            "α",
            min_value=1.00, max_value=2.50,
            value=1.656, step=0.01,
            help="Headline LSQ = 1.656; CI95 [1.495, 1.837]. "
                 "Mover el slider muestra la sensibilidad de los counterfactuals.",
        )

        st.markdown("##### Δ frecuencias semanales por aerolínea")
        deltas = {}
        for a in airlines:
            deltas[a] = st.slider(
                f"{a} (base = {base_n[a]} vuelos)",
                min_value=-int(base_n[a]),
                max_value=20,
                value=0,
                key=f"delta_{a}",
            )

        st.markdown("##### Nuevo entrante LCC")
        new_share_pct = st.slider(
            "Cuota de frecuencia del nuevo LCC (%)",
            min_value=0.0, max_value=35.0, value=10.0, step=0.5,
        )

    new_share = new_share_pct / 100.0

    n_after = {a: max(base_n[a] + deltas[a], 0) for a in airlines}
    if sum(n_after.values()) == 0:
        st.warning("Todas las aerolíneas en cero — no se puede calcular.")
        return
    share_after = np.array([n_after[a] / sum(n_after.values()) for a in airlines])
    if new_share > 0:
        share_after_new = np.append(share_after * (1 - new_share), new_share)
        labels_new = airlines + ["New LCC"]
    else:
        share_after_new = share_after
        labels_new = airlines

    base_freq_arr = np.array([base_share[a] for a in airlines])
    hhi_base_freq = hhi(base_freq_arr)
    hhi_base_pax = hhi(s_curve(base_freq_arr, alpha))

    hhi_freq_after = hhi(share_after_new)
    hhi_pax_after = hhi(s_curve(share_after_new, alpha))

    with res_col:
        st.markdown("##### Resultados")
        m1, m2 = st.columns(2)
        m1.metric("HHI freq", f"{hhi_freq_after:,.0f}",
                  f"{hhi_freq_after - hhi_base_freq:+,.0f} vs baseline")
        m2.metric("HHI pax (S-Curve)", f"{hhi_pax_after:,.0f}",
                  f"{hhi_pax_after - hhi_base_pax:+,.0f} vs baseline")

        st.markdown("##### Cuotas resultantes")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        cols = [airline_color(a) for a in labels_new]
        ax.bar(labels_new, share_after_new * 100, color=cols, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(share_after_new * 100):
            ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold", color="#0F172A")
        ax.set_ylabel("Frequency share (%)")
        ax.set_ylim(0, max(share_after_new) * 100 * 1.25)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        st.pyplot(fig, width='stretch')

        st.markdown("##### Curva HHI vs cuota de nuevo LCC")
        grid = np.linspace(0.0, 0.35, 100)
        hhi_freq_curve = []
        hhi_pax_curve = []
        for e in grid:
            sh = share_after.copy() if e < 1e-9 else np.append(share_after * (1 - e), e)
            hhi_freq_curve.append(hhi(sh))
            hhi_pax_curve.append(hhi(s_curve(sh, alpha)))
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(grid * 100, hhi_freq_curve, color="#1E3A8A", lw=2, label="HHI freq")
        ax.plot(grid * 100, hhi_pax_curve, ls="--", color="#C8102E", lw=2,
                label="HHI pax (S-Curve)")
        ax.axhline(2500, ls=":", color="#475569", lw=1,
                   label="Umbral alta concentración (2,500)")
        ax.axvline(new_share_pct, ls=":", color="#0F766E", lw=1.4,
                   label=f"Slider actual = {new_share_pct:.1f}%")
        ax.set_xlabel("Cuota frec. nuevo LCC (%)")
        ax.set_ylabel("HHI")
        ax.legend(loc="upper right")
        ax.set_ylim(0, max(hhi_pax_curve) * 1.1)
        st.pyplot(fig, width='stretch')
