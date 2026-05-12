"""Regenerate output/figuras/04_scurve_fit.png with non-overlapping labels."""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lim_cuz import (
    DATA_2012,
    apply_matplotlib_theme,
    fit_alpha_lsq,
    frequency_shares,
    load_clean_csv,
    s_curve,
)
from lim_cuz.theme import airline_color

apply_matplotlib_theme()

OUT = os.path.join(ROOT, "output", "figuras", "04_scurve_fit.png")

df = load_clean_csv(os.path.join(ROOT, "data", "vuelos_lim_cuz.csv"))
freq_2026 = frequency_shares(df, only_direct=True)
alpha_lsq = fit_alpha_lsq(
    DATA_2012["cuota_frecuencias"].values,
    DATA_2012["cuota_pasajeros"].values,
)

# Manual label offsets that pull JetSMART above-right and Sky Airline
# below-left of the marker so the labels never overlap regardless of how
# close the two frequency shares are (24.3% vs 22.1%).
LABEL_OFFSETS = {
    "LATAM": (8, 6, "left"),
    "Sky Airline": (-8, 12, "right"),
    "JetSMART": (8, -16, "left"),
    "Avianca": (8, 6, "left"),
    "Boliviana de Aviación": (8, 6, "left"),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
f_grid = np.linspace(0.01, 0.99, 200)
s_a1 = f_grid
s_a172 = f_grid**alpha_lsq / (f_grid**alpha_lsq + (1 - f_grid)**alpha_lsq)
s_a25 = f_grid**2.5 / (f_grid**2.5 + (1 - f_grid)**2.5)

axes[0].plot(f_grid * 100, s_a1 * 100, ls="--", color="#475569", label="α=1.00 (linear)")
axes[0].plot(f_grid * 100, s_a172 * 100, color="#1E3A8A", lw=2.5,
             label=f"α={alpha_lsq:.3f} (estimated, LIM-CUZ 2012)")
axes[0].plot(f_grid * 100, s_a25 * 100, color="#C8102E", lw=1.5,
             label="α=2.50 (high frequency dominance)")
axes[0].fill_between(f_grid * 100, s_a1 * 100, s_a172 * 100,
                     color="#1E3A8A", alpha=0.10)
axes[0].set_xlim(0, 100)
axes[0].set_ylim(0, 100)
axes[0].set_xlabel("Frequency share (%)")
axes[0].set_ylabel("Predicted passenger share (%)")
axes[0].set_title("S-Curve mapping (duopoly view)")
axes[0].legend(loc="upper left")

s_pred_2026 = s_curve(freq_2026["share"].values, alpha_lsq)
axes[1].plot(f_grid * 100, s_a172 * 100, color="#1E3A8A", lw=1.6, alpha=0.5,
             label="S-Curve fitted")
axes[1].plot(f_grid * 100, s_a1 * 100, ls="--", color="#94A3B8", lw=1, label="45° line")

for a, f, s in zip(freq_2026["aerolinea"], freq_2026["share"], s_pred_2026):
    axes[1].scatter(f * 100, s * 100, s=160, color=airline_color(a), zorder=5,
                    edgecolor="white", linewidth=1.5)
    dx, dy, ha = LABEL_OFFSETS.get(a, (8, 6, "left"))
    # Connector line from marker to text so the offset stays readable
    axes[1].annotate(
        a,
        xy=(f * 100, s * 100),
        xytext=(dx, dy), textcoords="offset points",
        ha=ha, va="center",
        fontsize=10, fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8,
                        shrinkA=4, shrinkB=2, alpha=0.7),
    )

axes[1].set_xlim(0, 100)
axes[1].set_ylim(0, 100)
axes[1].set_xlabel("Frequency share (%)")
axes[1].set_ylabel("Predicted passenger share (%)")
axes[1].set_title("LIM-CUZ 2026: position on the curve")
axes[1].legend(loc="lower right")

fig.savefig(OUT, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT}")
