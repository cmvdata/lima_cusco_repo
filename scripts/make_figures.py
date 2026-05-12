"""Generate all paper figures into output/figuras/ at >=150 DPI."""

from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lim_cuz import (
    AIRLINE_COLORS,
    DATA_2012,
    apply_matplotlib_theme,
    bootstrap_alpha,
    counterfactual_latam_minus,
    counterfactual_new_lcc,
    estimate_hub_premium,
    fit_alpha_lsq,
    fit_alpha_mle,
    fit_alpha_logratio,
    frequency_shares,
    hhi,
    load_clean_csv,
    s_curve,
)

apply_matplotlib_theme()
OUT = os.path.join(ROOT, "output", "figuras")
os.makedirs(OUT, exist_ok=True)


def color_for(name: str) -> str:
    return AIRLINE_COLORS.get(name, "#475569")


def save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUT, f"{name}.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def main() -> None:
    df = load_clean_csv(os.path.join(ROOT, "data", "vuelos_lim_cuz.csv"))
    direct = df[df["escalas"] == 0].copy()
    freq_2026 = frequency_shares(df, only_direct=True)

    # S-Curve fit
    boot = bootstrap_alpha(
        DATA_2012["cuota_frecuencias"].values,
        DATA_2012["cuota_pasajeros"].values,
        n_pax=1000, n_boot=2000, seed=42,
    )
    alpha_lsq = fit_alpha_lsq(
        DATA_2012["cuota_frecuencias"].values,
        DATA_2012["cuota_pasajeros"].values,
    )

    # ---------- FIGURE 1: market structure 2026 ----------
    print("Figure 1: market structure 2026")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cols = [color_for(a) for a in freq_2026["aerolinea"]]
    axes[0].bar(freq_2026["aerolinea"], freq_2026["share"] * 100,
                color=cols, edgecolor="white", linewidth=1.5)
    for i, v in enumerate(freq_2026["share"] * 100):
        axes[0].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[0].set_ylabel("Frequency share (%)")
    axes[0].set_title("LIM-CUZ frequency shares (2026, direct)")
    axes[0].set_ylim(0, freq_2026["share"].max() * 100 * 1.2)

    price_by = direct.dropna(subset=["precio_usd"]).groupby("aerolinea")["precio_usd"].mean()
    price_by = price_by.reindex(freq_2026["aerolinea"])
    axes[1].bar(price_by.index, price_by.values, color=cols, edgecolor="white", linewidth=1.5)
    for i, v in enumerate(price_by.values):
        axes[1].text(i, v + 1, f"${v:.0f}", ha="center", fontweight="bold")
    axes[1].set_ylabel("Average one-way fare (USD)")
    axes[1].set_title("Mean fare by airline (2026, direct)")
    axes[1].set_ylim(0, max(price_by.values) * 1.2)
    save(fig, "01_market_structure_2026")

    # ---------- FIGURE 2: 2012 vs 2026 (HHI + shares) ----------
    print("Figure 2: 2012 vs 2026")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sh_12 = DATA_2012["cuota_frecuencias"].values
    al_12 = DATA_2012["aerolinea"].tolist()
    cols_12 = [color_for(a) for a in al_12]
    axes[0].pie(sh_12, labels=al_12, colors=cols_12, autopct="%1.1f%%",
                startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title("Frequency shares 2012\n(DGAC-MTC Peru)")

    cols_26 = [color_for(a) for a in freq_2026["aerolinea"]]
    axes[1].pie(freq_2026["share"], labels=freq_2026["aerolinea"], colors=cols_26,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Frequency shares 2026\n(Skyscanner + Google Flights)")
    save(fig, "02_shares_2012_vs_2026")

    print("Figure 3: HHI bars")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    hhi_freq_2012 = hhi(DATA_2012["cuota_frecuencias"].values)
    hhi_pax_2012 = hhi(DATA_2012["cuota_pasajeros"].values)
    hhi_freq_2026 = hhi(freq_2026["share"].values)
    hhi_pax_2026 = hhi(s_curve(freq_2026["share"].values, alpha_lsq))
    cats = ["HHI freq 2012", "HHI pax 2012", "HHI freq 2026", "HHI pax 2026"]
    vals = [hhi_freq_2012, hhi_pax_2012, hhi_freq_2026, hhi_pax_2026]
    cols = ["#94A3B8", "#475569", "#1E3A8A", "#0F172A"]
    bars = ax.bar(cats, vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 80,
                f"{v:,.0f}", ha="center", fontweight="bold")
    ax.axhline(2500, ls="--", color="#DC2626", lw=1.2, label="High concentration (2,500)")
    ax.axhline(1500, ls=":",  color="#475569", lw=1.0, label="Competitive ceiling (1,500)")
    ax.set_ylabel("HHI")
    ax.set_title("Market concentration: 2012 vs 2026")
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(vals) * 1.15)
    save(fig, "03_hhi_2012_vs_2026")

    # ---------- FIGURE 4: S-Curve fit ----------
    print("Figure 4: S-Curve fit")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    f_grid = np.linspace(0.01, 0.99, 200)
    s_a1 = f_grid
    s_a172 = f_grid**alpha_lsq / (f_grid**alpha_lsq + (1-f_grid)**alpha_lsq)
    s_a25 = f_grid**2.5 / (f_grid**2.5 + (1-f_grid)**2.5)
    axes[0].plot(f_grid*100, s_a1*100, ls="--", color="#475569", label="α=1.00 (linear)")
    axes[0].plot(f_grid*100, s_a172*100, color="#1E3A8A", lw=2.5,
                 label=f"α={alpha_lsq:.3f} (estimated, LIM-CUZ 2012)")
    axes[0].plot(f_grid*100, s_a25*100, color="#C8102E", lw=1.5,
                 label="α=2.50 (high frequency dominance)")
    axes[0].fill_between(f_grid*100, s_a1*100, s_a172*100, color="#1E3A8A", alpha=0.10)
    axes[0].set_xlim(0, 100); axes[0].set_ylim(0, 100)
    axes[0].set_xlabel("Frequency share (%)")
    axes[0].set_ylabel("Predicted passenger share (%)")
    axes[0].set_title("S-Curve mapping (duopoly view)")
    axes[0].legend(loc="upper left")

    s_pred_2026 = s_curve(freq_2026["share"].values, alpha_lsq)
    axes[1].plot(f_grid*100, s_a172*100, color="#1E3A8A", lw=1.6, alpha=0.5,
                 label="S-Curve fitted")
    axes[1].plot(f_grid*100, s_a1*100, ls="--", color="#94A3B8", lw=1, label="45° line")
    for a, f, s in zip(freq_2026["aerolinea"], freq_2026["share"], s_pred_2026):
        axes[1].scatter(f*100, s*100, s=160, color=color_for(a), zorder=5,
                        edgecolor="white", linewidth=1.5)
        axes[1].annotate(a, (f*100, s*100), xytext=(6, 5), textcoords="offset points",
                         fontsize=10, fontweight="bold")
    axes[1].set_xlim(0, 100); axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("Frequency share (%)")
    axes[1].set_ylabel("Predicted passenger share (%)")
    axes[1].set_title("LIM-CUZ 2026: position on the curve")
    axes[1].legend(loc="lower right")
    save(fig, "04_scurve_fit")

    # ---------- FIGURE 5: bootstrap distribution of alpha ----------
    print("Figure 5: bootstrap alpha")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(boot["samples"], bins=40, color="#1E3A8A", edgecolor="white", alpha=0.85)
    ax.axvline(alpha_lsq, color="#C8102E", lw=2.0, label=f"Point estimate α = {alpha_lsq:.3f}")
    ax.axvline(boot["ci_95"][0], color="#0F172A", ls="--", lw=1.0,
               label=f"95% CI = [{boot['ci_95'][0]:.3f}, {boot['ci_95'][1]:.3f}]")
    ax.axvline(boot["ci_95"][1], color="#0F172A", ls="--", lw=1.0)
    ax.set_xlabel("α (S-Curve exponent)")
    ax.set_ylabel("Bootstrap frequency")
    ax.set_title(f"Bootstrap distribution of α (B={len(boot['samples'])}, N_pax=1000)")
    ax.legend()
    save(fig, "05_alpha_bootstrap")

    # ---------- FIGURE 6: hub premium (price distributions by airline + date FE) ----------
    print("Figure 6: hub premium")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    direct_p = direct.dropna(subset=["precio_usd"])
    plot_data = []
    plot_colors = []
    plot_labels = []
    for a in ["LATAM", "JetSMART", "Sky Airline"]:
        sub = direct_p[direct_p["aerolinea"] == a]["precio_usd"].values
        if len(sub):
            plot_data.append(sub)
            plot_colors.append(color_for(a))
            plot_labels.append(a)
    bp = axes[0].boxplot(plot_data, patch_artist=True, labels=plot_labels,
                          medianprops={"color": "white", "linewidth": 2})
    for patch, c in zip(bp["boxes"], plot_colors):
        patch.set_facecolor(c); patch.set_alpha(0.9)
    axes[0].set_ylabel("One-way fare (USD)")
    axes[0].set_title("Fare distribution by airline (direct, 2026)")

    # Within-date premium
    rows = []
    for d, sub in direct_p.groupby("fecha_vuelo"):
        if "LATAM" in sub["aerolinea"].values and sub["aerolinea"].isin(["JetSMART", "Sky Airline"]).any():
            l = sub[sub["aerolinea"] == "LATAM"]["precio_usd"].mean()
            c = sub[sub["aerolinea"].isin(["JetSMART", "Sky Airline"])]["precio_usd"].mean()
            rows.append({"date": d, "premium": (l/c - 1) * 100})
    wd = pd.DataFrame(rows)
    axes[1].bar(wd["date"], wd["premium"], color="#1E3A8A", edgecolor="white", linewidth=1.5)
    for i, v in enumerate(wd["premium"]):
        axes[1].text(i, v + 1.5, f"+{v:.0f}%", ha="center", fontweight="bold")
    axes[1].axhline(wd["premium"].mean(), ls="--", color="#C8102E",
                    label=f"Avg = +{wd['premium'].mean():.1f}%")
    axes[1].set_ylabel("LATAM / LCC premium (%)")
    axes[1].set_title("Within-date hub premium")
    axes[1].legend()
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")
    save(fig, "06_hub_premium")

    # ---------- FIGURE 7: counterfactuals ----------
    print("Figure 7: counterfactuals")
    fig, ax = plt.subplots(figsize=(9, 5))
    entry_grid = np.linspace(0.0, 0.35, 100)
    hhi_freq_curve = []
    hhi_pax_curve = []
    base_shares = freq_2026["share"].values
    for e in entry_grid:
        if e < 1e-9:
            sh = base_shares.copy()
        else:
            sh = np.append(base_shares * (1 - e), e)
        hhi_freq_curve.append(hhi(sh))
        hhi_pax_curve.append(hhi(s_curve(sh, alpha_lsq)))
    ax.plot(entry_grid*100, hhi_freq_curve, color="#1E3A8A", lw=2,
            label="HHI (frequency)")
    ax.plot(entry_grid*100, hhi_pax_curve, ls="--", color="#C8102E", lw=2,
            label="HHI (passenger, S-Curve)")
    ax.axhline(2500, color="#475569", ls=":", lw=1, label="High concentration threshold")
    ax.axvline(10, color="#0F766E", ls=":", lw=1.5, label="Sim 2: 10% entry")
    ax.set_xlabel("New LCC frequency share (%)")
    ax.set_ylabel("HHI")
    ax.set_title("HHI sensitivity to new LCC entry (LIM-CUZ 2026)")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(hhi_pax_curve) * 1.1)
    save(fig, "07_counterfactual_entry")

    # ---------- FIGURE 8: counterfactual bar comparison ----------
    print("Figure 8: counterfactual delta HHI")
    cf1 = counterfactual_latam_minus(freq_2026, 3, alpha_lsq)
    cf2 = counterfactual_new_lcc(freq_2026, 0.10, alpha_lsq)
    base_freq = hhi(freq_2026["share"].values)
    base_pax = hhi(s_curve(freq_2026["share"].values, alpha_lsq))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cats = ["Baseline", "Sim 1\nLATAM −3", "Sim 2\nNew LCC 10%"]
    freq_v = [base_freq, cf1["hhi_freq"], cf2["hhi_freq"]]
    pax_v = [base_pax, cf1["hhi_pax"], cf2["hhi_pax"]]
    x = np.arange(len(cats)); w = 0.38
    b1 = ax.bar(x - w/2, freq_v, w, color="#1E3A8A", label="HHI freq")
    b2 = ax.bar(x + w/2, pax_v, w, color="#C8102E", label="HHI pax (S-Curve)")
    for b, v in zip(b1, freq_v):
        ax.text(b.get_x()+b.get_width()/2, v+60, f"{v:,.0f}",
                ha="center", fontweight="bold", fontsize=10)
    for b, v in zip(b2, pax_v):
        ax.text(b.get_x()+b.get_width()/2, v+60, f"{v:,.0f}",
                ha="center", fontweight="bold", fontsize=10)
    ax.axhline(2500, color="#475569", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("HHI")
    ax.set_title("Counterfactual scenarios vs baseline")
    ax.legend()
    ax.set_ylim(0, max(pax_v) * 1.2)
    save(fig, "08_counterfactual_bars")

    # Persist canon for paper templating
    canon = json.load(open(os.path.join(ROOT, "output", "canon.json"), encoding="utf-8"))
    print("Done. Figures saved to:", OUT)


if __name__ == "__main__":
    main()
