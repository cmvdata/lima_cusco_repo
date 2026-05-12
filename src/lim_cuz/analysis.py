"""Core analysis: S-Curve, HHI, hub premium, counterfactuals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar

DATA_2012 = pd.DataFrame({
    "aerolinea": ["LAN Peru", "TACA Peru", "Star Peru", "Peruvian Airlines"],
    "cuota_frecuencias": [0.45, 0.25, 0.20, 0.10],
    "cuota_pasajeros":   [0.58, 0.22, 0.14, 0.06],
    "precio_medio_usd":  [145, 130, 110, 95],
    "tipo": ["FSC", "FSC", "Regional", "Regional"],
})


def s_curve(freq_shares: np.ndarray, alpha: float) -> np.ndarray:
    f = np.asarray(freq_shares, dtype=float)
    fa = f ** alpha
    return fa / fa.sum()


def hhi(shares: np.ndarray) -> float:
    s = np.asarray(shares, dtype=float)
    return float(np.sum((s * 100) ** 2))


def classify_hhi(h: float) -> str:
    if h < 1500:
        return "COMPETITIVE"
    if h < 2500:
        return "MODERATELY CONCENTRATED"
    return "HIGHLY CONCENTRATED"


def fit_alpha_lsq(freq, pax) -> float:
    f = np.asarray(freq, dtype=float)
    s = np.asarray(pax, dtype=float)
    res = minimize_scalar(
        lambda a: np.sum((s_curve(f, a) - s) ** 2),
        bounds=(0.5, 5.0), method="bounded",
    )
    return float(res.x)


def fit_alpha_mle(freq, pax) -> float:
    f = np.asarray(freq, dtype=float)
    s = np.asarray(pax, dtype=float)
    res = minimize_scalar(
        lambda a: -np.sum(s * np.log(s_curve(f, a))),
        bounds=(0.5, 5.0), method="bounded",
    )
    return float(res.x)


def fit_alpha_logratio(freq, pax) -> float:
    f = np.asarray(freq, dtype=float)
    s = np.asarray(pax, dtype=float)
    log_f = np.log(f / f[-1])
    log_s = np.log(s / s[-1])
    slope, _ = np.polyfit(log_f, log_s, 1)
    return float(slope)


def bootstrap_alpha(freq, pax, n_pax: int = 1000, n_boot: int = 2000,
                    seed: int = 42) -> dict:
    f = np.asarray(freq, dtype=float)
    s = np.asarray(pax, dtype=float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        sample = rng.multinomial(n_pax, s)
        sb = sample / sample.sum()
        if (sb > 0).all():
            out.append(fit_alpha_lsq(f, sb))
    arr = np.asarray(out)
    return {
        "samples": arr,
        "mean": float(arr.mean()),
        "se": float(arr.std()),
        "ci_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
    }


def estimate_hub_premium(
    df_direct: pd.DataFrame,
    log: bool = True,
    add_hour: bool = False,
    cov_type: str = "HC3",
) -> dict:
    d = df_direct.dropna(subset=["precio_usd"]).copy()
    d["is_latam"] = (d["aerolinea"] == "LATAM").astype(float)
    y = np.log(d["precio_usd"]) if log else d["precio_usd"].astype(float)
    X = pd.get_dummies(d["fecha_vuelo"], prefix="date", drop_first=True).astype(float)
    X["is_latam"] = d["is_latam"].values
    if add_hour:
        h = d["salida"].astype(str).str.extract(r"T(\d{2}):", expand=False).astype(float)
        X["hour"] = h.values
        mask = ~X["hour"].isna()
        X, y = X[mask], y[mask]
    X = sm.add_constant(X)
    res = sm.OLS(y, X).fit(cov_type=cov_type)
    coef = float(res.params["is_latam"])
    se = float(res.bse["is_latam"])
    if log:
        prem = (np.exp(coef) - 1) * 100
        ci = [(np.exp(coef - 1.96 * se) - 1) * 100,
              (np.exp(coef + 1.96 * se) - 1) * 100]
    else:
        const = float(res.params["const"])
        prem = coef / const * 100
        ci = [(coef - 1.96 * se) / const * 100,
              (coef + 1.96 * se) / const * 100]
    return {
        "coef": coef,
        "se": se,
        "premium_pct": float(prem),
        "ci_95_pct": [float(ci[0]), float(ci[1])],
        "r2": float(res.rsquared),
        "n": int(res.nobs),
        "result": res,
    }


def counterfactual_latam_minus(freq_table: pd.DataFrame, drop_n: int,
                               alpha: float) -> dict:
    df = freq_table.copy()
    df = df.set_index("aerolinea") if "aerolinea" in df.columns else df
    df.loc["LATAM", "n_vuelos"] = max(int(df.loc["LATAM", "n_vuelos"]) - drop_n, 0)
    df["share"] = df["n_vuelos"] / df["n_vuelos"].sum()
    s_pax = s_curve(df["share"].values, alpha)
    return {
        "frequencies": df.reset_index(),
        "hhi_freq": hhi(df["share"].values),
        "hhi_pax": hhi(s_pax),
        "pax_shares": s_pax,
    }


def counterfactual_new_lcc(freq_table: pd.DataFrame, new_share: float,
                           alpha: float, name: str = "New LCC") -> dict:
    base = freq_table["share"].values
    new_shares = np.append(base * (1 - new_share), new_share)
    airlines = list(freq_table["aerolinea"].values) + [name]
    s_pax = s_curve(new_shares, alpha)
    return {
        "airlines": airlines,
        "freq_shares": new_shares,
        "hhi_freq": hhi(new_shares),
        "hhi_pax": hhi(s_pax),
        "pax_shares": s_pax,
    }
