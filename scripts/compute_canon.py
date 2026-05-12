"""
Compute canonical figures from the corrected dataset.
Outputs: output/canon.json
"""
import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
import statsmodels.api as sm
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "vuelos_lim_cuz.csv")
OUT_DIR = os.path.join(ROOT, "output")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV, encoding="utf-8-sig")
direct = df[df["escalas"] == 0].copy()

print(f"Loaded: {len(df)} rows, {len(direct)} direct")

# ===================================================================
# 2.1 - S-CURVE
# ===================================================================
freq_2012 = np.array([0.45, 0.25, 0.20, 0.10])
pax_2012 = np.array([0.58, 0.22, 0.14, 0.06])

def s_curve(f, alpha):
    fa = f ** alpha
    return fa / fa.sum()

def err_lsq(a, f=freq_2012, s=pax_2012):
    return np.sum((s_curve(f, a) - s) ** 2)

alpha_lsq = minimize_scalar(err_lsq, bounds=(0.5, 5.0), method="bounded").x

def neg_loglik(a, f=freq_2012, s=pax_2012):
    p = s_curve(f, a)
    return -np.sum(s * np.log(p))

alpha_mle = minimize_scalar(neg_loglik, bounds=(0.5, 5.0), method="bounded").x

log_s = np.log(pax_2012 / pax_2012[-1])
log_f = np.log(freq_2012 / freq_2012[-1])
slope, _ = np.polyfit(log_f, log_s, 1)
alpha_ols = float(slope)

N_PAX = 1000
N_BOOT = 2000
np.random.seed(42)
boot = []
for _ in range(N_BOOT):
    sample = np.random.multinomial(N_PAX, pax_2012)
    s_b = sample / sample.sum()
    if (s_b > 0).all():
        a_b = minimize_scalar(
            lambda a: err_lsq(a, freq_2012, s_b), bounds=(0.5, 5.0), method="bounded"
        ).x
        boot.append(a_b)
boot = np.array(boot)
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
se_boot = boot.std()

s_pred = s_curve(freq_2012, alpha_lsq)
r2 = 1 - np.sum((pax_2012 - s_pred) ** 2) / np.sum((pax_2012 - pax_2012.mean()) ** 2)
loglik = np.sum(pax_2012 * np.log(s_curve(freq_2012, alpha_lsq)))

print(f"alpha_lsq={alpha_lsq:.4f}  CI=[{ci_lo:.3f},{ci_hi:.3f}]  R2={r2:.4f}")
print(f"alpha_mle={alpha_mle:.4f}  alpha_ols_logratio={alpha_ols:.4f}")

# ===================================================================
# 2.2 - HUB PREMIUM
# ===================================================================
direct_p = direct.dropna(subset=["precio_usd"]).copy()
direct_p["is_latam"] = (direct_p["aerolinea"] == "LATAM").astype(int)

def parse_hour(s):
    s = str(s)
    if "T" in s:
        try:
            return int(s.split("T")[1][:2])
        except Exception:
            pass
    m = re.match(r"(\d{1,2}):(\d{2}) (AM|PM)", s)
    if m:
        h = int(m.group(1))
        ap = m.group(3)
        if ap == "PM" and h < 12:
            h += 12
        if ap == "AM" and h == 12:
            h = 0
        return h
    return np.nan

direct_p["hour"] = direct_p["salida"].apply(parse_hour)

y = np.log(direct_p["precio_usd"])
X = pd.get_dummies(direct_p["fecha_vuelo"], prefix="date", drop_first=True).astype(float)
X["is_latam"] = direct_p["is_latam"].astype(float).values
X = sm.add_constant(X)
res = sm.OLS(y, X).fit(cov_type="HC3")
coef = float(res.params["is_latam"])
se = float(res.bse["is_latam"])
prem = (np.exp(coef) - 1) * 100
ci_l = (np.exp(coef - 1.96 * se) - 1) * 100
ci_h = (np.exp(coef + 1.96 * se) - 1) * 100

X2 = X.copy()
X2["hour"] = direct_p["hour"].astype(float).values
mask2 = ~X2["hour"].isna()
res2 = sm.OLS(y[mask2], X2[mask2]).fit(cov_type="HC3")
coef2 = float(res2.params["is_latam"])
prem2 = (np.exp(coef2) - 1) * 100

latam_mean = direct_p[direct_p["is_latam"] == 1]["precio_usd"].mean()
lcc_mean = direct_p[direct_p["aerolinea"].isin(["JetSMART", "Sky Airline"])][
    "precio_usd"
].mean()
latam_med = direct_p[direct_p["is_latam"] == 1]["precio_usd"].median()
lcc_med = direct_p[direct_p["aerolinea"].isin(["JetSMART", "Sky Airline"])][
    "precio_usd"
].median()
within = []
for d, sub in direct_p.groupby("fecha_vuelo"):
    if "LATAM" in sub["aerolinea"].values and sub["aerolinea"].isin(
        ["JetSMART", "Sky Airline"]
    ).any():
        l = sub[sub["aerolinea"] == "LATAM"]["precio_usd"].mean()
        c = sub[sub["aerolinea"].isin(["JetSMART", "Sky Airline"])]["precio_usd"].mean()
        within.append(l / c - 1)
within_avg = float(np.mean(within) * 100)

print(f"premium_OLS={prem:.2f}%  pooled={((latam_mean/lcc_mean-1)*100):.1f}%")

# ===================================================================
# 2.3 - HHI
# ===================================================================
freq_2026_direct = direct.groupby("aerolinea").size()
shares_d = freq_2026_direct / freq_2026_direct.sum()
ALPHA = float(alpha_lsq)
hhi_freq_d = float(np.sum((shares_d.values * 100) ** 2))
s_pax_d = (shares_d.values ** ALPHA) / np.sum(shares_d.values ** ALPHA)
hhi_pax_d = float(np.sum((s_pax_d * 100) ** 2))

freq_all = df.groupby("aerolinea").size()
shares_all = freq_all / freq_all.sum()
hhi_freq_all = float(np.sum((shares_all.values * 100) ** 2))

hhi_freq_2012 = float(np.sum((freq_2012 * 100) ** 2))
hhi_pax_2012 = float(np.sum((pax_2012 * 100) ** 2))

print(f"HHI freq directos 2026 = {hhi_freq_d:.0f}; HHI pax (S-Curve) = {hhi_pax_d:.0f}")

# ===================================================================
# 2.4 - COUNTERFACTUALS
# ===================================================================
n = freq_2026_direct.copy()
n1 = n.copy()
n1["LATAM"] -= 3
sh1 = n1 / n1.sum()
hhi1_freq = float(np.sum((sh1.values * 100) ** 2))
sp1 = (sh1.values ** ALPHA) / np.sum(sh1.values ** ALPHA)
hhi1_pax = float(np.sum((sp1 * 100) ** 2))

NEW = 0.10
sh2 = np.append(shares_d.values * (1 - NEW), NEW)
hhi2_freq = float(np.sum((sh2 * 100) ** 2))
sp2 = (sh2 ** ALPHA) / np.sum(sh2 ** ALPHA)
hhi2_pax = float(np.sum((sp2 * 100) ** 2))

print(f"Sim1 deltaHHI: freq={hhi1_freq-hhi_freq_d:+.0f} pax={hhi1_pax-hhi_pax_d:+.0f}")
print(f"Sim2 deltaHHI: freq={hhi2_freq-hhi_freq_d:+.0f} pax={hhi2_pax-hhi_pax_d:+.0f}")

# ===================================================================
# Save canon to JSON
# ===================================================================
canon = {
    "data": {
        "n_rows": int(len(df)),
        "n_direct": int(len(direct)),
        "flight_dates": sorted(df["fecha_vuelo"].unique().tolist()),
        "airlines": df["aerolinea"].value_counts().to_dict(),
        "direct_by_airline": direct["aerolinea"].value_counts().to_dict(),
    },
    "s_curve": {
        "alpha_lsq_main": round(float(alpha_lsq), 4),
        "alpha_mle": round(float(alpha_mle), 4),
        "alpha_ols_logratio": round(float(alpha_ols), 4),
        "bootstrap_mean": round(float(boot.mean()), 4),
        "bootstrap_se": round(float(se_boot), 4),
        "bootstrap_ci_95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "r2_in_sample": round(float(r2), 4),
        "loglik": round(float(loglik), 4),
        "n_obs": int(len(freq_2012)),
        "method_main": "LSQ on DGAC-MTC 2012 shares; multinomial bootstrap N_pax=1000, B=2000",
    },
    "hub_premium": {
        "method_main": "OLS log(price) ~ LATAM + date FE; HC3 robust SE",
        "coef_main": round(coef, 4),
        "se_main": round(se, 4),
        "premium_pct_main": round(float(prem), 2),
        "ci_95_pct": [round(float(ci_l), 2), round(float(ci_h), 2)],
        "r2_main": round(float(res.rsquared), 4),
        "n_obs": int(len(y)),
        "sensitivity": {
            "with_hour_control_pct": round(float(prem2), 2),
            "pooled_mean_ratio_pct": round(float((latam_mean / lcc_mean - 1) * 100), 2),
            "median_ratio_pct": round(float((latam_med / lcc_med - 1) * 100), 2),
            "within_date_avg_pct": round(within_avg, 2),
        },
    },
    "hhi": {
        "freq_2026_direct": round(hhi_freq_d, 0),
        "pax_2026_direct": round(hhi_pax_d, 0),
        "freq_2026_all_flights": round(hhi_freq_all, 0),
        "freq_2012": round(hhi_freq_2012, 0),
        "pax_2012": round(hhi_pax_2012, 0),
    },
    "counterfactuals": {
        "sim1_latam_minus3": {
            "hhi_freq_baseline": round(hhi_freq_d, 0),
            "hhi_freq_after": round(hhi1_freq, 0),
            "delta_freq": round(hhi1_freq - hhi_freq_d, 0),
            "hhi_pax_baseline": round(hhi_pax_d, 0),
            "hhi_pax_after": round(hhi1_pax, 0),
            "delta_pax": round(hhi1_pax - hhi_pax_d, 0),
        },
        "sim2_new_lcc_10pct": {
            "hhi_freq_baseline": round(hhi_freq_d, 0),
            "hhi_freq_after": round(hhi2_freq, 0),
            "delta_freq": round(hhi2_freq - hhi_freq_d, 0),
            "hhi_pax_baseline": round(hhi_pax_d, 0),
            "hhi_pax_after": round(hhi2_pax, 0),
            "delta_pax": round(hhi2_pax - hhi_pax_d, 0),
        },
    },
}

with open(os.path.join(OUT_DIR, "canon.json"), "w", encoding="utf-8") as f:
    json.dump(canon, f, indent=2, ensure_ascii=False)
print(f"Saved {os.path.join(OUT_DIR, 'canon.json')}")
