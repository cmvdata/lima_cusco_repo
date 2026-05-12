# Lima–Cusco: The Most Concentrated Domestic Air Route in Peru

**Frequency dominance creates a structural moat that LCC entry alone can't break — even after four Peruvian carriers collapsed.**

<p align="center">
  <img src="output/figuras/03_hhi_2012_vs_2026.png" width="780" alt="HHI evolution on Lima-Cusco between 2012 and 2026"/>
</p>

Lima–Cusco is Peru's most important domestic corridor, connecting the capital to Machu Picchu. Between 2019 and 2023, four Peruvian carriers exited the market (LC Perú, Peruvian Airlines, Viva Air, Star Perú), leaving LATAM dominant against two LCC challengers (JetSMART, Sky Airline). This project asks: did the surviving market reach competition, or is the corridor now a textbook case of structural concentration?

## Headline result

- **HHI (frequency-based, 2026): 3,953.** The DOJ flags anything above 2,500 as "highly concentrated".
- **HHI (passenger-based, 2026): 5,004.** Even higher, because the S-curve amplifies frequency advantage into seat-share.
- **LATAM hub premium: +44.2%** over LCC rivals (OLS log-price + date fixed effects, HC3 SE, n=235, R²=0.46).
- A counterfactual new LCC at 10% frequency share would move HHI by only **−651** — far from de-concentration.

## Why this is non-obvious

- LCC entry usually erodes hub premiums; here the premium **persists** because LATAM holds frequency dominance, which is the binding constraint on the corridor.
- The **S-curve coefficient α = 1.66** explains the persistence: passenger share grows more than proportionally with frequency share. A 50% frequency share converts into ~75% seat-share.
- Counterfactual sweep: even removing 3 LATAM frequencies barely moves HHI (Δ = −36 frequency / −88 passenger). The market structure is sticky.

## How it works

- **S-curve estimation** via three independent methods (LSQ headline, MLE multinomial, log-ratio OLS), bootstrapped 2,000 times.
- **HHI decomposition** by frequency and by passengers (S-curve mapping).
- **Hub premium** estimated via OLS on log-price with date fixed effects and HC3 robust SE; cross-checked against pooled-mean, median, and within-date averages.
- **Counterfactual simulations**: LATAM frequency cuts, new-LCC entry, and capacity expansion scenarios.
- Single end-to-end Jupyter notebook, fully reproducible.

## Stack

Python · pandas · statsmodels · Streamlit

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/00_lima_cusco_master.ipynb
streamlit run app/app.py
```

## More

- **Paper (LaTeX)**: [`paper/lima_cusco_paper.tex`](paper/lima_cusco_paper.tex)
- **Canonical results (JSON)**: [`output/canon.json`](output/canon.json)
- **All figures**: [`output/figuras/`](output/figuras/)
