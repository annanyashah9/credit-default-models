# Credit Default Prediction — Comparative Study

Predict the 12-month probability of default (PD) for US public companies using three
different approaches on the **same** firm universe, then compare them on the **same**
metrics.

## Three modelling tracks

1. **Structural — Merton distance-to-default.** Implemented from the option-pricing
   math: equity is a call option on firm assets; solve for asset value and volatility,
   then derive distance-to-default and PD.
2. **Reduced-form hazard model.** Discrete-time, Shumway-style hazard using financial
   ratios and market variables.
3. **Machine learning — LightGBM.** Gradient-boosted trees on financial ratios + market
   variables, with the Merton distance-to-default fed in as a feature.

All three are evaluated with one shared metrics harness so the comparison is apples-to-apples.

## Data sources

| Source | Use | Notes |
| --- | --- | --- |
| SEC EDGAR API (`data.sec.gov`) | Financials | No API key. 10 req/sec limit; descriptive User-Agent required. |
| yfinance (Stooq fallback) | Prices | |
| LoPucki Bankruptcy Research Database | Default labels | Coverage through Dec 2022. |
| `company_tickers.json` | Ticker → CIK map | |

Raw downloaded data is **never** committed (`data/raw/`, `data/interim/` are gitignored).
Only the code that fetches it is committed.

## Repository layout

```
src/
  ingest/      edgar.py, prices.py, labels.py     # fetch raw data
  features/    build_features.py                   # point-in-time panel + features
  models/      merton.py, hazard.py, ml.py         # the three tracks
  evaluation/  metrics.py                          # shared metrics harness
notebooks/     exploratory analysis
tests/         quick checks
config.yaml    all paths, dates, credentials, hyperparameters
```

## Setup

Requires **Python 3.11+**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS only:** LightGBM needs the OpenMP runtime, which is not a pip dependency.
Install it once with Homebrew:

```bash
brew install libomp
```

Configure `config.yaml` — in particular the EDGAR `user_agent` / `contact_email`.

## Pipeline run order

Work proceeds one stage at a time, in order:

```
ingest  ->  features  ->  models  ->  evaluation
```

## Modelling standards

- Validation is **always out-of-time** (train earlier years, test later) — never random splits.
- Features use only data available at the prediction date — no lookahead leakage.
- Report discrimination (Gini/Accuracy Ratio, AUC, KS) **and** calibration
  (reliability curve, Brier).
- Defaults are rare — class imbalance is handled explicitly; raw accuracy is not used.

## Data availability & known limitations

This project deliberately uses **only free data sources**, which imposes real constraints.
We document them because they shape the sample and the fair interpretation of results.

- **Default window is the XBRL era (~2011 onward).** EDGAR's `companyfacts` API returns only
  XBRL-tagged financials, which began ~2009 and matured shortly after. Firms that defaulted
  earlier (e.g. Lehman, Washington Mutual, GM in 2008–09) have **no structured financials**,
  so they cannot carry accounting features. Of ~990 LoPucki defaults, ~290 distinct firms
  fall in the usable XBRL-era window.
- **Financials & labels are survivorship-bias-free.** `companyfacts` is keyed by CIK and
  covers delisted firms; LoPucki cases link to EDGAR by the pre-bankruptcy CIK (`CikBefore`).
  Delisted defaulters are therefore present in the financial panel and the label set.
- **Prices are not survivorship-bias-free.** Free price sources (Yahoo/yfinance, Stooq) retain
  history only for currently/recently **listed** tickers — they purge or block delisted
  symbols. So delisted defaulters have **no price history**, and their market-based features
  (equity value, equity volatility, momentum) remain missing. Survivorship-bias-free prices
  for delisted firms require a paid/academic source (e.g. CRSP via WRDS, or Sharadar), which
  this project does not use.
- **Consequences per model track:**
  - **Reduced-form hazard and ML** are built on **accounting-only** features so the defaulted
    and non-defaulted classes are sourced identically (no survivorship/missing-data proxy).
    These run on the full, unbiased sample. Market variables are an optional add-on view, used
    only where prices exist.
  - **Merton (structural)** requires equity value and volatility, so it is computed and
    evaluated only on the **price-covered subset** (survivors and relisted firms). It is
    implemented in full; its coverage of the default class is partial, and that coverage is
    reported alongside the metrics. This is an inherent limitation of the free-data setting,
    not a modelling defect.

## Tests

```bash
python -m pytest tests/
```
