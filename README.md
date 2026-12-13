# Virtual-Land_Economics

**Fake Land, Real Rules in Virtual Real Estate** (BAI 2026, IIM Bangalore)
Yalamati Nikhil Souri (IIT Guwahati) and Bindela Ajay Kumar Reddy (Blekinge Institute of Technology)

Do real-estate location rules hold for land in Decentraland across a full boom and bust? The study uses 11,457 LAND sales (2018 to September 2026) in US dollars and compares hedonic regression (OLS), a spatial lag model (SAR), XGBoost and GraphSAGE.

## Contents

| Path | What it is |
|---|---|
| `paper/` | Final paper and abstract (Word and PDF), the submitted dataset (Excel), figure images in `paper/ieee/` |
| `scripts/` | Pipeline, numbered in run order |
| `data/raw/` | Parcel map and sales from Decentraland's public APIs, MANA/USD rates from Yahoo Finance |
| `data/processed/` | Cleaned data, train/test splits, neighbor graph |
| `results/` | Model metrics, coefficients, predictions, robustness checks |
| `figures/` | Exploratory and diagnostic figures |

## Running

Python 3.11.

```
pip install -r requirements.txt
```

Run `scripts/01_fetch_data.py` to `scripts/08_robustness.py` in order, then `11_robustness_plots.py`. `09` builds the paper figures.

Notes:
- The scripts contain absolute paths from the author's machine (`D:\STUDY\RESEARCH WORKS\IIMB BAICONF`). Change them before running elsewhere.
- The MANA/USD history (`data/raw/mana_usd_history.csv`) was downloaded with `yfinance` and is not re-fetched by `01`.
- Re-running `01` fetches newer sales, so numbers can differ from the paper.
- `10_build_ieee_docx.py` builds an earlier draft of the paper and needs the conference Word template, which is not included. The final paper in `paper/` was edited by hand.
