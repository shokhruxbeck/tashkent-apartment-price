# Tashkent Apartment Price Estimator

End-to-end machine-learning project: collect real listings → clean them → beat a simple baseline →
serve the model as a REST API (FastAPI) in a Docker container, with a small web form.

**Live demo:** https://tashkent-apartment-price.onrender.com · **API docs:** `/docs`

![Predicted vs actual](docs/predicted_vs_actual.png)

## What it does
Give it a district, area, rooms, floor, building type and renovation level. It returns an estimated
asking price **and a likely range** (calibrated so about 80% of real listings fall inside it), in USD and UZS.

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" -d '{
  "district":"Mirabad","area_m2":60,"rooms":2,"floor":4,"floors_total":9,
  "building_type":"new","renovation":"good"}'
```

## Results
<!-- METRICS:START -->
| Model | Median error | Mean error (MAPE) | MAE (USD) | R² |
|---|---|---|---|---|
| Baseline: district median price/m² × area | 18.2% | 23.3% | $32,130 | 0.57 |
| **Gradient boosting** | **10.5%** | **14.8%** | **$20,888** | **0.79** |

Evaluated on 2,036 held-out listings (trained on 8,140). The 10–90% price range contains the
true asking price for **81%** of held-out listings. Data: real listings.
<!-- METRICS:END -->

**Key findings** (from `notebooks/03_baseline_and_model.ipynb`)
- Apartment area explains most of the price, then district; floor position barely matters once building height is known.
- The model roughly halves the unexplained variance (R² 0.57 → 0.79) and cuts the median error from 18% to ~10%.
- Central, expensive districts (Mirabad, Mirzo-Ulugbek) are hardest to price; outer districts (Sergeli, Uchtepa) are easiest.

![Error by district](docs/error_by_district.png)

The baseline is the rule a human would use: *median price per m² in the district × area*. The model is only
worth deploying because it beats that rule.

## Data
16,311 listings of apartments for sale in Tashkent, collected on 2026-12-25 from OLX.uz's public listings API
(`apartment_price/collect.py`: honest User-Agent, 1.5 s between requests, capped sample of 150 listings per
district × area-band so all apartment sizes are represented). After cleaning — duplicate ads (21%), impossible
values, price outliers and listings older than 180 days removed — **10,176 listings** remain
(80% train / 20% test). Raw data is not committed; see OLX's terms of use before collecting or sharing it.

## Pipeline
| Step | Notebook / code | What happens |
|---|---|---|
| 1. Collect | `notebooks/01_collect_data.ipynb` | Public listings saved to `data/raw/listings.csv` |
| 2. Clean + explore | `notebooks/02_clean_and_explore.ipynb`, `apartment_price/cleaning.py` | Currency to USD, district names unified, impossible values, outliers and duplicates removed — every rule reports how many rows it dropped |
| 3. Model | `notebooks/03_baseline_and_model.ipynb`, `apartment_price/train.py` | Baseline vs gradient boosting on log(price); error analysis; permutation importance |
| 4. Serve | `api/main.py` | FastAPI with input validation (`422` on impossible apartments) and a web form at `/` |
| 5. Ship | `Dockerfile` | Slim non-root image with health check |

## Run it
```bash
pip install -r requirements.txt
pytest                                   # 15 tests: cleaning rules, model quality, API behaviour
uvicorn api.main:app --reload            # http://localhost:8000
```

Docker:
```bash
docker build -t tashkent-price .
docker run -p 8000:8000 tashkent-price
```
The container reads `PORT` (default 8000), so it runs on any container host.

**Deploy (free, ~5 min):** on [Render](https://render.com) choose *New → Blueprint*, select this repo and apply. `render.yaml` does the rest. The free plan sleeps when idle, so the first request after a pause takes about a minute.

## Project layout
```
apartment_price/   schema, cleaning, features, training, prediction (importable package)
api/               FastAPI app + web form
notebooks/         Colab notebooks for each step
scripts/           synthetic test data generator, README metrics filler
tests/             pytest suite
models/            model.joblib, metrics.json, pinned library versions
```

## Limitations (read before trusting a number)
- The data are **asking prices from listings**, not final sale prices. Negotiated prices are usually lower.
- One snapshot in time (listings from the last 180 days); the market moves, so the model needs retraining on fresh listings.
- Exact duplicate ads are removed, but near-duplicates (the same flat reposted with a slightly different price) may remain and can make test results look a little better than reality.
- The data is a capped sample per district × size slice, not the full market; OLX has 11 Tashkent districts (no separate Yangihayot).
- No street-level location, building age or view — two apartments with identical inputs can differ a lot.
- Prices in UZS are converted at a fixed rate stored with the model (see `uzs_per_usd` in `models/metrics.json`).
- Not a formal valuation.
