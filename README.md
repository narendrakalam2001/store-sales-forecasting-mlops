# 🛒 Store Sales Forecasting — ML System

[![CI](https://github.com/narendrakalam2001/store-sales-forecasting-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/narendrakalam2001/store-sales-forecasting-mlops/actions)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-Primary%20Model-brightgreen.svg)](https://lightgbm.readthedocs.io)
[![Prophet](https://img.shields.io/badge/Prophet-Seasonality-orange.svg)](https://facebook.github.io/prophet/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue.svg)](https://docker.com)
[![Tests](https://img.shields.io/badge/Tests-39%20passing-brightgreen.svg)](#-test-coverage)

> **Domain:** Retail / FMCG · Demand Planning
> **Problem:** Time Series Forecasting — Daily Unit Sales, 16 Days Ahead
> **Dataset:** [Corporación Favorita (Kaggle) — 54 stores × 33 product families · 28,512-row forecast set](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)
> **Industry Context:** Simulates a retail demand-planning pipeline — LightGBM + Prophet weighted ensemble with confidence bands and business-rule overrides for inventory/procurement decisions

---

## 💡 Why This Project Matters

Retailers don't just predict sales — they translate forecasts into structured outputs with
confidence levels and business rules that override ML when the signal is obvious (e.g. a
product family with >90% zero-sales history and no active promotion predicts zero):

- A **LightGBM model** (selected via weighted ensemble grid-search over LightGBM + Prophet + LSTM)
  forecasts daily unit sales from 62 engineered features — lag, rolling, calendar, promo, oil,
  transactions, and encoding signals
- A **Confidence Band Engine** scores each forecast HIGH / MEDIUM / LOW based on an uncertainty
  score (data sparsity, holiday proximity, promotion activity, forecast horizon)
- **Business rules** apply **after** the ML prediction — a store flagged closed or a historically
  zero-sales family with no promotion overrides the model output directly
- Every model promotion goes through a **3-gate Champion vs Challenger** check (RMSLE, R², WAPE) —
  matching real demand-planning pipelines used at large grocery and FMCG retailers

---

## 🏆 Champion Model Results

**Best Model — LightGBM Ensemble** (`LGBM weight = 1.0`)

| Metric | Value |
|---|---|
| **Champion Model** | `LightGBM` (Ensemble) |
| **RMSLE** | `0.37394` |
| **R²** | `0.9761` |
| **MAE** | `56.48` |
| **MAPE** | `31.72%` |
| **WAPE** | `12.09%` |
| **Bias %** | `3.17%` |
| **RMSE** | `193.18` |
| **Total Pipeline Time** | `1,864.4s` |

> Ensemble weight = LGBM:1.0 · Prophet:0.0 · LSTM:0.0 — LightGBM dominates cleanly after grid-search.
> *See `forecast_models/model_card_ensemble_v1.json` for full metrics*

---

## 🔗 Live Links

| Service | URL |
|---|---|
| 🚀 **API Docs (Swagger UI)** | [store-sales-forecasting-mlops.onrender.com/docs](https://store-sales-forecasting-mlops.onrender.com/docs) |
| 📊 **Monitoring Dashboard** | [store-sales-forecasting-mlops.streamlit.app](https://store-sales-forecasting-mlops.streamlit.app) |
| 📓 **EDA Notebook** | [notebooks/store_sales_eda.ipynb](notebooks/store_sales_eda.ipynb) |

> ⚠️ Render free tier: first request may take 30–60 seconds (cold start).

---

## 🏗️ System Architecture

![System Architecture](docs/architecture/system_architecture.svg)

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║            STORE SALES FORECASTING — 5-LAYER PRODUCTION SYSTEM                   ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║  ┌─────────────────────────────── DATA LAYER ──────────────────────────────┐     ║
║  │  6 Raw CSVs (train · test · stores · oil · holidays · transactions)     │     ║
║  │  Validate + Merge  →  leakage_check.py ✅  →  62 Feature Engineering   │     ║
║  │  Lag · Rolling · Calendar · Promo · Oil · Transactions · Holidays ·     │     ║
║  │  Earthquake flags · Store/Family encoding                               │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌─────────────────────────── TRAINING PIPELINE ───────────────────────────┐     ║
║  │                                                                         │     ║
║  │  ┌──────────────────┐    ┌───────────────┐    ┌──────────────────────┐  │     ║
║  │  │  Two Preproc     │    │  3 Models     │    │  Walk-Forward CV     │  │     ║
║  │  │  Paths: Tree     │───▶│  LightGBM ⭐  │───▶│  3 splits · 16-day │  │     ║
║  │  │  (SmartImputer + │    │  Prophet      │    │  val · NO shuffle    │  │     ║
║  │  │  Clipper) / LSTM │    │  LSTM         │    │  NO leakage          │  │     ║
║  │  └──────────────────┘    └───────────────┘    └──────────────────────┘  │     ║
║  │                                                                         │     ║
║  │  LightGBM   RMSLE=0.37394  R²=0.9761  WAPE=12.09%                       │     ║
║  │  Prophet    RMSLE=0.78580  R²=-1.8687 WAPE=60.93%                       │     ║
║  │  Ensemble → Weighted grid-search → LGBM:1.0 · Prophet:0.0 · LSTM:0.0    │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌──────────────────────── CHAMPION-CHALLENGER ────────────────────────────┐     ║
║  │                                                                         │     ║
║  │  Gate 1: RMSLE improvement  ≥ 0.005   →  ✅ PASS / ❌ FAIL             │     ║
║  │  Gate 2: R²                 ≥ 0.80    →  ✅ PASS / ❌ FAIL             │     ║
║  │  Gate 3: WAPE                ≤ champion WAPE →  ✅ PASS / ❌ FAIL      │     ║
║  │                                                                         │     ║
║  │  ALL gates pass → PROMOTED (latest_model.json updated)                  │     ║
║  │  ANY gate fails → REJECTED (champion retained, result logged)           │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌──────────────────────────── SERVING LAYER ──────────────────────────────┐     ║
║  │                                                                         │     ║
║  │  Model Loader  →  Prediction Service  →  Forecast Engine  →  FastAPI    │     ║
║  │                                                                         │     ║
║  │  POST /forecast → single store/family/date forecast                     │     ║
║  │  GET  /health   → API health check                                      │     ║
║  │                                                                         │     ║
║  │  Forecast Engine:  ML Score → Uncertainty Score → Business Rules        │     ║
║  │                    → HIGH/MEDIUM/LOW confidence + rule override         │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌─────────────────── MONITORING LAYER — STREAMLIT DASHBOARD ──────────────┐     ║
║  │                                                                         │     ║
║  │  Section 1: Model Performance KPIs → RMSLE · R² · MAE · MAPE · LGBM wt  │     ║
║  │  Section 2: Model Comparison        → all 3 models ranked by RMSLE      │     ║
║  │  Section 3: Forecast vs Actual      → error dist · best/worst families  │     ║
║  │  Section 4: Confidence Distribution → HIGH/MEDIUM/LOW · rules triggered │     ║
║  │  Section 5: PSI Drift                → per-feature 🔴🟡🟢              │     ║
║  │  Section 6: Recent API Predictions   → store · family · confidence      │     ║
║  │                                                                         │     ║
║  │  Simulator: 3 scenarios (random · high_promo · holiday) → /forecast API │     ║
║  └─────────────────────────────────────────────────────────────────────────┘     ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## 📸 Dashboard Screenshots

### 🖥️ Full Dashboard UI

Real-time store sales forecast + Champion vs Challenger gates + PSI drift panel.

![Dashboard](docs/screenshots/dashboard_full_ui.png)

---

### 📊 Model Performance KPIs

RMSLE, R², MAE, MAPE, LGBM Weight — all live from the model card.

![Model Performance](docs/screenshots/model_performance.png)

---

### 🏆 Model Comparison

All 3 models ranked by RMSLE with Champion vs Challenger 3-gate promotion visual.

![Model Comparison](docs/screenshots/model_comparison.png)

---

### 📈 Forecast vs Actual

Total daily sales (actual vs predicted), prediction % error distribution, best and worst 10 families by MAE.

![Forecast vs Actual](docs/screenshots/forecast_vs_actual.png)

---

### 🎯 Forecast Confidence Distribution

Confidence band breakdown (HIGH / MEDIUM / LOW) and business rules triggered count.

![Confidence Distribution](docs/screenshots/forecast_confidence_distribution.png)

---

### 🔍 Feature Importance (LightGBM + SHAP)

Top-15 feature importance by gain and top-15 SHAP mean absolute values side by side.

![Feature Importance](docs/screenshots/feature_importance.png)

---

### 📉 Feature Drift Report (PSI)

PSI drift monitoring with 🔴🟡🟢 status flags and color-coded bar chart.

![Feature Drift](docs/screenshots/feature_drift_report_and_scores.png)

---

### 🔍 Recent API Predictions

Live prediction log with store, family, date, confidence band, and rule trigger per request.

![Recent Predictions](docs/screenshots/recent-api_predictions.png)

---

## 📊 Training Reports

| Best Model | All 3 Models Evaluation |
|---|---|
| ![Best Model](docs/reports/best_model.png) | ![Models Evaluation](docs/reports/models_evaluation.png) |

| Test Coverage |
|---|
| ![Tests](docs/reports/test_coverage.png) |

---

## 🎬 System Demo

![System Demo](docs/gifs/system_demo.gif)

---

## 📁 Project Structure

```
store-sales-forecasting-mlops/
│
├── src/                                 # Core ML system
│   ├── config.py                        # Constants, paths, PSI thresholds, gate constants
│   ├── data_loader.py                   # Load + validate + merge 6 CSVs
│   ├── feature_engineering.py           # 62 features: lag, rolling, calendar, promo, oil, txn
│   ├── preprocessing.py                 # Clipper, SmartImputer, tree/LSTM paths
│   ├── metrics.py                       # RMSLE, WAPE, Bias, PSI, drift report, compare_models
│   ├── model_tuning.py                  # LightGBM, Prophet, LSTM, ensemble grid-search
│   ├── evaluation.py                    # Eval, SHAP, save, model card, MLflow
│   ├── forecast_engine.py               # Confidence bands + business rules
│   ├── leakage_check.py                 # Time-series leakage detection
│   └── training_pipeline.py             # 20-step orchestration
│
├── serving/
│   └── forecast_api.py                  # FastAPI: /forecast · /health
│
├── monitoring/
│   └── monitoring_dashboard.py          # Streamlit dashboard
│
├── simulation/
│   └── store_simulator.py               # 3-scenario store simulator
│
├── services/
│   └── prediction_service.py            # Inference helper
│
├── scripts/
│   ├── train_model.py                   # Entry point for training pipeline
│   ├── run_api.py                       # Launch FastAPI server
│   ├── run_dashboard.py                 # Launch Streamlit dashboard
│   └── run_simulation.py                # Run store simulation
│
├── tests/
│   └── test_pipeline_core.py            # 39 pytest unit tests (39/39 passing)
│
├── notebooks/
│   ├── store_sales_eda.ipynb            # 28-step professional EDA
│   └── store_sales_eda.html
│
├── data/
│   └── sample_store_sales_data.csv      # A representative balanced sample dataset is provided in quick testing
│
├── forecast_models/                     # Model artifacts — all files pushed to GitHub
│   ├── forecast_model_LightGBM_v1.joblib
│   ├── tree_preprocessor.joblib
│   ├── prophet_models.joblib
│   ├── encoding_stats.json
│   ├── ensemble_config.json
│   ├── latest_model.json
│   ├── model_card_ensemble_v1.json
│   ├── monitor_scores.csv
│   ├── feature_drift_report.csv
│   ├── model_experiment_results.csv
│   └── df_scored.csv
│
├── logs/
│   └── prediction_logs.csv
│
├── docs/
│   ├── architecture/
│   │   └── system_architecture.svg      # 5-layer system architecture
│   ├── gifs/
│   │   └── system_demo.gif              # End-to-end demo recording
│   ├── reports/
│   │   ├── best_model.png
│   │   ├── models_evaluation.png
│   │   └── test_coverage.png
│   └── screenshots/
│       ├── dashboard_full_ui.png
│       ├── model_performance.png
│       ├── model_comparison.png
│       ├── forecast_vs_actual.png
│       ├── forecast_confidence_distribution.png
│       ├── feature_importance.png
│       ├── feature_drift_report_and_scores.png
│       └── recent-api_predictions.png
│
├── Dockerfile                           # API Docker image (multi-stage)
├── Dockerfile.dashboard                 # Streamlit Docker image
├── docker-compose.yml                   # API + Dashboard together
├── .github/workflows/ci.yml             # GitHub Actions — pytest only
├── .gitignore
├── .dockerignore
├── LICENSE                              # MIT License
├── README.md                            # This file
├── requirements.txt                     # Full dependencies
├── requirements_api.txt                 # API-only (Render)
├── requirements_dashboard.txt           # Dashboard-only (Streamlit Cloud)
└── runtime.txt                          # Python version for Render
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/narendrakalam2001/store-sales-forecasting-mlops.git
cd store-sales-forecasting-mlops
pip install -r requirements.txt
```

### 2. Download Dataset

Download [Kaggle — Store Sales Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)
```
data/
└── sample_store_sales_data.csv

 A representative balanced sample dataset is provided in quick testing
```

### 3. Train Model

```bash
python scripts/train_model.py
```

Expected output:
```
[STEP 15] Evaluating all models ...
INFO  LightGBM  | RMSLE=0.37394  RMSE=193.18  MAE=56.48  MAPE=31.72%  WAPE=12.09%  R2=0.9761
INFO  Prophet   | RMSLE=0.78580  RMSE=2114.39 MAE=284.62 MAPE=57.34%  WAPE=60.93%  R2=-1.8687
INFO  Ensemble  | RMSLE=0.37394  R2=0.9761   MAPE=31.72%
[STEP 17] PSI drift report ...
INFO  Drift report | features=15  max_psi=12.4339
[STEP 18] Running forecast engine ...
INFO  Forecast engine done | rows=28512
INFO  Confidence bands: MEDIUM=19596  HIGH=8518  LOW=398
INFO  Rules triggered: HIGH_ZERO_FAMILY_NO_PROMO=1727
PIPELINE COMPLETE | time=1864.4s
  Ensemble RMSLE : 0.37394
  Ensemble R2    : 0.9761
  Ensemble MAPE  : 31.72%
```

### 4. Start API

```bash
python scripts/run_api.py
# → http://localhost:8000/docs
```

### 5. Start Monitoring Dashboard

```bash
python scripts/run_dashboard.py
# → http://localhost:8501
```

### 6. Run Store Simulator

```bash
python scripts/run_simulation.py
```

### 7. Run Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
# 39 collected · 39 passed
```

---

## 🐳 Docker

```bash
# Build and start API + Dashboard
docker-compose up --build

# API only
docker build -t store-sales-api .
docker run -p 8000:8000 -v $(pwd)/forecast_models:/app/forecast_models store-sales-api

# Dashboard only
docker build -f Dockerfile.dashboard -t store-sales-dashboard .
docker run -p 8501:8501 -v $(pwd)/forecast_models:/app/forecast_models store-sales-dashboard
```

| Service | URL |
|---|---|
| FastAPI + Swagger | `http://localhost:8000/docs` |
| Streamlit Dashboard | `http://localhost:8501` |

> **Note:** Train the model locally first (`python scripts/train_model.py`) so `forecast_models/` contains the trained artifacts before starting Docker.

---

## 🔌 API Reference

### POST /forecast — Single Store/Family Forecast

```bash
curl -X POST "http://localhost:8000/forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "store_nbr": 1,
    "family": "GROCERY I",
    "date": "2017-08-16",
    "onpromotion": 5,
    "dcoilwtico": 47.5,
    "is_national_holiday": 0
  }'
```

**Response:**
```json
{
  "store_nbr": 1,
  "family": "GROCERY I",
  "forecast_date": "2017-08-16",
  "predicted_sales": 1234.56,
  "confidence_band": "HIGH",
  "rule_triggered": null,
  "is_holiday_forecast": false,
  "is_promo_forecast": true,
  "days_ahead": 1,
  "latency_seconds": 0.032
}
```

### GET /health

```json
{"status": "running", "model_loaded": true}
```

---

## 🧠 Technical Standards

| Component | Implementation |
|---|---|
| **Validation Strategy** | Walk-forward time series validation — 3 splits · 16-day val · no shuffle · no leakage |
| **Dual Preprocessors** | Tree path (`SmartImputer` + `Clipper`, no scaling) + LSTM path (`+ log1p + StandardScaler`) |
| **Feature Engineering** | 62 features — lag, rolling, calendar, promo, oil, transactions, holidays, encoding |
| **Models Tuned** | LightGBM · Prophet · LSTM — weighted ensemble grid-search |
| **Champion-Challenger** | 3-gate: RMSLE improvement ≥ 0.005 · R² ≥ 0.80 · WAPE ≤ champion WAPE |
| **Explainability** | SHAP mean-absolute values — top feature: `is_national_holiday` (0.9479) |
| **Experiment Tracking** | MLflow — metrics · params · model artifact per run |
| **Model Card** | Structured JSON — metrics + confidence band distribution |
| **Leakage Detection** | Time-series-aware leakage check before training |
| **Forecast Engine** | Uncertainty scoring → HIGH/MEDIUM/LOW + business rule overrides |
| **CI/CD** | GitHub Actions — pytest on every push |
| **Deployment** | Render.com (FastAPI) + Streamlit Cloud (Dashboard) |

---

## 📊 All 3 Models — Comparison Table

Actual evaluation run:

| Model | RMSLE | RMSE | MAE | MAPE | WAPE | Bias % | R² |
|---|---|---|---|---|---|---|---|
| **LightGBM** ⭐ | **0.37394** | 193.18 | 56.48 | 31.72% | 12.09% | 3.17% | **0.9761** |
| **Ensemble** | **0.37394** | 193.18 | 56.48 | 31.72% | 12.09% | 3.17% | **0.9761** |
| Prophet | 0.78580 | 2,114.39 | 284.62 | 57.34% | 60.93% | 29.46% | -1.8687 |

> Grid-search over ensemble weights → **LGBM:1.0 · Prophet:0.0 · LSTM:0.0** — LightGBM dominates
> cleanly, so the Ensemble metrics are identical to standalone LightGBM. Prophet's negative R²
> reflects it performing worse than predicting the mean on this dataset.
> Full comparison generated at training time in `forecast_models/model_experiment_results.csv`
> and visualised in `docs/reports/models_evaluation.png`.

---

## 🔬 Top Feature Importance (SHAP)

| Feature | Mean \|SHAP\| |
|---|---|
| `is_national_holiday` | 0.947888 |
| `holiday_count` | 0.686168 |
| `store_nbr` | 0.192753 |
| `rolling_std_7d` | 0.129753 |
| `day_of_week` | 0.112375 |
| `sales_lag_14` | 0.109206 |
| `onpromotion` | 0.101130 |
| `is_any_holiday` | 0.080584 |
| `sales_lag_28` | 0.071791 |
| `cluster` | 0.070296 |

> Holiday-related signals dominate — consistent with retail demand being highly seasonal/event-driven.
> PSI drift report on the current run: `15 features` monitored, `max_psi = 12.4339` (flagged 🔴 —
> some features show substantial distribution shift and should be reviewed before the next promotion).

---

## 🎯 Forecast Engine — Confidence Bands + Business Rules

Unlike basic regression, this system outputs structured forecasts:

| Output | Description |
|---|---|
| `predicted_sales` | Final unit sales forecast (rules applied) |
| `confidence_band` | HIGH / MEDIUM / LOW uncertainty |
| `rule_triggered` | Business rule override (if any) |
| `is_holiday_forecast` | Forecast on/near national holiday |
| `is_promo_forecast` | Promotion active on forecast date |
| `days_ahead` | Days beyond training window |

**Confidence Band Logic — Uncertainty Scoring:**

| Factor | Uncertainty Added |
|---|---|
| `family_zero_pct > 0.50` | +1 |
| `family_zero_pct > 0.80` | +1 |
| `is_national_holiday` | +1 |
| `is_promoted` | +1 |
| `days_since_train_end > 7` | +1 |
| `days_since_train_end > 30` | +2 |
| Score = 0 → **HIGH** · 1–2 → **MEDIUM** · 3+ → **LOW** | |

**Business Rules (override ML):**

| Rule | Trigger | Action |
|---|---|---|
| `STORE_CLOSED` | Store flagged as closed | sales = 0 |
| `HIGH_ZERO_FAMILY_NO_PROMO` | Family >90% zero sales + no promotion | sales = 0 |
| `NEGATIVE_CLIP` | Model predicted negative | clip to 0 |

**Real run — confidence band + rule counts** (`n=28,512` forecast rows):

| Band | Count | Share |
|---|---|---|
| `MEDIUM` | `19,596` | 68.7% |
| `HIGH` | `8,518` | 29.9% |
| `LOW` | `398` | 1.4% |

| Rule Triggered | Count |
|---|---|
| `HIGH_ZERO_FAMILY_NO_PROMO` | `1,727` |

---

## 🏆 Champion vs Challenger — 3-Gate Promotion

Every new training run is compared against the current champion using **3 promotion gates**:

| Gate | Condition | Rationale |
|---|---|---|
| RMSLE Improvement | Challenger must beat champion by ≥ 0.005 | Meaningful improvement only |
| R² | ≥ 0.80 | Minimum variance explained for retail forecasting |
| WAPE | Challenger WAPE ≤ Champion WAPE | Volume-weighted accuracy — not fooled by small-store errors |

> **Why strict gates?** In retail demand planning, a poorly calibrated model that gets promoted
> can cause overstock, stockouts, and lost revenue. The 3-gate system ensures no model goes to
> production without demonstrably better accuracy and volume-weighted performance.

Results logged to `forecast_models/latest_model.json` and visible in the dashboard with per-gate ✅/❌ status.

---

## 📈 Monitoring Dashboard — 6 Sections

| Section | What it shows |
|---|---|
| **1. Model Performance KPIs** | RMSLE · R² · MAE · MAPE · LGBM weight — live from model card |
| **2. Model Comparison** | All 3 models ranked by RMSLE, Champion vs Challenger gates |
| **3. Forecast vs Actual** | Total daily sales, % error distribution, best/worst 10 families |
| **4. Confidence Distribution** | HIGH/MEDIUM/LOW breakdown + business rules triggered count |
| **5. PSI Drift** | Per-feature PSI with 🔴🟡🟢 color-coded bar chart |
| **6. Recent API Predictions** | Store · family · date · confidence band · rule trigger |

---

## 🧪 Test Coverage — 39/39 Passing

39 unit tests across 10 test classes:

| Class | Tests | What it covers |
|---|---|---|
| `TestClipper` | 4 | Shape, outlier removal, no-change normal data, feature names |
| `TestSmartImputer` | 3 | Median fill outliers, mean fill normal, no-change clean |
| `TestClassifyFeatureColumns` | 3 | Binary detected, cyclical detected, all groups returned |
| `TestDropLagNans` | 3 | Drops NaN rows, no drop when clean, missing col unchanged |
| `TestWalkForwardSplits` | 3 | Correct splits, train before val, no train/val overlap |
| `TestRMSLE` | 5 | Perfect prediction, zero sales, higher error, negative clip, float return |
| `TestOtherMetrics` | 5 | RMSE, MAE, MAPE zeros skipped, PSI identical, PSI shifted |
| `TestConfidenceBand` | 3 | HIGH no uncertainty, LOW many factors, MEDIUM some factors |
| `TestBusinessRules` | 4 | Store closed override, zero family floor, negative clip, normal unchanged |
| `TestScoreForecast` | 2 | Output keys complete, days ahead computed |
| `TestCalendarFeatures` | 2 | Columns added, is_weekend correct |
| `TestLagFeatures` | 2 | Lag columns created, lag_1 correct value |

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔬 62 Engineered Features

| Category | Features | Count |
|---|---|---|
| **Lag features** | sales_lag_1/7/14/28 · log1p_lag_1/7/14/28 | 8 |
| **Rolling features** | rolling_mean/std 7d/14d/28d · ewm_alpha_0.7/0.3 | 8 |
| **Calendar features** | dow · month · year · quarter · week · is_weekend · is_month_start/end · is_payday · days_since_start | 10 |
| **Promotion features** | onpromotion · is_promoted · promo_lag_1/7 · promo_rolling_7d · promo_x_lag7 | 6 |
| **Oil features** | dcoilwtico · oil_rolling_7d/28d · oil_pct_change_7d · oil_regime_high | 5 |
| **Transaction features** | txn_lag_1/7 · txn_rolling_7d/28d | 4 |
| **Holiday features** | is_national/regional/local/holiday_event · is_transferred · is_work_day · holiday_count · is_any_holiday · days_to_holiday · days_after_holiday | 10 |
| **Earthquake features** | is_earthquake_pre · is_earthquake_post | 2 |
| **Store encoding** | store_nbr · store_type_enc · cluster · store_sales_mean · cluster_sales_mean | 5 |
| **Family encoding** | family_enc · family_sales_mean · family_zero_pct | 3 |
| **Promotion interaction** | promo_x_lag7 (already counted above) | — |
| **Total** | | **62** |

---

## 🛡️ Ethical Considerations

- Forecast outputs feed inventory/procurement decisions and should be reviewed by demand
  planners, especially on `LOW`-confidence forecasts
- The `max_psi = 12.4339` drift reading (far above the typical 0.10–0.25 stability range) should
  be investigated before the model is promoted further — large PSI values usually indicate a
  scale/units mismatch or genuine structural shift and should not be ignored
- `HIGH_ZERO_FAMILY_NO_PROMO` and other hard rules should be reviewed periodically — a family's
  zero-sales history can change (new product placement, reopened store, etc.)
- Not designed for: fully automated procurement decisions without human review on flagged/low-confidence forecasts
- Trained on the Ecuador Corporación Favorita dataset — re-validate seasonality, holiday calendars,
  and oil-price relevance before use in a different market

---

## 👨‍💻 About

**Narendra Kalam** — MSc Computer Science (Gold Medalist — NASSCOM, Full Stack Data Science + AI)

> Building 30+ industry-level, end-to-end ML systems across all domains.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/narendra-kalam)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF?logo=kaggle)](https://www.kaggle.com/narendrakalam)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-green?logo=github)](https://narendrakalam2001.github.io)
[![Email](https://img.shields.io/badge/Email-Contact-red?logo=gmail)](mailto:kalamnarendra2001@gmail.com)


### Portfolio Projects

| # | Project | Domain | Champion Model | Key Metric |
|---|---|---|---|---|
| 1 | Credit Card Fraud Detection | BFSI / Fintech | ExtraTrees | F1 = 0.8962 · 284K transactions |
| 2 | Credit Risk Prediction | BFSI / Lending | LightGBM | F1 = 0.9741 · ROC-AUC = 0.9991 |
| 3 | Customer Churn Prediction | Telecom / BFSI | CatBoost | F1 = 0.634 · Recall = 0.7312 |
| 4 | House Price Prediction | Real Estate | CatBoost | RMSE = $20,128 · R² = 0.9053 |
| 5 | **Store Sales Forecasting** | **Retail / Supply Chain** | **LightGBM (Ensemble)** | **RMSLE = 0.3739 · R² = 0.9761** |
| 6 | Energy Demand Forecasting | Energy / Utilities | ElasticNet | RMSE = 712.04 MW · R² = 0.9759 |
| 7 | Stock Price & Risk Forecasting | Fintech / Capital Markets | Ridge | DirAcc = 53.44% · Sharpe = 0.80 |
| 8 | Resume Screener AI | HR Tech | LightGBM | F1 = 0.7608 · Top-3 = 0.9416 |
| 9 | ABSA Sentiment Analysis | E-Commerce / Banking | RidgeClassifier | Macro-F1 = 0.6212 · ROC-AUC = 0.823 |
| 10 | Fake News Detector | Media Tech / Gov Tech | XGBoost | F1 = 0.9993 · ROC = 1.0000 |
| 11 | BC5CDR Clinical NER | Biomedical NLP | BioBERT | F1 = 0.8847 · Chemical F1 = 0.9239 |
| 12 | News Topic Modeling | Media Analytics | LDA (Gensim) | Cv = 0.6225 · Diversity = 0.92 |
| 13 | Chest X-Ray Diagnosis | Healthcare AI | DenseNet121 | Mean AUC = 0.7864 · 14 classes |
| 14 | Real-Time Object Detection | Computer Vision / Retail-Security | YOLOv8s | mAP50-95 = 0.5341 · 32 FPS |
| 15 | Face Emotion Recognition | EdTech / Retail CX | CNN-from-scratch | Macro-F1 = 0.5950 · 7 classes |
| 16 | Customer Segmentation Engine | E-Commerce / BFSI | DBSCAN (Unsupervised) | Silhouette = 0.4056 |
| 17 | Market Basket Analysis (Instacart) | Retail / Quick-Commerce | Apriori | 68,820 rules · mean lift = 15.66 |
| 18 | E-Commerce / OTT Recommender | E-Commerce / Streaming | Hybrid (SVD + Content) | NDCG@10 = 0.0407 · 4 candidates |
| 19 | Hospital Readmission Prediction | Healthcare / Hospital Ops | ExtraTrees | F1 = 0.2702 · ROC-AUC = 0.6513 |
| 20 | HR Policy Intelligence Chatbot | HR Tech / Enterprise GenAI | Gemini 3.6 Flash + RAG | 30/30 tests · guardrail threshold=0.35 |
| 21 | Employee Attrition Prediction | HR Tech / People Analytics | NeuralNet (MLP) | F1 = 0.3902 · ROC-AUC = 0.6698 |
| 22 | ANN From Scratch — MNIST Digit Recognizer | Deep Learning Fundamentals | From-scratch ANN | Test Acc = 0.9740 · Macro F1 = 0.9739 |
| 23 | Insurance Premium Prediction | Insurance / Actuarial ML | RandomForest | RMSLE = 1.1586 · 1.2M real policies |
| 24 | Health Insurance Cross-Sell | Insurance / BFSI | ExtraTrees | ROC-AUC = 0.8404 · 67.8% calls saved |
| 25 | Ride Fare Price Prediction | Mobility / Ride-Hailing | LightGBM | RMSE = $3.81 · R² = 0.8419 · 55M rows |
| 26 | E-Commerce BI & SQL Analytics | Retail Analytics / BI | SQL + FastAPI + Streamlit | 40 tests passing · 100K orders |
| 27 | AgriSense AI | AgriTech | EfficientNetB3 | Accuracy = 98.44% · Macro-F1 = 0.9843 · 38 classes |
| 28 | AI Loan Underwriting Platform | BFSI / Fintech | XGBoost (credit + fraud) | Credit ROC-AUC = 0.858 · Fraud ROC-AUC = 0.955 · 242 tests |
| 29 | CineMatch Pro | Entertainment / Media Tech | Hybrid SVD + TF-IDF + SBERT · CLIP · RoBERTa | RMSE = 0.8005 · Sentiment Acc = 94.26% · 56K posters |
| 30 | DriveGuard AI | Computer Vision / Smart Cities | YOLOv8m + DeepSORT + Gemini RAG | mAP@0.5 = 0.680 · 31 API routes · 364 tests |
| 31 | MathVision AI | EdTech / Computer Vision | TrOCR-large + SymPy | CER = 0.138 · 350/350 symbolic solved |

---

## 📄 License

MIT License — see [LICENSE](LICENSE)