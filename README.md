# ⚡ Energy Demand Forecasting — End-to-End Data Product

> A production-grade, end-to-end data science product for electricity demand forecasting using real-time grid data from the EIA API, enriched with weather signals. Built to showcase expertise across data engineering, data science, MLOps, and business intelligence.

---

## 🗺️ Project Overview

| | |
|---|---|
| **Domain** | Energy — U.S. Electricity Grid |
| **Problem** | Multivariate time series demand forecasting |
| **Data Source 1** | [EIA Open Data API](https://api.eia.gov/v2/electricity/rto/) — Hourly MWh demand by region |
| **Data Source 2** | [Open-Meteo API](https://open-meteo.com/) — Historical & forecast weather (no key required) |
| **Region Scope** | ERCOT (Texas) and/or CAISO (California) |
| **Granularity** | Hourly, updated twice daily |
| **Forecast Horizon** | 24h, 48h, 7-day |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                             │
│          EIA API (hourly demand)  +  Open-Meteo (weather)       │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA ENGINEERING LAYER                        │
│   Ingestion → Raw (Bronze) → Cleaned (Silver) → Features (Gold) │
│         Great Expectations · dbt · GitHub Actions               │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SCIENCE LAYER                            │
│    EDA · Feature Engineering · Model Training · Evaluation      │
│       Prophet · XGBoost/LightGBM · LSTM · SHAP · MLflow         │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     DEPLOYMENT LAYER                             │
│         FastAPI serving · Streamlit dashboard · AI Agent        │
│              Docker · GitHub Actions CI/CD                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📦 Project Structure

```
energy-demand-forecasting/
│
├── .github/
│   └── workflows/
│       ├── ci.yml                  # Lint, test, build on every PR
│       ├── cd.yml                  # Deploy on merge to main
│       └── data_ingestion.yml      # Scheduled EIA + weather pipeline
│
├── data/
│   ├── raw/                        # Bronze: raw API responses
│   ├── processed/                  # Silver: cleaned & validated
│   └── features/                   # Gold: model-ready feature store
│
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_selection.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── 05_shap_explainability.ipynb
│
├── src/
│   ├── ingestion/
│   │   ├── eia_client.py           # EIA API wrapper
│   │   └── weather_client.py       # Open-Meteo API wrapper
│   │
│   ├── transformation/
│   │   ├── cleaning.py             # Null handling, outlier detection
│   │   ├── feature_engineering.py  # Lags, rolling stats, Fourier terms
│   │   └── validators.py           # Schema + range validation
│   │
│   ├── models/
│   │   ├── baseline.py             # SARIMA / Prophet
│   │   ├── gradient_boosting.py    # XGBoost / LightGBM
│   │   ├── deep_learning.py        # LSTM / Temporal Fusion Transformer
│   │   └── ensemble.py             # Stacking / blending
│   │
│   ├── evaluation/
│   │   ├── metrics.py              # MAE, RMSE, MAPE, WAPE
│   │   ├── statistical_tests.py    # KS1/KS2, ADF, Ljung-Box
│   │   └── explainability.py       # SHAP value computation
│   │
│   ├── serving/
│   │   └── api.py                  # FastAPI prediction endpoint
│   │
│   └── agent/
│       └── insight_agent.py        # LLM agent for insight extraction
│
├── dashboard/
│   └── app.py                      # Streamlit stakeholder dashboard
│
├── tests/
│   ├── unit/                       # Unit tests per module
│   ├── integration/                # End-to-end pipeline tests
│   └── functional/                 # Model output validation tests
│
├── dbt/
│   ├── models/                     # dbt transformation models
│   └── tests/                      # dbt data quality tests
│
├── great_expectations/             # Data quality & observability suite
│
├── docs/                           # MkDocs documentation source
│   ├── index.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── model_card.md
│   └── api_reference.md
│
├── mlruns/                         # MLflow experiment tracking (local)
│
├── Dockerfile
├── docker-compose.yml
├── mkdocs.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🔬 Data Science Methodology

### 1. Exploratory Data Analysis
- Time series decomposition (STL) — trend, seasonality, residuals
- ACF / PACF plots for lag structure identification
- Distribution analysis of demand by hour, day, season, region
- Correlation analysis between demand and weather variables
- Outlier and anomaly detection (IQR, Z-score, isolation forest)

### 2. Statistical Tests
| Test | Purpose |
|---|---|
| **ADF / KPSS** | Stationarity check before modelling |
| **Ljung-Box** | Autocorrelation in residuals |
| **KS1 (one-sample)** | Check if demand follows expected distribution |
| **KS2 (two-sample)** | Detect distribution shift between train and test sets |
| **Chow Test** | Structural break detection (e.g. COVID-19, heatwaves) |

### 3. Feature Engineering
- **Temporal:** hour of day, day of week, month, quarter, is_weekend, is_holiday
- **Lag features:** demand at t-1h, t-24h, t-168h (1 week prior)
- **Rolling statistics:** 24h mean, 7-day std, 30-day percentiles
- **Fourier terms:** to encode multiple seasonal cycles smoothly
- **Weather interactions:** temperature × hour, temperature² (non-linear heat load)
- **Target encoding:** region-level historical averages

### 4. Models

| Model | Type | Why |
|---|---|---|
| **SARIMA** | Statistical baseline | Interpretable, benchmark reference |
| **Prophet** | Additive decomposition | Handles holidays and multiple seasonalities |
| **XGBoost / LightGBM** | Tree-based | Handles exogenous features, fast, robust |
| **LSTM** | Deep learning | Captures long-range temporal dependencies |
| **Temporal Fusion Transformer** *(stretch)* | Attention-based | State-of-the-art on multi-horizon forecasting |

### 5. Model Evaluation
- **Regression metrics:** MAE, RMSE, MAPE, WAPE, pinball loss
- **Residual diagnostics:** normality, autocorrelation, heteroscedasticity
- **KS2 test** to validate train/test distributional alignment
- **Walk-forward cross-validation** to prevent data leakage
- **SHAP values** for global and local feature importance

---

## 🤖 AI Agent — Insight Extraction

An LLM-powered agent sits on top of the forecasting outputs and is capable of:
- Summarising upcoming demand peaks and risk windows
- Explaining model predictions in plain language for stakeholders
- Triggering alerts for anomalies or forecast deviations
- Answering natural language queries over the dashboard data

**Stack:** LangChain (or direct Claude API) + FastAPI + tool calling

---

## 📊 Stakeholder Dashboard

Built with **Streamlit** (or Plotly Dash), the dashboard exposes:
- Live demand forecast vs actuals (rolling 7-day window)
- Model performance metrics over time
- SHAP feature importance waterfall charts
- Distribution shift monitoring (KS2 rolling p-values)
- AI agent chat interface for stakeholder Q&A

---

## 🧪 Testing Strategy

| Layer | Tool | What Is Tested |
|---|---|---|
| **Unit** | `pytest` | Feature engineering functions, API clients, metric calculations |
| **Integration** | `pytest` + mocked APIs | Full ingestion → transformation → prediction pipeline |
| **Functional** | `pytest` | Model output shape, value ranges, latency SLAs |
| **Data quality** | Great Expectations | Schema, nulls, value ranges, freshness |
| **dbt tests** | dbt | Referential integrity, not-null, accepted-values |

---

## 🔁 CI/CD Pipeline

```yaml
# On every Pull Request:
  - Lint (ruff, black)
  - Type check (mypy)
  - Unit + integration tests
  - Data quality checks (Great Expectations)
  - Docker build validation

# On merge to main:
  - Full test suite
  - MLflow model registration
  - Docker image push to registry
  - Deploy FastAPI + Streamlit

# Scheduled (every 12h):
  - EIA + weather data ingestion
  - dbt transformation run
  - Model drift monitoring
  - Alert if KS2 p-value < 0.05
```

---

## 📚 Documentation

Docs are auto-generated with **MkDocs + mkdocstrings** and include:
- Architecture overview
- Data dictionary & lineage
- Model card (training data, metrics, known limitations)
- API reference (auto-generated from docstrings)
- Runbook for pipeline failures and drift alerts

```bash
mkdocs serve       # local preview
mkdocs gh-deploy   # publish to GitHub Pages
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.11+ |
| **Data engineering** | dbt, Great Expectations, Pandas, Polars |
| **Data science** | scikit-learn, XGBoost, LightGBM, Prophet, PyTorch |
| **Explainability** | SHAP |
| **Experiment tracking** | MLflow |
| **Serving** | FastAPI, Docker |
| **Dashboard** | Streamlit |
| **AI Agent** | LangChain / Anthropic API |
| **Testing** | pytest, pytest-cov |
| **CI/CD** | GitHub Actions |
| **Documentation** | MkDocs, mkdocstrings |
| **Linting** | ruff, black, mypy |

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/your-username/energy-demand-forecasting.git
cd energy-demand-forecasting

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Add your EIA API key to .env (free at https://www.eia.gov/opendata/)

# Run initial data ingestion
python src/ingestion/eia_client.py

# Launch dashboard
streamlit run dashboard/app.py

# Run tests
pytest tests/ --cov=src --cov-report=html

# Serve docs locally
mkdocs serve
```

---

## 📈 Roadmap

- [x] Project architecture & data source selection
- [ ] Data ingestion pipeline (EIA + weather)
- [ ] EDA & statistical analysis
- [ ] Feature engineering module
- [ ] Baseline model (Prophet / SARIMA)
- [ ] Tree-based model (XGBoost / LightGBM)
- [ ] SHAP explainability
- [ ] KS1/KS2 drift monitoring
- [ ] FastAPI serving endpoint
- [ ] Streamlit dashboard
- [ ] AI agent for insight extraction
- [ ] Full test suite
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] MkDocs documentation
- [ ] Deep learning model (LSTM / TFT)

---

## 👤 Author

Built as a portfolio project to demonstrate end-to-end data science product development — from raw API ingestion to production-ready forecasting, explainability, and stakeholder tooling.

---

> **Data sources:** [EIA Open Data](https://www.eia.gov/opendata/) · [Open-Meteo](https://open-meteo.com/) — both free and publicly available.