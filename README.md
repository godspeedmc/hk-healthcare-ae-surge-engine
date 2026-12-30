# Hong Kong Public Healthcare & A&E Surge Prediction Engine

An end-to-end **Healthcare Operations & Actuarial Insurance Analytics Platform** built on live Hong Kong government open data (**Hospital Authority**, **Hong Kong Observatory**, **Environmental Protection Department**, and **Centre for Health Protection** via DATA.GOV.HK). Designed to showcase production SQL window modeling, DuckDB analytics, dual-head LightGBM/XGBoost multi-horizon surge forecasting with TreeSHAP environmental attribution, Power BI star-schema design, and a configurable **Outpatient Private Clinic Diversion & Claims Workbench** tailored to Hong Kong health insurers (**AIA**, **Prudential**, **Bupa**, **Bowtie**), medical groups, HealthTech teams, and public hospital planners.

---

## Architecture

```mermaid
flowchart LR
    HA["Hospital Authority A&E\naedwtdata2-en.json\n(Triage III & IV/V p50/p95\n+ Legacy v1 Fallback)"] --> INGEST["Python Live Poller\n(30-min GitHub Actions Cron)"]
    HKO["HKO Open Data\nrhrread + warnsum\n(Temp, RH, Cold/Hot Warnings)"] --> INGEST
    AQHI["EPD AQHI Feed\nCity Dashboard JSON + RSS\n(18 General & Roadside Stations)"] --> INGEST
    CHP["CHP Flu Express\nflux_data.csv\n(Weekly ILI & Positivity %)"] --> INGEST

    BOOT["60-Day Calibrated\nBootstrap Engine\n(Cold Surges, AQHI, Flu)"] --> BRONZE["DuckDB Bronze\n& Partitioned Parquet\n(data_source='live'|'bootstrap')"]
    INGEST --> BRONZE

    BRONZE --> SILVER["DuckDB Silver\n(30-min HKT Grid, 18 Hospitals,\nNearest HKO/AQHI & ASOF Flu)"]
    SILVER --> GOLD["DuckDB Gold\n(14d Rolling Medians,\n27-Edge Cluster Spillover,\n6h/12h/24h Env Lags)"]

    GOLD --> PBI["Power BI Star Schema\n(Parquet/CSV + 12 DAX Measures)"]
    GOLD --> ML["Dual-Head ML Pipeline\nLightGBM vs XGBoost\n(+6h/+24h Surge + Wait)\n+ TreeSHAP"]
    ML --> ACT["Actuarial Diversion Engine\n(0-100 Score + HK$ Claims Uplift\nGP / Private OPD / Telemedicine)"]
    ACT --> APP["Streamlit Executive BI\n& GitHub Pages Monitor"]
```

---

## Key Engineering & Actuarial Highlights

1. **Production 2025/2026 Hong Kong Open-Data Ingestion (`src/hk_ae_surge/ingest/`)**:
   - **Hospital Authority A&E (`ha_ae.py`)**: Parses HA's updated v2 JSON schema (`aedwtdata2-en.json`) separating **Triage III (Urgent)** (`t3p50`, `t3p95`) and **Triage IV/V (Semi-/Non-urgent)** (`t45p50`, `t45p95`) wait times, explicitly flagging `"Not applicable"` resuscitation overload episodes, with automatic fallback to legacy `aedwtdata-en.json` (`topWait`).
   - **HKO Weather (`hko_weather.py`)**: Maps regional temperatures, humidity, rainfall (`rhrread`), and active Cold Weather (`WCOLD`) / Very Hot (`WHOT`) warnings (`warnsum`) to each hospital's nearest HKO station.
   - **EPD Air Quality (`epd_aqhi.py`)**: Polls DATA.GOV.HK JSON with automatic fallback to EPD RSS XML across all 18 monitoring stations (15 general + 3 roadside), normalizing `10+` to numeric `11`.
   - **CHP Flu Express (`chp_flu.py`)**: Ingests weekly sentinel ILI consultation rates (GOPC & private GP) and respiratory specimen influenza positivity % (`flux_data.csv`).
   - **60-Day Calibrated Bootstrap (`bootstrap.py`)**: Generates multi-regime 30-minute history (two winter cold snaps, elevated AQHI haze episodes, winter flu wave, and intra-cluster patient diversion) tagged `data_source='bootstrap'` so SQL baselines, ML models, and dashboards work immediately while seamlessly blending with live cron snapshots.

2. **DuckDB Analytical SQL Warehouse & Power BI Star Schema (`sql/` & `docs/POWER_BI_GUIDE.md`)**:
   - Pure layered SQL (`bronze -> silver -> gold -> powerbi`) using DuckDB window functions (`MEDIAN/AVG OVER`, `PERCENT_RANK()`, `LAG()`, `LEAD()`, `ASOF LEFT JOIN`).
   - **Historical Baseline Ratio**: Current Triage IV/V `p95` wait time divided by the hospital's rolling 14-day median for the exact same day-of-week and hour.
   - **Cross-Hospital Cluster Spillover Index**: Directed 27-edge Hong Kong patient diversion graph (e.g., `QEH ↔ KWH`, `UCH ↔ TKOH`, `PWH ↔ AHNH ↔ NDH`, `TMH ↔ POH ↔ TSWH`, `PYNEH ↔ RH ↔ QMH`) measuring weighted adjacent bottlenecks (`>4h`) 1–2 hours prior.
   - **Environmental Exposure Lags**: 6h, 12h, and 24h rolling max AQHI, 6h/12h/24h temperature drops, and elderly catchment interaction risk indices (`cold_aqhi_elderly_risk`).
   - Ready-to-import Kimball Star Schema (`data/powerbi/*.parquet` & `*.csv`) + 12 documented executive DAX measures.

3. **Dual-Head Multi-Horizon Forecasting & TreeSHAP (`src/hk_ae_surge/ml/`)**:
   - Benchmarks **Naive Persistence/Seasonal Baseline**, **LightGBM**, and **XGBoost** under strict **5-fold chronological `TimeSeriesSplit` CV** plus a **24-hour embargoed holdout split**:
     - **4 Surge Classifiers**: `>3h` (Moderate Surge) and `>6h` (Critical Bottleneck) at `+6h` and `+24h` (evaluated by **PR-AUC**, **ROC-AUC**, **Brier Score**, **Recall@Top-20%**).
     - **2 Expected-Wait Regressors**: Expected Triage IV/V `p95` wait hours at `+6h` and `+24h` (evaluated by **MAE**, **RMSE**, **$R^2$**, **P90 Underestimation Rate**).
   - **TreeSHAP Attribution (`explain.py`)**: Quantifies global, cluster-level, and episode-level waterfall contributions of cold drops, AQHI spikes, flu activity, Triage III acuity backlog, and cluster spillover.

4. **Configurable Actuarial Private Clinic Diversion Workbench (`src/hk_ae_surge/ml/actuarial.py`)**:
   - Translates predicted public A&E bottlenecks into a **0–100 Outpatient Private Clinic Diversion Score**.
   - Models daily incremental private outpatient claims volume & **HK\$ claims uplift** across **Private GP** (default HK\$520), **Private Hospital OPD/A&E** (default HK\$2,400), and **Telemedicine** (default HK\$340), plus **Telemedicine Triage Deflection Savings**.

5. **Interactive Dashboards (`app/streamlit_app.py` & `docs/index.html`)**:
   - **Streamlit App**: Live 18-hospital Mapbox cluster monitor, configurable What-If Weather/Flu/AQHI & Actuarial Simulator, ML Benchmarks + TreeSHAP waterfalls, and SQL/Power BI explorer.
   - **GitHub Pages Static Monitor (`docs/index.html`)**: Zero-backend interactive dashboard powered by `docs/data/latest.json`, auto-refreshed by GitHub Actions every 30 minutes.

---

## Quickstart

```bash
# 1. Install package & dev tools
make setup

# 2. Run full 60-day calibrated pipeline (Bootstrap -> DuckDB -> LightGBM/XGBoost + TreeSHAP -> Power BI -> Pages)
make all

# 3. Poll live DATA.GOV.HK feeds (HA A&E, HKO, EPD AQHI, CHP Flu Express)
make ingest

# 4. Run tests, lint, and static type checks
make test
make lint
make typecheck

# 5. Launch interactive Streamlit Executive BI & Actuarial Simulator
make dashboard
```

---

## Data Attribution

All live feeds are sourced from Hong Kong SAR Government Public Sector Information (PSI) via [DATA.GOV.HK](https://data.gov.hk/):
- Hospital Authority — Accident and Emergency Waiting Time (`aedwtdata2-en.json`)
- Hong Kong Observatory — Regional Weather & Active Warnings (`rhrread`, `warnsum`)
- Environmental Protection Department — Air Quality Health Index (AQHI)
- Centre for Health Protection, Department of Health — Flu Express (`flux_data.csv`)
