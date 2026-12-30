# Power BI Star Schema & Executive Actuarial DAX Guide

This guide explains how to connect **Power BI Desktop** to the DuckDB Gold Star Schema exported by `hk-ae-surge export-pbi` (`data/powerbi/*.parquet` or `*.csv`).

## 1. Star Schema Data Model

```mermaid
erDiagram
    pbi_dim_date_time ||--o{ pbi_fact_ae_surge : "datetime_key"
    pbi_dim_date_time ||--o{ pbi_fact_env_exposure : "datetime_key"
    pbi_dim_date_time ||--o{ pbi_fact_actuarial_claims : "datetime_key"

    pbi_dim_hospital ||--o{ pbi_fact_ae_surge : "hospital_code"
    pbi_dim_hospital ||--o{ pbi_fact_actuarial_claims : "hospital_code"

    pbi_dim_cluster ||--o{ pbi_dim_hospital : "cluster_code"
    pbi_dim_cluster ||--o{ pbi_fact_env_exposure : "cluster_code"

    pbi_dim_alert_tier ||--o{ pbi_fact_ae_surge : "alert_tier_id"
```

## 2. Connecting Power BI Desktop

1. Run the local pipeline to generate fresh star-schema exports:
   ```bash
   hk-ae-surge bootstrap --days 60
   hk-ae-surge transform
   hk-ae-surge export-pbi
   ```
2. In Power BI Desktop: **Home -> Get Data -> Parquet** (or **Folder** pointed at `data/powerbi/`).
3. Load all 4 dimension tables (`pbi_dim_cluster`, `pbi_dim_hospital`, `pbi_dim_alert_tier`, `pbi_dim_date_time`) and 3 fact tables (`pbi_fact_ae_surge`, `pbi_fact_env_exposure`, `pbi_fact_actuarial_claims`).
4. Confirm single-direction `1:*` relationships matching the ER diagram above.
5. Map `pbi_dim_hospital[lat]` and `pbi_dim_hospital[lon]` (Data Category: Latitude / Longitude) to Azure Maps or Filled Map visuals colored by `Avg Diversion Risk Score`.

## 3. Executive Healthcare & Insurance Actuarial DAX Measures

Create a `_Measures` table in Power BI and add the following production DAX measures:

```dax
// 1. Average Public A&E Waiting Time (Triage IV/V 95th Percentile)
Avg AE Wait (p95 hrs) =
AVERAGE ( pbi_fact_ae_surge[t45p95_hours] )

// 2. Average Urgent Triage III Waiting Time (Clinical Acuity Backlog)
Avg Urgent Triage III Wait (p95 hrs) =
AVERAGE ( pbi_fact_ae_surge[t3p95_hours] )

// 3. Historical Baseline Ratio (Current vs 14-Day Same-DOW-Hour Median)
Avg Baseline Wait Ratio =
AVERAGE ( pbi_fact_ae_surge[baseline_wait_ratio] )

// 4. Moderate Surge Breach Rate (>=3 Hours)
Surge 3h Breach Rate % =
DIVIDE (
    SUM ( pbi_fact_ae_surge[is_surge_3h] ),
    COUNTROWS ( pbi_fact_ae_surge )
)

// 5. Critical Bottleneck Rate (>=6 Hours)
Critical 6h Bottleneck Rate % =
DIVIDE (
    SUM ( pbi_fact_ae_surge[is_critical_6h] ),
    COUNTROWS ( pbi_fact_ae_surge )
)

// 6. Cross-Hospital Cluster Spillover Pressure (0-100%)
Avg Cluster Spillover Index =
AVERAGE ( pbi_fact_ae_surge[cluster_spillover_index] )

// 7. Outpatient Private Clinic Diversion Score (0-100)
Avg Diversion Risk Score =
AVERAGE ( pbi_fact_ae_surge[diversion_risk_score] )

// 8. Projected Daily Incremental Private Outpatient Claims (per 100k Lives)
Daily Incremental Claims (per 100k) =
AVERAGEX (
    VALUES ( pbi_dim_date_time[date_hkt] ),
    CALCULATE ( SUM ( pbi_fact_actuarial_claims[incremental_daily_claims_per_100k] ) )
)

// 9. Projected Daily Private Claims Uplift (HK$)
Daily Claims Uplift (HK$) =
AVERAGEX (
    VALUES ( pbi_dim_date_time[date_hkt] ),
    CALCULATE ( SUM ( pbi_fact_actuarial_claims[projected_daily_claims_uplift_hkd] ) )
)

// 10. Telemedicine Triage Deflection Savings (HK$/day)
Telemed Deflection Savings (HK$) =
AVERAGEX (
    VALUES ( pbi_dim_date_time[date_hkt] ),
    CALCULATE ( SUM ( pbi_fact_actuarial_claims[telemed_deflection_savings_hkd] ) )
)

// 11. Cold Surge Flagged Hours (%)
Cold Warning Share % =
AVERAGE ( pbi_fact_env_exposure[cold_weather_warning] )

// 12. High AQHI (>=7) Respiratory Stress Rate
High AQHI Stress Rate % =
DIVIDE (
    CALCULATE ( COUNTROWS ( pbi_fact_env_exposure ), pbi_fact_env_exposure[max_aqhi] >= 7 ),
    COUNTROWS ( pbi_fact_env_exposure )
)
```

## 4. Recommended 3-Page Executive Report Layout

- **Page 1 — Live 18-Hospital Capacity & Cluster Map**: Azure Maps bubble chart sized by `Avg AE Wait (p95 hrs)` and colored by `Avg Diversion Risk Score`, KPI cards for `Surge 3h Breach Rate %`, `Critical 6h Bottleneck Rate %`, and `Daily Claims Uplift (HK$)`, plus cluster slicer (`HKEC`, `HKWC`, `KCC`, `KEC`, `KWC`, `NTEC`, `NTWC`).
- **Page 2 — Environmental & Flu Triggers**: Dual-axis line chart overlaying `max_temp_drop_24h` and `max_aqhi` against `Avg AE Wait (p95 hrs)` with `flu_positivity_pct` ribbon and Cluster Spillover decomposition.
- **Page 3 — Insurance Claims & Telemedicine Triage**: Waterfall of `Daily Claims Uplift (HK$)` by HA Cluster, net claims after `Telemed Deflection Savings (HK$)`, and What-If Parameter sliders for Insured Lives and Unit Costs.
