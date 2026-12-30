-- =============================================================================
-- Layer 04: Gold Cluster Summary & Latest Operational Hospital Snapshot
-- =============================================================================

CREATE OR REPLACE TABLE gold_cluster_hourly_kpis AS
SELECT
    TIME_BUCKET(INTERVAL '60 minutes', slot_ts_hkt) AS hour_ts_hkt,
    cluster_code,
    COUNT(DISTINCT hospital_code) AS hospital_count,
    ROUND(AVG(t45p95_hours), 2) AS avg_wait_t45p95_h,
    ROUND(MAX(t45p95_hours), 2) AS max_wait_t45p95_h,
    ROUND(AVG(t3p95_hours), 2) AS avg_wait_t3p95_h,
    ROUND(AVG(baseline_wait_ratio), 3) AS avg_baseline_ratio,
    ROUND(AVG(cluster_spillover_index), 3) AS avg_spillover_index,
    ROUND(AVG(temp_c), 2) AS avg_temp_c,
    ROUND(MAX(temp_drop_24h), 2) AS max_temp_drop_24h,
    MAX(aqhi_effective) AS max_aqhi,
    MAX(cold_weather_warning) AS cold_warning_active,
    MAX(very_hot_warning) AS hot_warning_active,
    ROUND(AVG(flu_positivity_pct), 2) AS flu_positivity_pct,
    ROUND(AVG(CASE WHEN t45p95_hours >= 3.0 THEN 1.0 ELSE 0.0 END), 3) AS pct_hospitals_over_3h,
    ROUND(AVG(CASE WHEN t45p95_hours >= 6.0 THEN 1.0 ELSE 0.0 END), 3) AS pct_hospitals_over_6h
FROM gold_ae_surge_features
GROUP BY 1, 2;

CREATE OR REPLACE TABLE gold_latest_hospital_state AS
WITH latest_ts AS (
    SELECT MAX(slot_ts_hkt) AS max_ts FROM gold_ae_surge_features
)
SELECT
    f.*,
    RANK() OVER (ORDER BY f.t45p95_hours DESC, f.baseline_wait_ratio DESC) AS congestion_rank
FROM gold_ae_surge_features f
JOIN latest_ts l ON f.slot_ts_hkt = l.max_ts;
