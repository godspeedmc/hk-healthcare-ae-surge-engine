-- =============================================================================
-- Layer 05: Power BI Kimball Star Schema Views (Parquet/CSV Export Ready)
-- =============================================================================

CREATE OR REPLACE VIEW pbi_dim_cluster AS
SELECT
    cluster_code,
    cluster_name,
    region,
    insured_member_share,
    private_clinic_density
FROM dim_cluster;

CREATE OR REPLACE VIEW pbi_dim_hospital AS
SELECT
    hospital_code,
    hospital_name,
    short_name,
    cluster_code,
    district,
    region,
    lat,
    lon,
    hko_station,
    aqhi_station,
    roadside_aqhi_station,
    acute_bed_tier,
    baseline_wait_hours,
    elderly_share_pct,
    private_diversion_elasticity
FROM dim_hospital;

CREATE OR REPLACE VIEW pbi_dim_alert_tier AS
SELECT 1 AS alert_tier_id, 'Normal (<3h)' AS alert_tier_label, '#10B981' AS hex_color
UNION ALL
SELECT 2 AS alert_tier_id, 'Moderate Surge (3-6h)' AS alert_tier_label, '#F59E0B' AS hex_color
UNION ALL
SELECT 3 AS alert_tier_id, 'Critical Bottleneck (>=6h)' AS alert_tier_label, '#EF4444' AS hex_color;

CREATE OR REPLACE VIEW pbi_dim_date_time AS
SELECT DISTINCT
    CAST(STRFTIME(local_ts_hkt, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    slot_ts_hkt,
    local_ts_hkt,
    CAST(local_ts_hkt AS DATE) AS date_hkt,
    EXTRACT(YEAR FROM local_ts_hkt)::INTEGER AS year_hkt,
    EXTRACT(MONTH FROM local_ts_hkt)::INTEGER AS month_hkt,
    day_of_week,
    hour_hkt,
    minute_hkt,
    is_weekend,
    is_monday,
    CASE
        WHEN hour_hkt BETWEEN 8 AND 13 THEN 'Morning Peak'
        WHEN hour_hkt BETWEEN 18 AND 23 THEN 'Evening Surge'
        WHEN hour_hkt BETWEEN 2 AND 6 THEN 'Overnight Trough'
        ELSE 'Inter-Peak'
    END AS hk_shift_band
FROM gold_ae_surge_features;

CREATE OR REPLACE VIEW pbi_fact_ae_surge AS
SELECT
    CAST(STRFTIME(local_ts_hkt, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    hospital_code,
    cluster_code,
    alert_tier_id,
    data_source,
    t3p50_hours,
    t3p95_hours,
    t45p50_hours,
    t45p95_hours,
    rolling_14d_median_wait_h,
    baseline_wait_ratio,
    hospital_wait_pct_rank,
    cluster_spillover_index,
    adjacent_bottleneck_count,
    resuscitation_flag,
    CASE WHEN t45p95_hours >= 3.0 THEN 1 ELSE 0 END AS is_surge_3h,
    CASE WHEN t45p95_hours >= 6.0 THEN 1 ELSE 0 END AS is_critical_6h,
    target_wait_6h,
    target_wait_24h,
    -- Real-time Outpatient Private Clinic Diversion Score (0-100) for Power BI direct slicing
    ROUND(
        LEAST(100.0, GREATEST(0.0,
            100.0 / (1.0 + EXP(-0.85 * (t45p95_hours - 3.6))) * 0.72
            + cluster_spillover_index * 16.0
            + (CASE WHEN cold_weather_warning = 1 THEN 6.0 ELSE 0.0 END)
            + GREATEST(0.0, aqhi_effective - 6.0) * 2.2
        )) * (0.85 + 0.15 * private_diversion_elasticity),
        2
    ) AS diversion_risk_score
FROM gold_ae_surge_features;

CREATE OR REPLACE VIEW pbi_fact_env_exposure AS
SELECT
    CAST(STRFTIME(local_ts_hkt, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    cluster_code,
    ROUND(AVG(temp_c), 2) AS avg_temp_c,
    ROUND(MAX(temp_drop_24h), 2) AS max_temp_drop_24h,
    ROUND(AVG(humidity_pct), 1) AS avg_humidity_pct,
    ROUND(MAX(rainfall_mm), 1) AS max_rainfall_mm,
    MAX(aqhi_effective) AS max_aqhi,
    MAX(aqhi_max_12h) AS max_aqhi_12h,
    MAX(cold_weather_warning) AS cold_weather_warning,
    MAX(very_hot_warning) AS very_hot_warning,
    ROUND(AVG(flu_positivity_pct), 2) AS flu_positivity_pct,
    ROUND(AVG(ili_gp_per_1000), 2) AS ili_gp_per_1000,
    ROUND(AVG(cold_aqhi_elderly_risk), 4) AS cold_aqhi_elderly_risk
FROM gold_ae_surge_features
GROUP BY 1, 2;

CREATE OR REPLACE VIEW pbi_fact_actuarial_claims AS
SELECT
    f.datetime_key,
    f.hospital_code,
    f.cluster_code,
    f.diversion_risk_score,
    -- Modeled incremental private outpatient claims per 100k insured lives (30-min annualized daily rate)
    ROUND(
        (100000.0 / 10000.0) * 14.5 * (c.insured_member_share / NULLIF(hc.hospitals_in_cluster, 0))
        * (0.48 * (f.diversion_risk_score / 100.0)),
        3
    ) AS incremental_daily_claims_per_100k,
    ROUND(
        (100000.0 / 10000.0) * 14.5 * (c.insured_member_share / NULLIF(hc.hospitals_in_cluster, 0))
        * (0.48 * (f.diversion_risk_score / 100.0))
        * (0.58 * 520.0 + 0.24 * 2400.0 + 0.18 * 340.0),
        2
    ) AS projected_daily_claims_uplift_hkd,
    ROUND(
        (100000.0 / 10000.0) * 14.5 * (c.insured_member_share / NULLIF(hc.hospitals_in_cluster, 0))
        * (0.48 * (f.diversion_risk_score / 100.0))
        * 0.24 * 0.30 * (2400.0 - 340.0),
        2
    ) AS telemed_deflection_savings_hkd
FROM pbi_fact_ae_surge f
JOIN dim_cluster c ON f.cluster_code = c.cluster_code
JOIN (
    SELECT cluster_code, COUNT(*) AS hospitals_in_cluster
    FROM dim_hospital
    GROUP BY cluster_code
) hc ON f.cluster_code = hc.cluster_code;
