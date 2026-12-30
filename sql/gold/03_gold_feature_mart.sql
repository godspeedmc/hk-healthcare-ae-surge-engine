-- =============================================================================
-- Layer 03: Gold Analytical Feature Mart (Window Functions + Spillover Lags)
-- Implements:
--   1. Historical Baseline Ratio (rolling 14-day median by hospital, DOW, hour)
--   2. Cross-Hospital Cluster Spillover Index (adjacent hubs >4h, 1-2h prior)
--   3. 6h / 12h / 24h Environmental Exposure Lags (rolling max AQHI, temp drops)
--   4. Strictly forward-looking supervised targets (+6h and +24h surge & wait)
-- =============================================================================

CREATE OR REPLACE TABLE gold_ae_surge_features AS
WITH temporal_windows AS (
    SELECT
        p.*,
        -- Rolling 14-day (up to 4 prior matching DOW+hour observations, ~28 slots) median baseline
        MEDIAN(p.t45p95_hours) OVER (
            PARTITION BY p.hospital_code, p.day_of_week, p.hour_hkt
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
        ) AS rolling_14d_median_wait_h,
        AVG(p.t45p95_hours) OVER (
            PARTITION BY p.hospital_code, p.day_of_week, p.hour_hkt
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
        ) AS rolling_14d_mean_wait_h,
        PERCENT_RANK() OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.t45p95_hours
        ) AS hospital_wait_pct_rank,

        -- Wait-time temporal lags (30m step -> 1=30m, 2=1h, 4=2h, 12=6h, 48=24h)
        LAG(p.t45p95_hours, 1) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS wait_lag_30m,
        LAG(p.t45p95_hours, 2) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS wait_lag_1h,
        LAG(p.t45p95_hours, 4) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS wait_lag_2h,
        LAG(p.t45p95_hours, 12) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS wait_lag_6h,
        LAG(p.t45p95_hours, 48) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS wait_lag_24h,
        AVG(p.t45p95_hours) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 12 PRECEDING AND CURRENT ROW
        ) AS wait_rolling_mean_6h,

        -- Rolling 6h / 12h / 24h AQHI max exposure
        MAX(p.aqhi_effective) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 12 PRECEDING AND CURRENT ROW
        ) AS aqhi_max_6h,
        MAX(p.aqhi_effective) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 24 PRECEDING AND CURRENT ROW
        ) AS aqhi_max_12h,
        MAX(p.aqhi_effective) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 48 PRECEDING AND CURRENT ROW
        ) AS aqhi_max_24h,

        -- Rolling 6h / 12h / 24h temperature drops (max over prior window minus current temp)
        GREATEST(0.0, MAX(p.temp_c) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 12 PRECEDING AND CURRENT ROW
        ) - p.temp_c) AS temp_drop_6h,
        GREATEST(0.0, MAX(p.temp_c) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 24 PRECEDING AND CURRENT ROW
        ) - p.temp_c) AS temp_drop_12h,
        GREATEST(0.0, MAX(p.temp_c) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 48 PRECEDING AND CURRENT ROW
        ) - p.temp_c) AS temp_drop_24h,

        -- Cold warning persistence (hours active in past 24h)
        SUM(p.cold_weather_warning) OVER (
            PARTITION BY p.hospital_code
            ORDER BY p.slot_ts_hkt
            ROWS BETWEEN 48 PRECEDING AND CURRENT ROW
        ) * 0.5 AS cold_warning_hours_24h,

        -- Strictly forward-looking supervised targets (+6h = 12 steps, +24h = 48 steps)
        LEAD(p.t45p95_hours, 12) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS target_wait_6h,
        LEAD(p.t45p95_hours, 48) OVER (PARTITION BY p.hospital_code ORDER BY p.slot_ts_hkt) AS target_wait_24h
    FROM silver_hospital_panel p
),
neighbor_spillover AS (
    -- Measure whether adjacent hospitals hit >4.0h bottleneck 1h to 2h earlier
    SELECT
        src.slot_ts_hkt,
        e.target_hospital AS hospital_code,
        SUM(
            e.edge_weight * CASE
                WHEN GREATEST(COALESCE(src.wait_lag_1h, 0.0), COALESCE(src.wait_lag_2h, 0.0)) >= 4.0
                THEN 1.0 ELSE 0.0
            END
        ) / NULLIF(SUM(e.edge_weight), 0.0) AS cluster_spillover_index,
        SUM(
            e.edge_weight * GREATEST(COALESCE(src.wait_lag_1h, src.t45p95_hours), COALESCE(src.wait_lag_2h, src.t45p95_hours))
        ) / NULLIF(SUM(e.edge_weight), 0.0) AS neighbor_weighted_wait_lag1_2h,
        MAX(GREATEST(COALESCE(src.wait_lag_1h, 0.0), COALESCE(src.wait_lag_2h, 0.0))) AS neighbor_max_wait_lag1_2h,
        SUM(CASE WHEN COALESCE(src.wait_lag_1h, 0.0) >= 4.0 THEN 1 ELSE 0 END) AS adjacent_bottleneck_count
    FROM temporal_windows src
    JOIN dim_spillover_edge e
        ON src.hospital_code = e.source_hospital
    GROUP BY src.slot_ts_hkt, e.target_hospital
),
cluster_agg AS (
    SELECT
        slot_ts_hkt,
        cluster_code,
        AVG(t45p95_hours) AS cluster_avg_wait_h,
        MAX(t45p95_hours) AS cluster_max_wait_h,
        AVG(CASE WHEN t45p95_hours >= 3.0 THEN 1.0 ELSE 0.0 END) AS cluster_share_over_3h,
        AVG(CASE WHEN t45p95_hours >= 6.0 THEN 1.0 ELSE 0.0 END) AS cluster_share_over_6h
    FROM temporal_windows
    GROUP BY slot_ts_hkt, cluster_code
)
SELECT
    tw.slot_ts_hkt,
    tw.local_ts_hkt,
    tw.day_of_week,
    tw.hour_hkt,
    tw.minute_hkt,
    CASE WHEN tw.day_of_week IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
    CASE WHEN tw.day_of_week = 1 THEN 1 ELSE 0 END AS is_monday,
    tw.hospital_code,
    tw.hospital_name,
    tw.short_name,
    tw.cluster_code,
    tw.district,
    tw.region,
    tw.lat,
    tw.lon,
    tw.acute_bed_tier,
    tw.baseline_wait_hours,
    tw.elderly_share_pct,
    tw.private_diversion_elasticity,
    tw.t3p50_hours,
    tw.t3p95_hours,
    tw.t45p50_hours,
    tw.t45p95_hours,
    tw.t3_to_t45_ratio,
    tw.t45_tail_spread_hours,
    tw.resuscitation_flag,
    tw.data_source,

    -- Historical Baseline Ratio & Momentum
    COALESCE(tw.rolling_14d_median_wait_h, tw.baseline_wait_hours) AS rolling_14d_median_wait_h,
    COALESCE(tw.rolling_14d_mean_wait_h, tw.baseline_wait_hours) AS rolling_14d_mean_wait_h,
    ROUND(tw.t45p95_hours / NULLIF(COALESCE(tw.rolling_14d_median_wait_h, tw.baseline_wait_hours), 0.25), 4) AS baseline_wait_ratio,
    ROUND(tw.hospital_wait_pct_rank, 4) AS hospital_wait_pct_rank,
    COALESCE(tw.wait_lag_30m, tw.t45p95_hours) AS wait_lag_30m,
    COALESCE(tw.wait_lag_1h, tw.t45p95_hours) AS wait_lag_1h,
    COALESCE(tw.wait_lag_2h, tw.t45p95_hours) AS wait_lag_2h,
    COALESCE(tw.wait_lag_6h, tw.t45p95_hours) AS wait_lag_6h,
    COALESCE(tw.wait_lag_24h, tw.t45p95_hours) AS wait_lag_24h,
    ROUND(tw.t45p95_hours - COALESCE(tw.wait_lag_2h, tw.t45p95_hours), 3) AS wait_velocity_2h,
    ROUND(tw.t45p95_hours - COALESCE(tw.wait_lag_6h, tw.t45p95_hours), 3) AS wait_velocity_6h,
    ROUND(tw.wait_rolling_mean_6h, 3) AS wait_rolling_mean_6h,

    -- Spillover & Cluster Context
    ROUND(COALESCE(ns.cluster_spillover_index, 0.0), 4) AS cluster_spillover_index,
    ROUND(COALESCE(ns.neighbor_weighted_wait_lag1_2h, tw.t45p95_hours), 3) AS neighbor_weighted_wait_lag1_2h,
    ROUND(COALESCE(ns.neighbor_max_wait_lag1_2h, tw.t45p95_hours), 3) AS neighbor_max_wait_lag1_2h,
    COALESCE(ns.adjacent_bottleneck_count, 0) AS adjacent_bottleneck_count,
    ROUND(ca.cluster_avg_wait_h, 3) AS cluster_avg_wait_h,
    ROUND(ca.cluster_max_wait_h, 3) AS cluster_max_wait_h,
    ROUND(ca.cluster_share_over_3h, 4) AS cluster_share_over_3h,
    ROUND(ca.cluster_share_over_6h, 4) AS cluster_share_over_6h,

    -- Environmental Exposure & Interactions
    tw.temp_c,
    tw.humidity_pct,
    tw.rainfall_mm,
    tw.cold_weather_warning,
    tw.very_hot_warning,
    tw.rainstorm_warning,
    tw.typhoon_warning,
    tw.active_warnings,
    tw.aqhi_general,
    tw.aqhi_roadside,
    tw.aqhi_effective,
    tw.aqhi_health_risk,
    tw.aqhi_max_6h,
    tw.aqhi_max_12h,
    tw.aqhi_max_24h,
    ROUND(tw.temp_drop_6h, 2) AS temp_drop_6h,
    ROUND(tw.temp_drop_12h, 2) AS temp_drop_12h,
    ROUND(tw.temp_drop_24h, 2) AS temp_drop_24h,
    ROUND(tw.cold_warning_hours_24h, 1) AS cold_warning_hours_24h,
    tw.ili_gopc_per_1000,
    tw.ili_gp_per_1000,
    tw.flu_positivity_pct,
    tw.flu_activity_tier,

    -- Compound Actuarial/Clinical Environmental Stress Interactions
    ROUND(
        (GREATEST(0.0, tw.temp_drop_24h - 3.0) * 0.6 + GREATEST(0.0, 14.0 - tw.temp_c) * 0.5)
        * (GREATEST(0.0, tw.aqhi_max_12h - 4.0) / 5.0)
        * (tw.elderly_share_pct / 22.0),
        4
    ) AS cold_aqhi_elderly_risk,
    ROUND(
        (tw.flu_positivity_pct / 10.0) * (1.0 + tw.cold_weather_warning * 0.5) * (tw.elderly_share_pct / 22.0),
        4
    ) AS flu_cold_elderly_index,

    -- Alert Tier
    CASE
        WHEN tw.t45p95_hours >= 6.0 THEN 3
        WHEN tw.t45p95_hours >= 3.0 THEN 2
        ELSE 1
    END AS alert_tier_id,

    -- Forward Supervised Targets
    tw.target_wait_6h,
    CASE WHEN tw.target_wait_6h IS NOT NULL THEN CASE WHEN tw.target_wait_6h >= 3.0 THEN 1 ELSE 0 END END AS target_surge_3h_6h,
    CASE WHEN tw.target_wait_6h IS NOT NULL THEN CASE WHEN tw.target_wait_6h >= 6.0 THEN 1 ELSE 0 END END AS target_surge_6h_6h,
    tw.target_wait_24h,
    CASE WHEN tw.target_wait_24h IS NOT NULL THEN CASE WHEN tw.target_wait_24h >= 3.0 THEN 1 ELSE 0 END END AS target_surge_3h_24h,
    CASE WHEN tw.target_wait_24h IS NOT NULL THEN CASE WHEN tw.target_wait_24h >= 6.0 THEN 1 ELSE 0 END END AS target_surge_6h_24h
FROM temporal_windows tw
LEFT JOIN neighbor_spillover ns
    ON tw.slot_ts_hkt = ns.slot_ts_hkt AND tw.hospital_code = ns.hospital_code
JOIN cluster_agg ca
    ON tw.slot_ts_hkt = ca.slot_ts_hkt AND tw.cluster_code = ca.cluster_code;
