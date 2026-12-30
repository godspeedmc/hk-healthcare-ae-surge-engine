-- =============================================================================
-- Layer 02: Silver Cleaned & Harmonized 30-Minute HKT Operational Grid
-- Deduplicates live vs bootstrap (live takes precedence on identical keys),
-- snaps timestamps to 30-minute HKT intervals, imputes resuscitation N/A spikes
-- cleanly, and joins nearest HKO Weather, EPD AQHI, and weekly CHP Flu Express.
-- =============================================================================

CREATE OR REPLACE TABLE silver_ae_dedup AS
WITH gridded AS (
    SELECT
        TIME_BUCKET(INTERVAL '30 minutes', snapshot_ts_hkt) AS slot_ts_hkt,
        hospital_code,
        t3p50_hours,
        t3p95_hours,
        t45p50_hours,
        t45p95_hours,
        raw_wait_label,
        resuscitation_flag,
        schema_version,
        data_source,
        ROW_NUMBER() OVER (
            PARTITION BY TIME_BUCKET(INTERVAL '30 minutes', snapshot_ts_hkt), hospital_code
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, ingested_at_hkt DESC
        ) AS rn
    FROM bronze_ae_waiting
)
SELECT
    g.slot_ts_hkt,
    g.hospital_code,
    h.hospital_name,
    h.short_name,
    h.cluster_code,
    h.district,
    h.region,
    h.lat,
    h.lon,
    h.hko_station,
    h.aqhi_station,
    h.roadside_aqhi_station,
    h.acute_bed_tier,
    h.baseline_wait_hours,
    h.elderly_share_pct,
    h.private_diversion_elasticity,
    COALESCE(g.t3p50_hours, GREATEST(0.25, h.baseline_wait_hours * 0.22)) AS t3p50_hours,
    COALESCE(g.t3p95_hours, GREATEST(0.50, h.baseline_wait_hours * 0.42)) AS t3p95_hours,
    COALESCE(g.t45p50_hours, h.baseline_wait_hours * 0.60) AS t45p50_hours,
    -- When multiple resuscitations trigger "Not applicable", retain high-stress clinical floor
    COALESCE(
        g.t45p95_hours,
        CASE WHEN g.resuscitation_flag THEN GREATEST(6.5, h.baseline_wait_hours * 2.1) ELSE h.baseline_wait_hours END
    ) AS t45p95_hours,
    g.raw_wait_label,
    g.resuscitation_flag,
    g.schema_version,
    g.data_source
FROM gridded g
JOIN dim_hospital h ON g.hospital_code = h.hospital_code
WHERE g.rn = 1;

CREATE OR REPLACE TABLE silver_hko_dedup AS
WITH gridded AS (
    SELECT
        TIME_BUCKET(INTERVAL '30 minutes', snapshot_ts_hkt) AS slot_ts_hkt,
        hospital_code,
        temp_c,
        humidity_pct,
        rainfall_mm,
        cold_weather_warning,
        very_hot_warning,
        rainstorm_warning,
        typhoon_warning,
        active_warnings,
        data_source,
        ROW_NUMBER() OVER (
            PARTITION BY TIME_BUCKET(INTERVAL '30 minutes', snapshot_ts_hkt), hospital_code
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, ingested_at_hkt DESC
        ) AS rn
    FROM bronze_hko_weather
)
SELECT
    slot_ts_hkt,
    hospital_code,
    temp_c,
    humidity_pct,
    rainfall_mm,
    cold_weather_warning,
    very_hot_warning,
    rainstorm_warning,
    typhoon_warning,
    active_warnings
FROM gridded
WHERE rn = 1;

CREATE OR REPLACE TABLE silver_aqhi_hourly AS
WITH gridded AS (
    SELECT
        TIME_BUCKET(INTERVAL '60 minutes', snapshot_ts_hkt) AS hour_ts_hkt,
        aqhi_station,
        station_type,
        aqhi_value,
        health_risk,
        ROW_NUMBER() OVER (
            PARTITION BY TIME_BUCKET(INTERVAL '60 minutes', snapshot_ts_hkt), aqhi_station
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, ingested_at_hkt DESC
        ) AS rn
    FROM bronze_epd_aqhi
)
SELECT
    hour_ts_hkt,
    aqhi_station,
    station_type,
    aqhi_value,
    health_risk
FROM gridded
WHERE rn = 1;

CREATE OR REPLACE TABLE silver_chp_flu_dedup AS
WITH ranked AS (
    SELECT
        week_end_date,
        ili_gopc_per_1000,
        ili_gp_per_1000,
        flu_positivity_pct,
        flu_activity_tier,
        ROW_NUMBER() OVER (
            PARTITION BY week_end_date
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, ingested_at_hkt DESC
        ) AS rn
    FROM bronze_chp_flu
)
SELECT
    week_end_date,
    ili_gopc_per_1000,
    ili_gp_per_1000,
    flu_positivity_pct,
    flu_activity_tier
FROM ranked
WHERE rn = 1;

CREATE OR REPLACE TABLE silver_hospital_panel AS
SELECT
    ae.slot_ts_hkt,
    CAST(ae.slot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong' AS TIMESTAMP) AS local_ts_hkt,
    EXTRACT(DOW FROM ae.slot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')::INTEGER AS day_of_week,
    EXTRACT(HOUR FROM ae.slot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')::INTEGER AS hour_hkt,
    EXTRACT(MINUTE FROM ae.slot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')::INTEGER AS minute_hkt,
    ae.hospital_code,
    ae.hospital_name,
    ae.short_name,
    ae.cluster_code,
    ae.district,
    ae.region,
    ae.lat,
    ae.lon,
    ae.acute_bed_tier,
    ae.baseline_wait_hours,
    ae.elderly_share_pct,
    ae.private_diversion_elasticity,
    ae.t3p50_hours,
    ae.t3p95_hours,
    ae.t45p50_hours,
    ae.t45p95_hours,
    ROUND(ae.t3p95_hours / NULLIF(ae.t45p95_hours, 0.25), 4) AS t3_to_t45_ratio,
    ROUND(ae.t45p95_hours - ae.t45p50_hours, 3) AS t45_tail_spread_hours,
    ae.resuscitation_flag,
    ae.schema_version,
    ae.data_source,
    COALESCE(w.temp_c, 20.0) AS temp_c,
    COALESCE(w.humidity_pct, 75.0) AS humidity_pct,
    COALESCE(w.rainfall_mm, 0.0) AS rainfall_mm,
    COALESCE(w.cold_weather_warning, 0) AS cold_weather_warning,
    COALESCE(w.very_hot_warning, 0) AS very_hot_warning,
    COALESCE(w.rainstorm_warning, 0) AS rainstorm_warning,
    COALESCE(w.typhoon_warning, 0) AS typhoon_warning,
    COALESCE(w.active_warnings, 'NONE') AS active_warnings,
    COALESCE(aq_gen.aqhi_value, 4) AS aqhi_general,
    COALESCE(aq_road.aqhi_value, aq_gen.aqhi_value, 4) AS aqhi_roadside,
    GREATEST(COALESCE(aq_gen.aqhi_value, 4), COALESCE(aq_road.aqhi_value, 0)) AS aqhi_effective,
    COALESCE(aq_gen.health_risk, 'Moderate') AS aqhi_health_risk,
    COALESCE(flu.ili_gopc_per_1000, 5.0) AS ili_gopc_per_1000,
    COALESCE(flu.ili_gp_per_1000, 40.0) AS ili_gp_per_1000,
    COALESCE(flu.flu_positivity_pct, 8.0) AS flu_positivity_pct,
    COALESCE(flu.flu_activity_tier, 'Baseline') AS flu_activity_tier
FROM silver_ae_dedup ae
LEFT JOIN silver_hko_dedup w
    ON ae.slot_ts_hkt = w.slot_ts_hkt AND ae.hospital_code = w.hospital_code
LEFT JOIN silver_aqhi_hourly aq_gen
    ON TIME_BUCKET(INTERVAL '60 minutes', ae.slot_ts_hkt) = aq_gen.hour_ts_hkt
   AND ae.aqhi_station = aq_gen.aqhi_station
LEFT JOIN silver_aqhi_hourly aq_road
    ON TIME_BUCKET(INTERVAL '60 minutes', ae.slot_ts_hkt) = aq_road.hour_ts_hkt
   AND ae.roadside_aqhi_station = aq_road.aqhi_station
ASOF LEFT JOIN silver_chp_flu_dedup flu
    ON CAST(ae.slot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong' AS DATE) >= flu.week_end_date;
