-- =============================================================================
-- Layer 01: Bronze Schema & Dimension Tables (DuckDB)
-- Hong Kong Public Healthcare & A&E Surge Prediction Engine
-- =============================================================================

CREATE TABLE IF NOT EXISTS dim_cluster (
    cluster_code VARCHAR PRIMARY KEY,
    cluster_name VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    insured_member_share DOUBLE NOT NULL,
    private_clinic_density DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_hospital (
    hospital_code VARCHAR PRIMARY KEY,
    hospital_name VARCHAR NOT NULL,
    short_name VARCHAR NOT NULL,
    cluster_code VARCHAR NOT NULL,
    district VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    lat DOUBLE NOT NULL,
    lon DOUBLE NOT NULL,
    hko_station VARCHAR NOT NULL,
    aqhi_station VARCHAR NOT NULL,
    roadside_aqhi_station VARCHAR,
    acute_bed_tier VARCHAR NOT NULL,
    baseline_wait_hours DOUBLE NOT NULL,
    elderly_share_pct DOUBLE NOT NULL,
    private_diversion_elasticity DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_spillover_edge (
    source_hospital VARCHAR NOT NULL,
    target_hospital VARCHAR NOT NULL,
    edge_weight DOUBLE NOT NULL,
    edge_type VARCHAR NOT NULL,
    corridor VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_ae_waiting (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    ingested_at_hkt TIMESTAMPTZ NOT NULL,
    hospital_code VARCHAR NOT NULL,
    hospital_name VARCHAR NOT NULL,
    cluster_code VARCHAR NOT NULL,
    t3p50_hours DOUBLE,
    t3p95_hours DOUBLE,
    t45p50_hours DOUBLE,
    t45p95_hours DOUBLE,
    raw_wait_label VARCHAR,
    resuscitation_flag BOOLEAN NOT NULL DEFAULT FALSE,
    schema_version VARCHAR NOT NULL DEFAULT 'v2',
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_hko_weather (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    ingested_at_hkt TIMESTAMPTZ NOT NULL,
    hospital_code VARCHAR NOT NULL,
    hko_station VARCHAR NOT NULL,
    temp_c DOUBLE NOT NULL,
    humidity_pct DOUBLE NOT NULL,
    rainfall_mm DOUBLE NOT NULL,
    cold_weather_warning INTEGER NOT NULL,
    very_hot_warning INTEGER NOT NULL,
    rainstorm_warning INTEGER NOT NULL,
    typhoon_warning INTEGER NOT NULL,
    active_warnings VARCHAR NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_epd_aqhi (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    ingested_at_hkt TIMESTAMPTZ NOT NULL,
    aqhi_station VARCHAR NOT NULL,
    station_type VARCHAR NOT NULL,
    aqhi_value INTEGER NOT NULL,
    health_risk VARCHAR NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_chp_flu (
    week_end_date DATE NOT NULL,
    ingested_at_hkt TIMESTAMPTZ NOT NULL,
    ili_gopc_per_1000 DOUBLE NOT NULL,
    ili_gp_per_1000 DOUBLE NOT NULL,
    flu_positivity_pct DOUBLE NOT NULL,
    flu_activity_tier VARCHAR NOT NULL,
    data_source VARCHAR NOT NULL
);
