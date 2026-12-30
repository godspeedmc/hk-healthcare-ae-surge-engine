"""DuckDB Bronze -> Silver -> Gold -> Power BI Star Schema Orchestrator & DQ Checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hk_ae_surge.config import ProjectPaths, TopologyConfig

duckdb: Any
try:
    import duckdb as _duckdb

    duckdb = _duckdb
except ImportError:  # pragma: no cover
    duckdb = None


PBI_EXPORT_TABLES: tuple[str, ...] = (
    "pbi_dim_cluster",
    "pbi_dim_hospital",
    "pbi_dim_alert_tier",
    "pbi_dim_date_time",
    "pbi_fact_ae_surge",
    "pbi_fact_env_exposure",
    "pbi_fact_actuarial_claims",
)

SQL_PIPELINE_FILES: tuple[str, ...] = (
    "bronze/01_schema.sql",
    "silver/02_silver_clean.sql",
    "gold/03_gold_feature_mart.sql",
    "gold/04_gold_cluster_summary.sql",
    "powerbi/05_pbi_star_schema.sql",
)


@dataclass
class WarehouseBuildSummary:
    db_path: str
    bronze_ae_rows: int
    silver_panel_rows: int
    gold_feature_rows: int
    latest_hospital_rows: int
    dq_checks_passed: list[str]


def _require_duckdb() -> Any:
    if duckdb is None:
        raise RuntimeError(
            "duckdb is not installed in this Python environment. "
            "Run `pip install -e .` to execute the DuckDB warehouse pipeline."
        )
    return duckdb


def _populate_dimensions(conn: Any, topology: TopologyConfig) -> None:
    conn.execute("DELETE FROM dim_cluster")
    conn.executemany(
        "INSERT INTO dim_cluster VALUES (?, ?, ?, ?, ?)",
        [
            (
                c.cluster_code,
                c.cluster_name,
                c.region,
                c.insured_member_share,
                c.private_clinic_density,
            )
            for c in topology.clusters
        ],
    )

    conn.execute("DELETE FROM dim_hospital")
    conn.executemany(
        "INSERT INTO dim_hospital VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                h.hospital_code,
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
            )
            for h in topology.hospitals
        ],
    )

    conn.execute("DELETE FROM dim_spillover_edge")
    conn.executemany(
        "INSERT INTO dim_spillover_edge VALUES (?, ?, ?, ?, ?)",
        [
            (e.source, e.target, e.weight, e.edge_type, e.corridor)
            for e in topology.spillover_edges
        ],
    )


def _collect_parquet_files(paths: ProjectPaths, table_name: str) -> list[Path]:
    files: list[Path] = []
    boot_file = paths.data_bootstrap_dir / f"{table_name}.parquet"
    if boot_file.exists():
        files.append(boot_file)
    if paths.data_raw_dir.exists():
        files.extend(sorted(paths.data_raw_dir.glob(f"dt=*/{table_name}.parquet")))
    return files


def _load_bronze_table(
    conn: Any,
    table_name: str,
    files: list[Path],
    columns: list[tuple[str, str]],
) -> int:
    conn.execute(f"DELETE FROM {table_name}")
    if not files:
        return 0
    file_list_sql = ", ".join(f"'{p.as_posix()}'" for p in files)
    col_names_sql = ", ".join(name for name, _ in columns)
    select_expr_sql = ", ".join(f"{expr} AS {name}" for name, expr in columns)
    conn.execute(
        f"""
        INSERT INTO {table_name} ({col_names_sql})
        SELECT {select_expr_sql}
        FROM read_parquet([{file_list_sql}], union_by_name=true)
        """
    )
    row = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
    return int(row[0]) if row else 0


def _run_dq_checks(conn: Any) -> list[str]:
    passed: list[str] = []

    # 1. Exact 18 HA hospitals in latest snapshot
    latest_h = int(conn.execute("SELECT COUNT(*) FROM gold_latest_hospital_state").fetchone()[0])
    if latest_h != 18:
        raise ValueError(f"DQ check failed: expected 18 hospitals in latest snapshot, got {latest_h}")
    passed.append("latest_snapshot_has_18_hospitals")

    # 2. Zero duplicate (slot_ts_hkt, hospital_code) keys in Gold
    dup_cnt = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT slot_ts_hkt, hospital_code, COUNT(*) AS c
                FROM gold_ae_surge_features
                GROUP BY 1, 2
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )
    if dup_cnt != 0:
        raise ValueError(f"DQ check failed: found {dup_cnt} duplicate hospital-slot keys in Gold")
    passed.append("gold_unique_hospital_slot_keys")

    # 3. Cluster Spillover Index bounded in [0, 1]
    bad_spill = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM gold_ae_surge_features
            WHERE cluster_spillover_index < 0.0 OR cluster_spillover_index > 1.0
            """
        ).fetchone()[0]
    )
    if bad_spill != 0:
        raise ValueError(f"DQ check failed: {bad_spill} out-of-bounds cluster_spillover_index rows")
    passed.append("spillover_index_bounded_0_1")

    # 4. Non-null rolling 14d median and baseline wait ratio
    null_base = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM gold_ae_surge_features
            WHERE rolling_14d_median_wait_h IS NULL OR baseline_wait_ratio IS NULL
            """
        ).fetchone()[0]
    )
    if null_base != 0:
        raise ValueError(f"DQ check failed: {null_base} null baseline_wait_ratio rows")
    passed.append("non_null_rolling_14d_baseline_ratio")

    # 5. Non-negative temperature drops
    neg_drop = int(
        conn.execute(
            "SELECT COUNT(*) FROM gold_ae_surge_features WHERE temp_drop_24h < 0.0"
        ).fetchone()[0]
    )
    if neg_drop != 0:
        raise ValueError(f"DQ check failed: {neg_drop} negative temp_drop_24h rows")
    passed.append("non_negative_env_temp_drops")

    return passed


def build_warehouse(
    topology: TopologyConfig,
    paths: ProjectPaths,
) -> WarehouseBuildSummary:
    """Execute full Bronze -> Silver -> Gold -> Power BI DuckDB build and DQ assertions."""
    ddb = _require_duckdb()
    paths.ensure_dirs()

    conn = ddb.connect(str(paths.duckdb_path))
    try:
        # 1. Bronze DDL
        ddl_sql = (paths.sql_dir / "bronze/01_schema.sql").read_text(encoding="utf-8")
        conn.execute(ddl_sql)
        _populate_dimensions(conn, topology)

        # 2. Load Bronze Parquet partitions (bootstrap + raw live)
        ae_rows = _load_bronze_table(
            conn,
            "bronze_ae_waiting",
            _collect_parquet_files(paths, "ae_waiting"),
            [
                ("snapshot_ts_hkt", "CAST(snapshot_ts_hkt AS TIMESTAMPTZ)"),
                ("ingested_at_hkt", "CAST(ingested_at_hkt AS TIMESTAMPTZ)"),
                ("hospital_code", "hospital_code"),
                ("hospital_name", "hospital_name"),
                ("cluster_code", "cluster_code"),
                ("t3p50_hours", "t3p50_hours"),
                ("t3p95_hours", "t3p95_hours"),
                ("t45p50_hours", "t45p50_hours"),
                ("t45p95_hours", "t45p95_hours"),
                ("raw_wait_label", "raw_wait_label"),
                ("resuscitation_flag", "resuscitation_flag"),
                ("schema_version", "schema_version"),
                ("data_source", "data_source"),
            ],
        )
        _load_bronze_table(
            conn,
            "bronze_hko_weather",
            _collect_parquet_files(paths, "hko_weather"),
            [
                ("snapshot_ts_hkt", "CAST(snapshot_ts_hkt AS TIMESTAMPTZ)"),
                ("ingested_at_hkt", "CAST(ingested_at_hkt AS TIMESTAMPTZ)"),
                ("hospital_code", "hospital_code"),
                ("hko_station", "hko_station"),
                ("temp_c", "temp_c"),
                ("humidity_pct", "humidity_pct"),
                ("rainfall_mm", "rainfall_mm"),
                ("cold_weather_warning", "cold_weather_warning"),
                ("very_hot_warning", "very_hot_warning"),
                ("rainstorm_warning", "rainstorm_warning"),
                ("typhoon_warning", "typhoon_warning"),
                ("active_warnings", "active_warnings"),
                ("data_source", "data_source"),
            ],
        )
        _load_bronze_table(
            conn,
            "bronze_epd_aqhi",
            _collect_parquet_files(paths, "epd_aqhi"),
            [
                ("snapshot_ts_hkt", "CAST(snapshot_ts_hkt AS TIMESTAMPTZ)"),
                ("ingested_at_hkt", "CAST(ingested_at_hkt AS TIMESTAMPTZ)"),
                ("aqhi_station", "aqhi_station"),
                ("station_type", "station_type"),
                ("aqhi_value", "aqhi_value"),
                ("health_risk", "health_risk"),
                ("data_source", "data_source"),
            ],
        )
        _load_bronze_table(
            conn,
            "bronze_chp_flu",
            _collect_parquet_files(paths, "chp_flu"),
            [
                ("week_end_date", "CAST(week_end_date AS DATE)"),
                ("ingested_at_hkt", "CAST(ingested_at_hkt AS TIMESTAMPTZ)"),
                ("ili_gopc_per_1000", "ili_gopc_per_1000"),
                ("ili_gp_per_1000", "ili_gp_per_1000"),
                ("flu_positivity_pct", "flu_positivity_pct"),
                ("flu_activity_tier", "flu_activity_tier"),
                ("data_source", "data_source"),
            ],
        )

        # 3. Silver, Gold, Power BI views
        for rel_sql in SQL_PIPELINE_FILES[1:]:
            sql_text = (paths.sql_dir / rel_sql).read_text(encoding="utf-8")
            conn.execute(sql_text)

        dq_passed = _run_dq_checks(conn)

        silver_rows = int(conn.execute("SELECT COUNT(*) FROM silver_hospital_panel").fetchone()[0])
        gold_rows = int(conn.execute("SELECT COUNT(*) FROM gold_ae_surge_features").fetchone()[0])
        latest_rows = int(
            conn.execute("SELECT COUNT(*) FROM gold_latest_hospital_state").fetchone()[0]
        )

        return WarehouseBuildSummary(
            db_path=str(paths.duckdb_path),
            bronze_ae_rows=ae_rows,
            silver_panel_rows=silver_rows,
            gold_feature_rows=gold_rows,
            latest_hospital_rows=latest_rows,
            dq_checks_passed=dq_passed,
        )
    finally:
        conn.close()


def export_powerbi_star_schema(paths: ProjectPaths) -> dict[str, int]:
    """Export all Power BI Kimball Star Schema views to Parquet and CSV under data/powerbi/."""
    ddb = _require_duckdb()
    paths.ensure_dirs()
    conn = ddb.connect(str(paths.duckdb_path), read_only=True)
    exported: dict[str, int] = {}
    try:
        for view_name in PBI_EXPORT_TABLES:
            pq_out = paths.data_powerbi_dir / f"{view_name}.parquet"
            csv_out = paths.data_powerbi_dir / f"{view_name}.csv"
            conn.execute(f"COPY (SELECT * FROM {view_name}) TO '{pq_out.as_posix()}' (FORMAT PARQUET)")
            conn.execute(
                f"COPY (SELECT * FROM {view_name}) TO '{csv_out.as_posix()}' (HEADER, DELIMITER ',')"
            )
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()[0])
            exported[view_name] = cnt
    finally:
        conn.close()
    return exported


def load_gold_features(paths: ProjectPaths) -> pd.DataFrame:
    """Load the DuckDB Gold feature mart into a pandas DataFrame."""
    ddb = _require_duckdb()
    conn = ddb.connect(str(paths.duckdb_path), read_only=True)
    try:
        return conn.execute("SELECT * FROM gold_ae_surge_features ORDER BY slot_ts_hkt, hospital_code").df()
    finally:
        conn.close()


def load_latest_hospital_state(paths: ProjectPaths) -> pd.DataFrame:
    """Load the latest 18-hospital operational snapshot from DuckDB."""
    ddb = _require_duckdb()
    conn = ddb.connect(str(paths.duckdb_path), read_only=True)
    try:
        return conn.execute("SELECT * FROM gold_latest_hospital_state ORDER BY congestion_rank").df()
    finally:
        conn.close()
