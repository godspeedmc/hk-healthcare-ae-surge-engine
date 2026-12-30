"""Tests for calibrated bootstrap generation, DuckDB SQL layers, DQ checks, and Power BI export."""

from __future__ import annotations

from pathlib import Path

from hk_ae_surge.config import ProjectPaths, load_topology
from hk_ae_surge.ingest.bootstrap import write_bootstrap_parquet
from hk_ae_surge.warehouse.duckdb_runner import (
    PBI_EXPORT_TABLES,
    build_warehouse,
    export_powerbi_star_schema,
    load_gold_features,
    load_latest_hospital_state,
)


def _temp_paths(tmp_path: Path) -> ProjectPaths:
    real = ProjectPaths.from_root()
    return ProjectPaths(
        root=tmp_path,
        config_file=real.config_file,
        sql_dir=real.sql_dir,
        data_raw_dir=tmp_path / "data" / "raw",
        data_bootstrap_dir=tmp_path / "data" / "bootstrap",
        data_warehouse_dir=tmp_path / "data" / "warehouse",
        duckdb_path=tmp_path / "data" / "warehouse" / "test.duckdb",
        data_powerbi_dir=tmp_path / "data" / "powerbi",
        models_dir=tmp_path / "models" / "artifacts",
        docs_dir=tmp_path / "docs",
        docs_data_dir=tmp_path / "docs" / "data",
    )


def test_bootstrap_and_duckdb_warehouse_lineage(tmp_path: Path) -> None:
    topology = load_topology()
    paths = _temp_paths(tmp_path)

    written = write_bootstrap_parquet(topology=topology, paths=paths, days=20, seed=7)
    assert set(written.keys()) == {"ae_waiting", "hko_weather", "epd_aqhi", "chp_flu"}

    summary = build_warehouse(topology=topology, paths=paths)
    assert summary.latest_hospital_rows == 18
    assert summary.gold_feature_rows == summary.silver_panel_rows
    assert len(summary.dq_checks_passed) == 5

    gold = load_gold_features(paths)
    assert not gold.empty
    assert gold["baseline_wait_ratio"].notna().all()
    assert ((gold["cluster_spillover_index"] >= 0.0) & (gold["cluster_spillover_index"] <= 1.0)).all()
    assert (gold["temp_drop_24h"] >= 0.0).all()
    assert gold["aqhi_max_24h"].ge(gold["aqhi_effective"]).all()

    latest = load_latest_hospital_state(paths)
    assert len(latest) == 18
    assert set(latest["cluster_code"]) == {c.cluster_code for c in topology.clusters}

    pbi_counts = export_powerbi_star_schema(paths)
    assert set(pbi_counts.keys()) == set(PBI_EXPORT_TABLES)
    for tbl in PBI_EXPORT_TABLES:
        assert (paths.data_powerbi_dir / f"{tbl}.parquet").exists()
        assert (paths.data_powerbi_dir / f"{tbl}.csv").exists()
        assert pbi_counts[tbl] > 0
