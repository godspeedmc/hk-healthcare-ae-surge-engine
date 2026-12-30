"""Tests for GitHub Pages static JSON export schema integrity."""

from __future__ import annotations

import json
from pathlib import Path

from hk_ae_surge.config import ProjectPaths, load_topology
from hk_ae_surge.ingest.bootstrap import write_bootstrap_parquet
from hk_ae_surge.ml.explain import compute_shap_insights
from hk_ae_surge.ml.train import load_model_bundle, train_surge_models
from hk_ae_surge.warehouse.duckdb_runner import build_warehouse, load_gold_features
from hk_ae_surge.warehouse.pages_export import export_pages_json


def test_pages_export_json_schema(tmp_path: Path) -> None:
    topology = load_topology()
    real = ProjectPaths.from_root()
    paths = ProjectPaths(
        root=tmp_path,
        config_file=real.config_file,
        sql_dir=real.sql_dir,
        data_raw_dir=tmp_path / "data" / "raw",
        data_bootstrap_dir=tmp_path / "data" / "bootstrap",
        data_warehouse_dir=tmp_path / "data" / "warehouse",
        duckdb_path=tmp_path / "data" / "warehouse" / "pages.duckdb",
        data_powerbi_dir=tmp_path / "data" / "powerbi",
        models_dir=tmp_path / "models" / "artifacts",
        docs_dir=tmp_path / "docs",
        docs_data_dir=tmp_path / "docs" / "data",
    )

    write_bootstrap_parquet(topology=topology, paths=paths, days=20, seed=11)
    build_warehouse(topology=topology, paths=paths)
    gold_df = load_gold_features(paths)
    train_surge_models(gold_df=gold_df, paths=paths, n_cv_splits=2, fast_mode=True)
    bundle = load_model_bundle(paths.models_dir)
    compute_shap_insights(bundle=bundle, gold_df=gold_df, models_dir=paths.models_dir, sample_size=200)

    out_path = export_pages_json(topology=topology, paths=paths)
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))

    assert data["kpis"]["hospitals_monitored"] == 18
    assert data["kpis"]["clusters_monitored"] == 7
    assert len(data["hospitals"]) == 18
    assert len(data["clusters"]) == 7
    assert len(data["spillover_edges"]) == len(topology.spillover_edges)
    assert "classification_benchmarks" in data["ml_benchmarks"]
    assert "top_features" in data["shap_insights"]
