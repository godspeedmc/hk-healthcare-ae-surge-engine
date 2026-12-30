"""Tests for dual-head LightGBM/XGBoost training, TreeSHAP attribution, and Actuarial What-If Simulator."""

from __future__ import annotations

from pathlib import Path

from hk_ae_surge.config import ProjectPaths, load_topology
from hk_ae_surge.ingest.bootstrap import write_bootstrap_parquet
from hk_ae_surge.ml.actuarial import ActuarialParams, ScenarioSpec, simulate_what_if_scenario
from hk_ae_surge.ml.explain import compute_shap_insights
from hk_ae_surge.ml.features import chronological_train_test_split
from hk_ae_surge.ml.train import load_model_bundle, train_surge_models
from hk_ae_surge.warehouse.duckdb_runner import (
    build_warehouse,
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
        duckdb_path=tmp_path / "data" / "warehouse" / "ml_test.duckdb",
        data_powerbi_dir=tmp_path / "data" / "powerbi",
        models_dir=tmp_path / "models" / "artifacts",
        docs_dir=tmp_path / "docs",
        docs_data_dir=tmp_path / "docs" / "data",
    )


def test_ml_shap_and_monotonic_actuarial_simulator(tmp_path: Path) -> None:
    topology = load_topology()
    paths = _temp_paths(tmp_path)

    write_bootstrap_parquet(topology=topology, paths=paths, days=30, seed=42)
    build_warehouse(topology=topology, paths=paths)
    gold_df = load_gold_features(paths)
    latest_df = load_latest_hospital_state(paths)

    # Leakage guard: max train timestamp strictly precedes min test timestamp by embargo gap
    tr_mask, te_mask = chronological_train_test_split(gold_df, holdout_fraction=0.2, embargo_steps=48)
    assert gold_df.loc[tr_mask, "slot_ts_hkt"].max() < gold_df.loc[te_mask, "slot_ts_hkt"].min()

    train_summary = train_surge_models(gold_df=gold_df, paths=paths, n_cv_splits=3, fast_mode=True)
    assert len(train_summary.best_models) == 6
    assert (paths.models_dir / "surge_models.joblib").exists()
    assert (paths.models_dir / "benchmark_metrics.json").exists()

    # Best +6h wait regressor must beat naive baseline MAE
    lgb_mae = train_summary.regression_benchmarks["target_wait_6h"]["lightgbm"]["mae"]
    naive_mae = train_summary.regression_benchmarks["target_wait_6h"]["naive_baseline"]["mae"]
    assert lgb_mae < naive_mae

    bundle = load_model_bundle(paths.models_dir)
    shap_res = compute_shap_insights(bundle=bundle, gold_df=gold_df, models_dir=paths.models_dir, sample_size=300)
    assert len(shap_res["top_features"]) > 5
    assert len(shap_res["cluster_environmental_drivers"]) == 7

    # Severe Cold Surge + High AQHI + Peak Flu must strictly elevate wait & claims vs mild regime
    mild = simulate_what_if_scenario(
        latest_df=latest_df,
        bundle=bundle,
        topology=topology,
        scenario=ScenarioSpec(temp_drop_24h_c=0.0, cold_weather_warning=False, aqhi_level=3, flu_positivity_pct=5.0),
        actuarial_params=ActuarialParams(insured_portfolio_lives=100_000),
    )
    severe = simulate_what_if_scenario(
        latest_df=latest_df,
        bundle=bundle,
        topology=topology,
        scenario=ScenarioSpec(
            temp_drop_24h_c=9.0,
            cold_weather_warning=True,
            aqhi_level=9,
            flu_positivity_pct=20.0,
            upstream_hub_shock="QEH",
        ),
        actuarial_params=ActuarialParams(insured_portfolio_lives=100_000),
    )

    assert severe["summary"]["scenario_avg_wait_6h"] > mild["summary"]["scenario_avg_wait_6h"]
    assert severe["summary"]["scenario_diversion_score"] > mild["summary"]["scenario_diversion_score"]
    assert severe["summary"]["scenario_daily_claims_hkd"] > mild["summary"]["scenario_daily_claims_hkd"]
    assert severe["summary"]["scenario_telemed_savings_hkd"] > 0.0
