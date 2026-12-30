"""Click CLI entrypoint for the Hong Kong Public Healthcare & A&E Surge Prediction Engine."""

from __future__ import annotations

import json

import click

from hk_ae_surge.config import ProjectPaths, load_topology
from hk_ae_surge.ingest.bootstrap import write_bootstrap_parquet
from hk_ae_surge.ingest.runner import run_live_ingestion
from hk_ae_surge.ml.actuarial import ActuarialParams, ScenarioSpec, simulate_what_if_scenario
from hk_ae_surge.ml.explain import compute_shap_insights
from hk_ae_surge.ml.train import load_model_bundle, train_surge_models
from hk_ae_surge.warehouse.duckdb_runner import (
    build_warehouse,
    export_powerbi_star_schema,
    load_gold_features,
    load_latest_hospital_state,
)
from hk_ae_surge.warehouse.pages_export import export_pages_json


@click.group()
def cli() -> None:
    """Hong Kong Public Healthcare & A&E Surge Prediction Engine CLI."""


@cli.command("bootstrap")
@click.option("--days", default=60, show_default=True, type=int, help="Calibrated bootstrap history days.")
@click.option("--seed", default=42, show_default=True, type=int, help="Random seed.")
def bootstrap_cmd(days: int, seed: int) -> None:
    """Generate physically calibrated 30-min historical bootstrap Parquet files."""
    topology = load_topology()
    paths = ProjectPaths.from_root()
    written = write_bootstrap_parquet(topology=topology, paths=paths, days=days, seed=seed)
    click.echo(json.dumps({k: str(v) for k, v in written.items()}, indent=2))


@cli.command("ingest")
@click.option(
    "--source",
    default="all",
    show_default=True,
    type=click.Choice(["all", "ha", "hko", "aqhi", "chp"]),
    help="Live Hong Kong open-data source to poll.",
)
def ingest_cmd(source: str) -> None:
    """Poll live HA A&E, HKO Weather, EPD AQHI, and CHP Flu Express feeds."""
    topology = load_topology()
    paths = ProjectPaths.from_root()
    results = run_live_ingestion(topology=topology, paths=paths, source=source)
    click.echo(json.dumps(results, indent=2))


@cli.command("transform")
def transform_cmd() -> None:
    """Execute Bronze -> Silver -> Gold -> Power BI DuckDB SQL warehouse pipeline."""
    topology = load_topology()
    paths = ProjectPaths.from_root()
    summary = build_warehouse(topology=topology, paths=paths)
    click.echo(json.dumps(summary.__dict__, indent=2))


@cli.command("train")
@click.option("--cv-splits", default=5, show_default=True, type=int, help="TimeSeriesSplit CV folds.")
@click.option("--fast", is_flag=True, help="Use smaller tree ensembles for quick iteration.")
def train_cmd(cv_splits: int, fast: bool) -> None:
    """Train dual-head LightGBM vs XGBoost models and compute TreeSHAP environmental insights."""
    paths = ProjectPaths.from_root()
    gold_df = load_gold_features(paths)
    summary = train_surge_models(gold_df=gold_df, paths=paths, n_cv_splits=cv_splits, fast_mode=fast)
    bundle = load_model_bundle(paths.models_dir)
    shap_res = compute_shap_insights(bundle=bundle, gold_df=gold_df, models_dir=paths.models_dir)
    click.echo(
        json.dumps(
            {
                "n_train_rows": summary.n_train_rows,
                "n_holdout_rows": summary.n_holdout_rows,
                "best_models": summary.best_models,
                "top_shap_groups": shap_res["group_attribution"][:5],
            },
            indent=2,
        )
    )


@cli.command("export-pbi")
def export_pbi_cmd() -> None:
    """Export Power BI Kimball Star Schema Parquet & CSV files to data/powerbi/."""
    paths = ProjectPaths.from_root()
    counts = export_powerbi_star_schema(paths)
    click.echo(json.dumps(counts, indent=2))


@cli.command("export-pages")
def export_pages_cmd() -> None:
    """Export docs/data/latest.json for GitHub Pages and Generative UI dashboard."""
    topology = load_topology()
    paths = ProjectPaths.from_root()
    out = export_pages_json(topology=topology, paths=paths)
    click.echo(f"Exported static dashboard payload to {out}")


@cli.command("simulate")
@click.option("--temp-drop", default=8.0, show_default=True, type=float, help="24h temperature drop (°C).")
@click.option("--cold-warning/--no-cold-warning", default=True, show_default=True)
@click.option("--aqhi", default=8, show_default=True, type=int, help="EPD AQHI level (1-11).")
@click.option("--flu-pos", default=18.0, show_default=True, type=float, help="CHP flu positivity (%).")
@click.option("--lives", default=100000, show_default=True, type=int, help="Insured portfolio lives.")
@click.option("--hub-shock", default=None, type=str, help="Optional upstream hospital code shock (e.g. QEH).")
def simulate_cmd(
    temp_drop: float,
    cold_warning: bool,
    aqhi: int,
    flu_pos: float,
    lives: int,
    hub_shock: str | None,
) -> None:
    """Run an actuarial & operational What-If surge simulation from the CLI."""
    topology = load_topology()
    paths = ProjectPaths.from_root()
    latest_df = load_latest_hospital_state(paths)
    bundle = load_model_bundle(paths.models_dir)
    params = ActuarialParams.from_defaults(topology.actuarial_defaults)
    params.insured_portfolio_lives = lives
    scenario = ScenarioSpec(
        temp_drop_24h_c=temp_drop,
        cold_weather_warning=cold_warning,
        aqhi_level=aqhi,
        flu_positivity_pct=flu_pos,
        upstream_hub_shock=hub_shock,
    )
    res = simulate_what_if_scenario(
        latest_df=latest_df,
        bundle=bundle,
        topology=topology,
        scenario=scenario,
        actuarial_params=params,
    )
    click.echo(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    cli()
