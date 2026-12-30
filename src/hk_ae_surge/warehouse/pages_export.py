"""Export latest warehouse, ML, TreeSHAP, and actuarial metrics to docs/data/latest.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hk_ae_surge.config import HKT, ProjectPaths, TopologyConfig
from hk_ae_surge.ml.actuarial import ActuarialParams, compute_diversion_and_claims
from hk_ae_surge.ml.train import load_model_bundle, predict_horizon_bundle
from hk_ae_surge.warehouse.duckdb_runner import load_gold_features, load_latest_hospital_state


def export_pages_json(
    topology: TopologyConfig,
    paths: ProjectPaths,
) -> Path:
    """Build docs/data/latest.json powering GitHub Pages and Generative UI monitors."""
    paths.ensure_dirs()
    latest_df = load_latest_hospital_state(paths)
    gold_df = load_gold_features(paths)

    model_file = paths.models_dir / "surge_models.joblib"
    if model_file.exists():
        bundle = load_model_bundle(paths.models_dir)
        scored = predict_horizon_bundle(bundle, latest_df)
    else:
        scored = latest_df.copy()
        scored["pred_wait_6h"] = scored["t45p95_hours"]
        scored["pred_wait_24h"] = scored["rolling_14d_median_wait_h"]
        scored["prob_surge_3h_6h"] = (scored["t45p95_hours"] >= 3.0).astype(float)
        scored["prob_surge_6h_6h"] = (scored["t45p95_hours"] >= 6.0).astype(float)
        scored["prob_surge_3h_24h"] = (scored["rolling_14d_median_wait_h"] >= 3.0).astype(float)
        scored["prob_surge_6h_24h"] = (scored["rolling_14d_median_wait_h"] >= 6.0).astype(float)

    actuarial_df = compute_diversion_and_claims(
        scored,
        topology=topology,
        params=ActuarialParams.from_defaults(topology.actuarial_defaults),
    )

    metrics_path = paths.models_dir / "benchmark_metrics.json"
    benchmarks: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    shap_path = paths.models_dir / "shap_insights.json"
    shap_insights: dict[str, Any] = (
        json.loads(shap_path.read_text(encoding="utf-8")) if shap_path.exists() else {}
    )

    # Recent 7-day citywide hourly trend for timeline chart
    recent_cut = pd.to_datetime(gold_df["slot_ts_hkt"]).max() - pd.Timedelta(days=7)
    recent = gold_df[pd.to_datetime(gold_df["slot_ts_hkt"]) >= recent_cut].copy()
    recent["hour_iso"] = pd.to_datetime(recent["local_ts_hkt"]).dt.strftime("%Y-%m-%d %H:00")
    trend_df = (
        recent.groupby("hour_iso", as_index=False)
        .agg(
            avg_wait_h=("t45p95_hours", "mean"),
            max_wait_h=("t45p95_hours", "max"),
            avg_temp_c=("temp_c", "mean"),
            max_aqhi=("aqhi_effective", "max"),
            flu_pos_pct=("flu_positivity_pct", "mean"),
            cold_warn=("cold_weather_warning", "max"),
            share_over_3h=("t45p95_hours", lambda s: float((s >= 3.0).mean())),
        )
        .tail(168)
    )

    hospitals_payload = []
    for _, row in actuarial_df.sort_values("pred_wait_6h", ascending=False).iterrows():
        hospitals_payload.append(
            {
                "hospital_code": str(row["hospital_code"]),
                "hospital_name": str(row["hospital_name"]),
                "short_name": str(row["short_name"]),
                "cluster_code": str(row["cluster_code"]),
                "district": str(row["district"]),
                "region": str(row["region"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "acute_bed_tier": str(row["acute_bed_tier"]),
                "elderly_share_pct": float(row["elderly_share_pct"]),
                "private_diversion_elasticity": float(row["private_diversion_elasticity"]),
                "current_wait_t45p95_h": round(float(row["t45p95_hours"]), 2),
                "current_wait_t45p50_h": round(float(row["t45p50_hours"]), 2),
                "current_wait_t3p95_h": round(float(row["t3p95_hours"]), 2),
                "rolling_14d_median_h": round(float(row["rolling_14d_median_wait_h"]), 2),
                "baseline_wait_ratio": round(float(row["baseline_wait_ratio"]), 2),
                "cluster_spillover_index": round(float(row["cluster_spillover_index"]), 3),
                "temp_c": round(float(row["temp_c"]), 1),
                "temp_drop_24h": round(float(row["temp_drop_24h"]), 1),
                "aqhi_effective": int(row["aqhi_effective"]),
                "flu_positivity_pct": round(float(row["flu_positivity_pct"]), 1),
                "cold_weather_warning": int(row["cold_weather_warning"]),
                "very_hot_warning": int(row["very_hot_warning"]),
                "resuscitation_flag": bool(row["resuscitation_flag"]),
                "pred_wait_6h": round(float(row["pred_wait_6h"]), 2),
                "pred_wait_24h": round(float(row["pred_wait_24h"]), 2),
                "prob_surge_3h_6h": round(float(row["prob_surge_3h_6h"]), 3),
                "prob_surge_6h_6h": round(float(row["prob_surge_6h_6h"]), 3),
                "prob_surge_3h_24h": round(float(row["prob_surge_3h_24h"]), 3),
                "prob_surge_6h_24h": round(float(row["prob_surge_6h_24h"]), 3),
                "diversion_risk_score": round(float(row["diversion_risk_score"]), 1),
                "diversion_tier": str(row["diversion_tier"]),
                "diversion_uplift_pct": round(float(row["diversion_uplift_pct"]), 2),
                "incremental_daily_claims": round(float(row["incremental_daily_claims"]), 2),
                "gross_daily_claims_uplift_hkd": round(float(row["gross_daily_claims_uplift_hkd"]), 2),
                "telemed_deflection_savings_hkd": round(float(row["telemed_deflection_savings_hkd"]), 2),
                "net_daily_claims_uplift_hkd": round(float(row["net_daily_claims_uplift_hkd"]), 2),
                "data_source": str(row["data_source"]),
            }
        )

    cluster_summary = []
    for c_cfg in topology.clusters:
        sub = actuarial_df[actuarial_df["cluster_code"] == c_cfg.cluster_code]
        if sub.empty:
            continue
        cluster_summary.append(
            {
                "cluster_code": c_cfg.cluster_code,
                "cluster_name": c_cfg.cluster_name,
                "region": c_cfg.region,
                "insured_member_share": c_cfg.insured_member_share,
                "hospital_count": int(len(sub)),
                "avg_current_wait_h": round(float(sub["t45p95_hours"].mean()), 2),
                "avg_pred_wait_6h": round(float(sub["pred_wait_6h"].mean()), 2),
                "avg_pred_wait_24h": round(float(sub["pred_wait_24h"].mean()), 2),
                "avg_diversion_score": round(float(sub["diversion_risk_score"].mean()), 1),
                "gross_daily_claims_uplift_hkd": round(float(sub["gross_daily_claims_uplift_hkd"].sum()), 2),
                "telemed_savings_hkd": round(float(sub["telemed_deflection_savings_hkd"].sum()), 2),
            }
        )

    payload = {
        "generated_at_hkt": datetime.now(HKT).isoformat(),
        "latest_snapshot_hkt": str(actuarial_df["local_ts_hkt"].max()),
        "data_sources_present": sorted(gold_df["data_source"].astype(str).unique().tolist()),
        "kpis": {
            "hospitals_monitored": len(hospitals_payload),
            "clusters_monitored": len(cluster_summary),
            "citywide_avg_wait_h": round(float(actuarial_df["t45p95_hours"].mean()), 2),
            "citywide_pred_wait_6h": round(float(actuarial_df["pred_wait_6h"].mean()), 2),
            "citywide_pred_wait_24h": round(float(actuarial_df["pred_wait_24h"].mean()), 2),
            "hospitals_over_3h_now": int((actuarial_df["t45p95_hours"] >= 3.0).sum()),
            "hospitals_over_6h_now": int((actuarial_df["t45p95_hours"] >= 6.0).sum()),
            "hospitals_over_3h_pred_6h": int((actuarial_df["pred_wait_6h"] >= 3.0).sum()),
            "hospitals_over_6h_pred_6h": int((actuarial_df["pred_wait_6h"] >= 6.0).sum()),
            "avg_diversion_risk_score": round(float(actuarial_df["diversion_risk_score"].mean()), 1),
            "gross_daily_claims_uplift_hkd": round(float(actuarial_df["gross_daily_claims_uplift_hkd"].sum()), 2),
            "telemed_deflection_savings_hkd": round(float(actuarial_df["telemed_deflection_savings_hkd"].sum()), 2),
            "net_daily_claims_uplift_hkd": round(float(actuarial_df["net_daily_claims_uplift_hkd"].sum()), 2),
            "avg_temp_c": round(float(actuarial_df["temp_c"].mean()), 1),
            "max_temp_drop_24h": round(float(actuarial_df["temp_drop_24h"].max()), 1),
            "max_aqhi": int(actuarial_df["aqhi_effective"].max()),
            "flu_positivity_pct": round(float(actuarial_df["flu_positivity_pct"].mean()), 1),
            "cold_warning_active": bool(actuarial_df["cold_weather_warning"].max() > 0),
            "hot_warning_active": bool(actuarial_df["very_hot_warning"].max() > 0),
        },
        "actuarial_defaults": topology.actuarial_defaults.model_dump(),
        "clusters": cluster_summary,
        "hospitals": hospitals_payload,
        "spillover_edges": [e.model_dump() for e in topology.spillover_edges],
        "recent_7d_trend": [
            {
                "hour": str(r["hour_iso"]),
                "avg_wait_h": round(float(r["avg_wait_h"]), 2),
                "max_wait_h": round(float(r["max_wait_h"]), 2),
                "avg_temp_c": round(float(r["avg_temp_c"]), 1),
                "max_aqhi": int(r["max_aqhi"]),
                "flu_pos_pct": round(float(r["flu_pos_pct"]), 1),
                "cold_warn": int(r["cold_warn"]),
                "share_over_3h": round(float(r["share_over_3h"]), 3),
            }
            for _, r in trend_df.iterrows()
        ],
        "ml_benchmarks": benchmarks,
        "shap_insights": shap_insights,
    }

    out_path = paths.docs_data_dir / "latest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
