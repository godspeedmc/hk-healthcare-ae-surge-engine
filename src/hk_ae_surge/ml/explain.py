"""TreeSHAP global, cluster-level, and environmental-trigger explainability engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from hk_ae_surge.ml.features import FEATURE_GROUPS, prepare_feature_frame


def _extract_shap_matrix(explainer: shap.TreeExplainer, X: np.ndarray) -> tuple[np.ndarray, float]:
    raw_vals = explainer.shap_values(X)
    if isinstance(raw_vals, list):
        shap_mat = np.asarray(raw_vals[-1], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        shap_mat = arr[:, :, -1] if arr.ndim == 3 else arr

    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, np.ndarray)):
        base_val = float(np.asarray(exp_val).ravel()[-1])
    else:
        base_val = float(exp_val)
    return shap_mat, base_val


def compute_shap_insights(
    bundle: dict[str, Any],
    gold_df: pd.DataFrame,
    models_dir: Path,
    target_key: str = "target_wait_6h",
    sample_size: int = 1200,
) -> dict[str, Any]:
    """Compute TreeSHAP global feature importances, group rollups, and cluster waterfalls."""
    model = bundle["models"][target_key]
    feature_cols: list[str] = bundle["feature_cols"]

    valid = gold_df.dropna(subset=[target_key]).copy()
    encoded = prepare_feature_frame(
        valid,
        hospital_vocab=bundle["hospital_vocab"],
        cluster_vocab=bundle["cluster_vocab"],
    )
    df = encoded.df
    if len(df) > sample_size:
        # Take stratified chronological tail + high-stress episodes so cold/AQHI surges are well represented
        tail_n = sample_size // 2
        stress_n = sample_size - tail_n
        tail_df = df.tail(tail_n)
        stress_df = df.nlargest(stress_n, "cold_aqhi_elderly_risk")
        eval_df = pd.concat([tail_df, stress_df]).drop_duplicates().head(sample_size).reset_index(drop=True)
    else:
        eval_df = df.reset_index(drop=True)

    X_eval = eval_df[feature_cols].to_numpy(dtype=float)
    explainer = shap.TreeExplainer(model)
    shap_mat, base_val = _extract_shap_matrix(explainer, X_eval)

    # 1. Global mean |SHAP| per feature (hours impact on +6h wait forecast)
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    mean_signed = np.mean(shap_mat, axis=0)
    global_features: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_cols):
        global_features.append(
            {
                "feature": feat,
                "group": FEATURE_GROUPS.get(feat, "Other"),
                "mean_abs_shap_hours": round(float(mean_abs[idx]), 4),
                "mean_signed_shap_hours": round(float(mean_signed[idx]), 4),
            }
        )
    global_features.sort(key=lambda r: float(r["mean_abs_shap_hours"]), reverse=True)

    # 2. Feature-Group Contribution Rollup
    group_totals: dict[str, float] = {}
    for row in global_features:
        grp = str(row["group"])
        group_totals[grp] = group_totals.get(grp, 0.0) + float(row["mean_abs_shap_hours"])
    total_abs = sum(group_totals.values()) or 1.0
    group_summary_raw: list[dict[str, Any]] = [
        {
            "group": grp,
            "mean_abs_shap_hours": round(val, 4),
            "share_pct": round(100.0 * val / total_abs, 2),
        }
        for grp, val in group_totals.items()
    ]
    group_summary = sorted(
        group_summary_raw,
        key=lambda r: float(r["mean_abs_shap_hours"]),
        reverse=True,
    )

    # 3. Cluster-Level Environmental Trigger Attribution (Cold + AQHI + Flu + Spillover)
    env_groups = {
        "Weather & Thermal Shock",
        "Air Quality (AQHI)",
        "Flu Surveillance (CHP)",
        "Cluster Spillover",
        "Clinical Acuity (Triage III)",
    }
    cluster_drivers: dict[str, dict[str, float]] = {}
    for cluster_code, grp_idx in eval_df.groupby("cluster_code").groups.items():
        idx_arr = np.asarray(list(grp_idx), dtype=int)
        sub_shap = shap_mat[idx_arr]
        bucket: dict[str, float] = {g: 0.0 for g in env_groups}
        for col_i, feat in enumerate(feature_cols):
            grp_name = FEATURE_GROUPS.get(feat, "Other")
            if grp_name in bucket:
                bucket[grp_name] += float(np.mean(np.abs(sub_shap[:, col_i])))
        cluster_drivers[str(cluster_code)] = {k: round(v, 4) for k, v in bucket.items()}

    # 4. Illustrative High-Stress Clinical Waterfall (Cold Drop + High AQHI episode in KEC / highest risk)
    kec_candidates = eval_df[eval_df["cluster_code"] == "KEC"]
    if not kec_candidates.empty:
        rel_argmax = int(np.argmax(kec_candidates["cold_aqhi_elderly_risk"].to_numpy(dtype=float)))
        peak_pos = int(kec_candidates.index[rel_argmax])
    else:
        peak_pos = int(np.argmax(eval_df["t45p95_hours"].to_numpy(dtype=float)))

    peak_row = eval_df.iloc[peak_pos]
    peak_shap = shap_mat[peak_pos]
    top_idx = np.argsort(np.abs(peak_shap))[::-1][:10]
    waterfall_steps = [
        {
            "feature": feature_cols[i],
            "group": FEATURE_GROUPS.get(feature_cols[i], "Other"),
            "feature_value": round(float(X_eval[peak_pos, i]), 3),
            "shap_hours": round(float(peak_shap[i]), 4),
        }
        for i in top_idx
    ]

    pred_peak = float(base_val + np.sum(peak_shap))
    insights = {
        "target": target_key,
        "base_value_hours": round(base_val, 4),
        "sample_size": int(len(eval_df)),
        "top_features": global_features[:18],
        "group_attribution": group_summary,
        "cluster_environmental_drivers": cluster_drivers,
        "stress_episode_waterfall": {
            "hospital_code": str(peak_row["hospital_code"]),
            "hospital_name": str(peak_row["hospital_name"]),
            "cluster_code": str(peak_row["cluster_code"]),
            "slot_ts_hkt": str(peak_row["slot_ts_hkt"]),
            "temp_c": round(float(peak_row["temp_c"]), 1),
            "temp_drop_24h": round(float(peak_row["temp_drop_24h"]), 1),
            "aqhi_max_12h": int(peak_row["aqhi_max_12h"]),
            "flu_positivity_pct": round(float(peak_row["flu_positivity_pct"]), 1),
            "base_value_hours": round(base_val, 3),
            "predicted_wait_6h": round(pred_peak, 2),
            "steps": waterfall_steps,
        },
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "shap_insights.json").write_text(json.dumps(insights, indent=2), encoding="utf-8")
    return insights
