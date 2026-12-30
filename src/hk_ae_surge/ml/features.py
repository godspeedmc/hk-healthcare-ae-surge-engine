"""Feature matrix assembly, categorical encoding, and leakage-free chronological splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = (
    # Operational & Clinical Acuity
    "hour_hkt",
    "day_of_week",
    "is_weekend",
    "is_monday",
    "baseline_wait_hours",
    "elderly_share_pct",
    "private_diversion_elasticity",
    "t3p50_hours",
    "t3p95_hours",
    "t45p50_hours",
    "t45p95_hours",
    "t3_to_t45_ratio",
    "t45_tail_spread_hours",
    "resuscitation_flag_int",
    # Historical Baseline Ratio & Momentum
    "rolling_14d_median_wait_h",
    "baseline_wait_ratio",
    "hospital_wait_pct_rank",
    "wait_lag_30m",
    "wait_lag_1h",
    "wait_lag_2h",
    "wait_lag_6h",
    "wait_lag_24h",
    "wait_velocity_2h",
    "wait_velocity_6h",
    "wait_rolling_mean_6h",
    # Cross-Hospital Cluster Spillover
    "cluster_spillover_index",
    "neighbor_weighted_wait_lag1_2h",
    "neighbor_max_wait_lag1_2h",
    "adjacent_bottleneck_count",
    "cluster_avg_wait_h",
    "cluster_max_wait_h",
    "cluster_share_over_3h",
    "cluster_share_over_6h",
    # Weather & Thermal Stress
    "temp_c",
    "humidity_pct",
    "rainfall_mm",
    "cold_weather_warning",
    "very_hot_warning",
    "rainstorm_warning",
    "temp_drop_6h",
    "temp_drop_12h",
    "temp_drop_24h",
    "cold_warning_hours_24h",
    # Air Quality (AQHI) & Flu Surveillance
    "aqhi_effective",
    "aqhi_max_6h",
    "aqhi_max_12h",
    "aqhi_max_24h",
    "ili_gopc_per_1000",
    "ili_gp_per_1000",
    "flu_positivity_pct",
    # Compound Actuarial/Clinical Risk Interactions
    "cold_aqhi_elderly_risk",
    "flu_cold_elderly_index",
    # Encoded Identifiers
    "hospital_idx",
    "cluster_idx",
)

FEATURE_GROUPS: dict[str, str] = {
    "hour_hkt": "Calendar & Diurnal",
    "day_of_week": "Calendar & Diurnal",
    "is_weekend": "Calendar & Diurnal",
    "is_monday": "Calendar & Diurnal",
    "baseline_wait_hours": "Operational Backlog",
    "elderly_share_pct": "Demographics",
    "private_diversion_elasticity": "Demographics",
    "t3p50_hours": "Clinical Acuity (Triage III)",
    "t3p95_hours": "Clinical Acuity (Triage III)",
    "t45p50_hours": "Operational Backlog",
    "t45p95_hours": "Operational Backlog",
    "t3_to_t45_ratio": "Clinical Acuity (Triage III)",
    "t45_tail_spread_hours": "Operational Backlog",
    "resuscitation_flag_int": "Clinical Acuity (Triage III)",
    "rolling_14d_median_wait_h": "Operational Backlog",
    "baseline_wait_ratio": "Operational Backlog",
    "hospital_wait_pct_rank": "Operational Backlog",
    "wait_lag_30m": "Operational Backlog",
    "wait_lag_1h": "Operational Backlog",
    "wait_lag_2h": "Operational Backlog",
    "wait_lag_6h": "Operational Backlog",
    "wait_lag_24h": "Operational Backlog",
    "wait_velocity_2h": "Operational Backlog",
    "wait_velocity_6h": "Operational Backlog",
    "wait_rolling_mean_6h": "Operational Backlog",
    "cluster_spillover_index": "Cluster Spillover",
    "neighbor_weighted_wait_lag1_2h": "Cluster Spillover",
    "neighbor_max_wait_lag1_2h": "Cluster Spillover",
    "adjacent_bottleneck_count": "Cluster Spillover",
    "cluster_avg_wait_h": "Cluster Spillover",
    "cluster_max_wait_h": "Cluster Spillover",
    "cluster_share_over_3h": "Cluster Spillover",
    "cluster_share_over_6h": "Cluster Spillover",
    "temp_c": "Weather & Thermal Shock",
    "humidity_pct": "Weather & Thermal Shock",
    "rainfall_mm": "Weather & Thermal Shock",
    "cold_weather_warning": "Weather & Thermal Shock",
    "very_hot_warning": "Weather & Thermal Shock",
    "rainstorm_warning": "Weather & Thermal Shock",
    "temp_drop_6h": "Weather & Thermal Shock",
    "temp_drop_12h": "Weather & Thermal Shock",
    "temp_drop_24h": "Weather & Thermal Shock",
    "cold_warning_hours_24h": "Weather & Thermal Shock",
    "aqhi_effective": "Air Quality (AQHI)",
    "aqhi_max_6h": "Air Quality (AQHI)",
    "aqhi_max_12h": "Air Quality (AQHI)",
    "aqhi_max_24h": "Air Quality (AQHI)",
    "ili_gopc_per_1000": "Flu Surveillance (CHP)",
    "ili_gp_per_1000": "Flu Surveillance (CHP)",
    "flu_positivity_pct": "Flu Surveillance (CHP)",
    "cold_aqhi_elderly_risk": "Weather & Thermal Shock",
    "flu_cold_elderly_index": "Flu Surveillance (CHP)",
    "hospital_idx": "Hospital Identity",
    "cluster_idx": "Hospital Identity",
}

CLASSIFICATION_TARGETS: tuple[str, ...] = (
    "target_surge_3h_6h",
    "target_surge_6h_6h",
    "target_surge_3h_24h",
    "target_surge_6h_24h",
)

REGRESSION_TARGETS: tuple[str, ...] = (
    "target_wait_6h",
    "target_wait_24h",
)


@dataclass
class EncodedDataset:
    df: pd.DataFrame
    feature_cols: list[str]
    hospital_vocab: dict[str, int]
    cluster_vocab: dict[str, int]


def prepare_feature_frame(
    gold_df: pd.DataFrame,
    hospital_vocab: dict[str, int] | None = None,
    cluster_vocab: dict[str, int] | None = None,
) -> EncodedDataset:
    """Encode identifiers and guarantee deterministic numeric feature matrix."""
    df = gold_df.copy()
    if "slot_ts_hkt" in df.columns:
        df = df.sort_values(["slot_ts_hkt", "hospital_code"]).reset_index(drop=True)

    h_vocab = hospital_vocab or {
        code: idx for idx, code in enumerate(sorted(df["hospital_code"].astype(str).unique()))
    }
    c_vocab = cluster_vocab or {
        code: idx for idx, code in enumerate(sorted(df["cluster_code"].astype(str).unique()))
    }

    df["hospital_idx"] = df["hospital_code"].astype(str).map(h_vocab).fillna(-1).astype(int)
    df["cluster_idx"] = df["cluster_code"].astype(str).map(c_vocab).fillna(-1).astype(int)
    df["resuscitation_flag_int"] = df["resuscitation_flag"].astype(int)

    feature_cols = list(NUMERIC_FEATURES)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    return EncodedDataset(
        df=df,
        feature_cols=feature_cols,
        hospital_vocab=h_vocab,
        cluster_vocab=c_vocab,
    )


def chronological_train_test_split(
    df: pd.DataFrame,
    holdout_fraction: float = 0.20,
    embargo_steps: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological split by unique timestamps with an explicit 24h embargo gap to prevent leakage."""
    unique_ts = np.sort(df["slot_ts_hkt"].unique())
    n_ts = len(unique_ts)
    split_pos = max(1, int(n_ts * (1.0 - holdout_fraction)))
    train_end_pos = max(1, split_pos - embargo_steps)

    train_cutoff = unique_ts[train_end_pos - 1]
    test_start = unique_ts[min(split_pos, n_ts - 1)]

    train_mask = (df["slot_ts_hkt"] <= train_cutoff).to_numpy()
    test_mask = (df["slot_ts_hkt"] >= test_start).to_numpy()
    return train_mask, test_mask
