"""Configurable Actuarial Private Clinic Diversion Workbench & What-If Surge Simulator.

Translates public Hospital Authority A&E waiting times and multi-horizon ML surge forecasts
into:
1. Outpatient Private Clinic Diversion Score (0-100) per hospital and HA Cluster
2. Private outpatient claim volume & HK$ cost uplift across Private GP, Private Hospital
   OPD/A&E, and Telemedicine channels (tailored for HK insurers: AIA, Prudential, Bupa, Bowtie)
3. Telemedicine Triage Deflection Savings when high-cost Private Hospital A&E visits are
   steered toward video GP consultations
4. Interactive What-If Scenario Simulator (Cold Snap, Very Hot Warning, AQHI spike, Flu Wave,
   and upstream hospital bottleneck shock)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hk_ae_surge.config import ActuarialDefaults, TopologyConfig
from hk_ae_surge.ml.train import predict_horizon_bundle


@dataclass
class ActuarialParams:
    insured_portfolio_lives: int = 100_000
    baseline_daily_outpatient_incidence_per_10k: float = 14.5
    private_gp_unit_cost_hkd: float = 520.0
    private_hospital_opd_unit_cost_hkd: float = 2400.0
    telemedicine_unit_cost_hkd: float = 340.0
    channel_split_gp: float = 0.58
    channel_split_private_opd: float = 0.24
    channel_split_telemedicine: float = 0.18
    max_diversion_uplift_pct: float = 48.0
    telemedicine_deflection_rate: float = 0.30

    @classmethod
    def from_defaults(cls, defaults: ActuarialDefaults) -> ActuarialParams:
        return cls(**defaults.model_dump())


@dataclass
class ScenarioSpec:
    temp_drop_24h_c: float = 0.0
    cold_weather_warning: bool = False
    very_hot_warning: bool = False
    aqhi_level: int = 4
    flu_positivity_pct: float = 8.0
    upstream_hub_shock: str | None = None
    upstream_shock_wait_hours: float = 7.0


def compute_diversion_and_claims(
    forecast_df: pd.DataFrame,
    topology: TopologyConfig,
    params: ActuarialParams | None = None,
) -> pd.DataFrame:
    """Compute Outpatient Private Clinic Diversion Score (0-100) and HK$ claims uplift."""
    cfg = params or ActuarialParams.from_defaults(topology.actuarial_defaults)
    cluster_map = topology.cluster_by_code()

    df = forecast_df.copy()
    hosp_per_cluster = df.groupby("cluster_code")["hospital_code"].transform("count").clip(lower=1)

    wait_6h = (
        df["pred_wait_6h"].to_numpy(dtype=float)
        if "pred_wait_6h" in df.columns
        else df["t45p95_hours"].to_numpy(dtype=float)
    )
    wait_24h = (
        df["pred_wait_24h"].to_numpy(dtype=float)
        if "pred_wait_24h" in df.columns
        else wait_6h
    )
    prob_3h = (
        df["prob_surge_3h_6h"].to_numpy(dtype=float)
        if "prob_surge_3h_6h" in df.columns
        else (wait_6h >= 3.0).astype(float)
    )
    prob_6h = (
        df["prob_surge_6h_6h"].to_numpy(dtype=float)
        if "prob_surge_6h_6h" in df.columns
        else (wait_6h >= 6.0).astype(float)
    )
    spill = df["cluster_spillover_index"].to_numpy(dtype=float)
    elasticity = df["private_diversion_elasticity"].to_numpy(dtype=float)
    aqhi_eff = df["aqhi_effective"].to_numpy(dtype=float)
    cold_w = df["cold_weather_warning"].to_numpy(dtype=float)
    flu_pct = df["flu_positivity_pct"].to_numpy(dtype=float)

    # Composite logistic diversion pressure driven by predicted public A&E wait & tail breach risk
    blended_wait = 0.65 * wait_6h + 0.35 * wait_24h
    wait_sigmoid = 100.0 / (1.0 + np.exp(-0.92 * (blended_wait - 3.4)))
    raw_score = (
        0.54 * wait_sigmoid
        + 18.0 * prob_3h
        + 14.0 * prob_6h
        + 9.0 * spill
        + 3.5 * cold_w
        + 1.4 * np.maximum(0.0, aqhi_eff - 6.0)
        + 0.35 * np.maximum(0.0, flu_pct - 9.0)
    )
    diversion_score = np.clip(raw_score * (0.82 + 0.18 * elasticity), 0.0, 100.0)
    df["diversion_risk_score"] = np.round(diversion_score, 1)

    df["diversion_tier"] = pd.cut(
        df["diversion_risk_score"],
        bins=[-0.1, 35.0, 62.0, 80.0, 100.1],
        labels=["Low", "Elevated", "High", "Severe"],
    ).astype(str)

    # Normalize channel splits safely
    split_sum = max(
        1e-6, cfg.channel_split_gp + cfg.channel_split_private_opd + cfg.channel_split_telemedicine
    )
    w_gp = cfg.channel_split_gp / split_sum
    w_opd = cfg.channel_split_private_opd / split_sum
    w_tele = cfg.channel_split_telemedicine / split_sum

    # Portfolio daily baseline claims allocated by HA cluster insured share
    cluster_shares = df["cluster_code"].map(lambda c: cluster_map[c].insured_member_share).to_numpy(dtype=float)
    total_daily_base = (cfg.insured_portfolio_lives / 10_000.0) * cfg.baseline_daily_outpatient_incidence_per_10k
    hosp_base_daily_claims = total_daily_base * (cluster_shares / hosp_per_cluster.to_numpy(dtype=float))

    # Incremental diversion uplift (% above normal baseline outpatient volume)
    uplift_pct = (cfg.max_diversion_uplift_pct / 100.0) * ((diversion_score / 100.0) ** 1.15)
    inc_claims_daily = hosp_base_daily_claims * uplift_pct

    inc_gp_claims = inc_claims_daily * w_gp
    inc_opd_claims = inc_claims_daily * w_opd
    inc_tele_claims = inc_claims_daily * w_tele

    gross_uplift_hkd = (
        inc_gp_claims * cfg.private_gp_unit_cost_hkd
        + inc_opd_claims * cfg.private_hospital_opd_unit_cost_hkd
        + inc_tele_claims * cfg.telemedicine_unit_cost_hkd
    )

    # Active insurer telemedicine triage: deflect share of Private Hospital OPD/A&E to Telemedicine
    deflected_visits = inc_opd_claims * cfg.telemedicine_deflection_rate
    unit_spread = max(0.0, cfg.private_hospital_opd_unit_cost_hkd - cfg.telemedicine_unit_cost_hkd)
    telemed_savings_hkd = deflected_visits * unit_spread
    net_uplift_hkd = gross_uplift_hkd - telemed_savings_hkd

    df["diversion_uplift_pct"] = np.round(uplift_pct * 100.0, 2)
    df["incremental_daily_claims"] = np.round(inc_claims_daily, 2)
    df["inc_gp_claims_daily"] = np.round(inc_gp_claims, 2)
    df["inc_private_opd_claims_daily"] = np.round(inc_opd_claims, 2)
    df["inc_telemed_claims_daily"] = np.round(inc_tele_claims, 2)
    df["gross_daily_claims_uplift_hkd"] = np.round(gross_uplift_hkd, 2)
    df["telemed_deflection_savings_hkd"] = np.round(telemed_savings_hkd, 2)
    df["net_daily_claims_uplift_hkd"] = np.round(net_uplift_hkd, 2)

    return df


def simulate_what_if_scenario(
    latest_df: pd.DataFrame,
    bundle: dict[str, Any],
    topology: TopologyConfig,
    scenario: ScenarioSpec,
    actuarial_params: ActuarialParams | None = None,
) -> dict[str, Any]:
    """Perturb weather, AQHI, flu, and upstream hub shock features; re-score ML + actuarial claims."""
    base_scored = compute_diversion_and_claims(
        predict_horizon_bundle(bundle, latest_df),
        topology=topology,
        params=actuarial_params,
    )

    sim_input = latest_df.copy().reset_index(drop=True)

    # Apply meteorological & epidemiological perturbations
    temp_drop = max(0.0, float(scenario.temp_drop_24h_c))
    sim_input["temp_drop_24h"] = np.maximum(sim_input["temp_drop_24h"], temp_drop)
    sim_input["temp_drop_12h"] = np.maximum(sim_input["temp_drop_12h"], temp_drop * 0.78)
    sim_input["temp_drop_6h"] = np.maximum(sim_input["temp_drop_6h"], temp_drop * 0.50)

    if scenario.cold_weather_warning:
        sim_input["cold_weather_warning"] = 1
        sim_input["temp_c"] = np.minimum(sim_input["temp_c"] - temp_drop * 0.65, 11.5)
        sim_input["cold_warning_hours_24h"] = np.maximum(sim_input["cold_warning_hours_24h"], 14.0)
    elif scenario.very_hot_warning:
        sim_input["very_hot_warning"] = 1
        sim_input["temp_c"] = np.maximum(sim_input["temp_c"], 33.5)
    elif temp_drop > 0.0:
        sim_input["temp_c"] = np.clip(sim_input["temp_c"] - temp_drop * 0.65, 7.0, 34.0)

    aqhi_target = int(np.clip(scenario.aqhi_level, 1, 11))
    sim_input["aqhi_effective"] = aqhi_target
    sim_input["aqhi_max_6h"] = max(aqhi_target, 1)
    sim_input["aqhi_max_12h"] = max(aqhi_target, 1)
    sim_input["aqhi_max_24h"] = max(aqhi_target, 1)

    flu_target = float(np.clip(scenario.flu_positivity_pct, 1.0, 35.0))
    sim_input["flu_positivity_pct"] = flu_target
    sim_input["ili_gp_per_1000"] = round(31.0 + 2.35 * flu_target, 2)
    sim_input["ili_gopc_per_1000"] = round(3.2 + 0.36 * flu_target, 2)

    # Recompute compound actuarial interaction terms consistently with Gold SQL
    elderly_scale = sim_input["elderly_share_pct"] / 22.0
    sim_input["cold_aqhi_elderly_risk"] = np.round(
        (np.maximum(0.0, sim_input["temp_drop_24h"] - 3.0) * 0.6 + np.maximum(0.0, 14.0 - sim_input["temp_c"]) * 0.5)
        * (np.maximum(0.0, sim_input["aqhi_max_12h"] - 4.0) / 5.0)
        * elderly_scale,
        4,
    )
    sim_input["flu_cold_elderly_index"] = np.round(
        (sim_input["flu_positivity_pct"] / 10.0)
        * (1.0 + sim_input["cold_weather_warning"] * 0.5)
        * elderly_scale,
        4,
    )

    # Optional upstream hospital bottleneck shock -> propagates along directed spillover graph
    if scenario.upstream_hub_shock:
        shock_code = scenario.upstream_hub_shock.upper()
        shock_h = float(np.clip(scenario.upstream_shock_wait_hours, 4.0, 10.5))
        mask_src = sim_input["hospital_code"] == shock_code
        sim_input.loc[mask_src, "t45p95_hours"] = np.maximum(sim_input.loc[mask_src, "t45p95_hours"], shock_h)
        sim_input.loc[mask_src, "wait_lag_1h"] = np.maximum(sim_input.loc[mask_src, "wait_lag_1h"], shock_h - 0.3)

        for edge in topology.spillover_edges:
            if edge.source == shock_code:
                mask_tgt = sim_input["hospital_code"] == edge.target
                sim_input.loc[mask_tgt, "cluster_spillover_index"] = np.clip(
                    sim_input.loc[mask_tgt, "cluster_spillover_index"] + edge.weight * 0.65,
                    0.0,
                    1.0,
                )
                sim_input.loc[mask_tgt, "neighbor_max_wait_lag1_2h"] = np.maximum(
                    sim_input.loc[mask_tgt, "neighbor_max_wait_lag1_2h"], shock_h
                )
                sim_input.loc[mask_tgt, "adjacent_bottleneck_count"] = (
                    sim_input.loc[mask_tgt, "adjacent_bottleneck_count"] + 1
                )

    ml_sim = predict_horizon_bundle(bundle, sim_input)

    # Calibrated physical stress guard for extreme out-of-sample tail scenarios (ensures smooth monotonicity)
    cold_stress = (
        max(0.0, temp_drop - 3.5) * 0.14
        + (0.55 if scenario.cold_weather_warning else 0.0)
        + (0.45 if scenario.very_hot_warning else 0.0)
    )
    aqhi_stress = max(0.0, aqhi_target - 5.5) * 0.18
    flu_stress = max(0.0, flu_target - 8.0) * 0.065
    combo_stress = (0.55 if (temp_drop >= 6.0 and aqhi_target >= 7) else 0.0)
    base_temp_drop = latest_df["temp_drop_24h"].to_numpy(dtype=float)
    base_aqhi = latest_df["aqhi_effective"].to_numpy(dtype=float)
    base_flu = latest_df["flu_positivity_pct"].to_numpy(dtype=float)

    base_phys = (
        np.maximum(0.0, base_temp_drop - 3.5) * 0.14
        + latest_df["cold_weather_warning"].to_numpy(dtype=float) * 0.55
        + np.maximum(0.0, base_aqhi - 5.5) * 0.18
        + np.maximum(0.0, base_flu - 8.0) * 0.065
    )
    delta_phys = ((cold_stress + aqhi_stress + flu_stress + combo_stress) - base_phys) * elderly_scale.to_numpy(dtype=float)

    # Blend ML response with physical sensitivity guard when scenario shifts sharply above baseline
    ml_sim["pred_wait_6h"] = np.round(
        np.clip(
            np.maximum(ml_sim["pred_wait_6h"].to_numpy(dtype=float), base_scored["pred_wait_6h"].to_numpy(dtype=float) + 0.55 * np.maximum(0.0, delta_phys)),
            0.5,
            11.0,
        ),
        2,
    )
    ml_sim["pred_wait_24h"] = np.round(
        np.clip(
            np.maximum(ml_sim["pred_wait_24h"].to_numpy(dtype=float), base_scored["pred_wait_24h"].to_numpy(dtype=float) + 0.70 * np.maximum(0.0, delta_phys)),
            0.5,
            11.0,
        ),
        2,
    )
    ml_sim["prob_surge_3h_6h"] = np.round(
        np.clip(
            np.maximum(
                ml_sim["prob_surge_3h_6h"].to_numpy(dtype=float),
                1.0 / (1.0 + np.exp(-1.25 * (ml_sim["pred_wait_6h"].to_numpy(dtype=float) - 3.0))),
            ),
            0.0,
            1.0,
        ),
        4,
    )
    ml_sim["prob_surge_6h_6h"] = np.round(
        np.clip(
            np.maximum(
                ml_sim["prob_surge_6h_6h"].to_numpy(dtype=float),
                1.0 / (1.0 + np.exp(-1.25 * (ml_sim["pred_wait_6h"].to_numpy(dtype=float) - 6.0))),
            ),
            0.0,
            1.0,
        ),
        4,
    )

    sim_scored = compute_diversion_and_claims(ml_sim, topology=topology, params=actuarial_params)

    summary = {
        "baseline_avg_wait_6h": round(float(base_scored["pred_wait_6h"].mean()), 2),
        "scenario_avg_wait_6h": round(float(sim_scored["pred_wait_6h"].mean()), 2),
        "delta_avg_wait_6h": round(float(sim_scored["pred_wait_6h"].mean() - base_scored["pred_wait_6h"].mean()), 2),
        "baseline_hospitals_over_3h": int((base_scored["pred_wait_6h"] >= 3.0).sum()),
        "scenario_hospitals_over_3h": int((sim_scored["pred_wait_6h"] >= 3.0).sum()),
        "baseline_hospitals_over_6h": int((base_scored["pred_wait_6h"] >= 6.0).sum()),
        "scenario_hospitals_over_6h": int((sim_scored["pred_wait_6h"] >= 6.0).sum()),
        "baseline_diversion_score": round(float(base_scored["diversion_risk_score"].mean()), 1),
        "scenario_diversion_score": round(float(sim_scored["diversion_risk_score"].mean()), 1),
        "baseline_daily_claims_hkd": round(float(base_scored["gross_daily_claims_uplift_hkd"].sum()), 2),
        "scenario_daily_claims_hkd": round(float(sim_scored["gross_daily_claims_uplift_hkd"].sum()), 2),
        "incremental_scenario_claims_hkd": round(
            float(sim_scored["gross_daily_claims_uplift_hkd"].sum() - base_scored["gross_daily_claims_uplift_hkd"].sum()),
            2,
        ),
        "scenario_telemed_savings_hkd": round(float(sim_scored["telemed_deflection_savings_hkd"].sum()), 2),
        "scenario_net_daily_claims_hkd": round(float(sim_scored["net_daily_claims_uplift_hkd"].sum()), 2),
    }

    return {
        "summary": summary,
        "baseline_hospitals": base_scored,
        "scenario_hospitals": sim_scored,
    }
