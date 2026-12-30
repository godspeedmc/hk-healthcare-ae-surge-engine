"""Physically calibrated 60-day historical Hong Kong A&E + Environmental bootstrap generator.

Produces coherent 30-minute snapshots across all 18 HA public A&E departments, HKO weather
stations, EPD AQHI monitoring stations, and weekly CHP Flu Express readings tagged with
`data_source = 'bootstrap'`.

Embeds realistic Hong Kong clinical & meteorological regimes:
- Diurnal (morning/evening peaks, 03:00-06:00 HKT troughs) and day-of-week (Monday surge) cycles
- Two winter cold surges (8-10°C 24h drops with HKO WCOLD warnings)
- Multi-day elevated AQHI regional haze episodes (AQHI 7-10+)
- Seasonal winter influenza wave (CHP positivity rising from 4.5% -> 18.5%)
- Lagged environmental admissions (6-24h after cold drop / high AQHI, amplified by elderly share)
- Explicit intra-/cross-cluster patient spillover (1-2h after adjacent hubs cross >4h wait)
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hk_ae_surge.config import HKT, ProjectPaths, TopologyConfig
from hk_ae_surge.ingest.chp_flu import flu_activity_tier
from hk_ae_surge.ingest.epd_aqhi import aqhi_health_risk_band


def _diurnal_multiplier(hour_float: float) -> float:
    """Empirical Hong Kong public A&E diurnal attendance curve."""
    # Quiet trough 03:30-06:30, morning arrival wave 10:30-13:00, evening congestion peak 19:30-23:30
    morning_wave = 0.22 * np.exp(-0.5 * ((hour_float - 12.0) / 2.6) ** 2)
    evening_wave = 0.42 * np.exp(-0.5 * ((hour_float - 21.0) / 3.0) ** 2)
    night_trough = -0.34 * np.exp(-0.5 * ((hour_float - 4.8) / 2.0) ** 2)
    return float(1.0 + morning_wave + evening_wave + night_trough)


def _dow_multiplier(weekday: int) -> float:
    """Day-of-week multiplier (0=Mon .. 6=Sun): Monday post-weekend surge, Saturday dip."""
    factors = {
        0: 1.18,  # Monday surge
        1: 1.04,
        2: 0.99,
        3: 1.00,
        4: 1.03,
        5: 0.93,
        6: 1.05,  # Sunday evening clinic closures
    }
    return factors[weekday]


def generate_bootstrap_dataset(
    topology: TopologyConfig,
    days: int = 60,
    seed: int = 42,
    end_ts_hkt: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate calibrated 30-min bootstrap tables for HA A&E, HKO, EPD AQHI, and CHP Flu."""
    rng = np.random.default_rng(seed)
    end_dt = (end_ts_hkt or datetime.now(HKT)).astimezone(HKT)
    # Snap end time down to the latest 30-minute HKT boundary
    end_dt = end_dt.replace(
        minute=30 if end_dt.minute >= 30 else 0,
        second=0,
        microsecond=0,
    )
    step_minutes = topology.snapshot_interval_minutes
    n_steps = int(days * 24 * 60 / step_minutes)
    start_dt = end_dt - timedelta(minutes=step_minutes * (n_steps - 1))

    timestamps = [start_dt + timedelta(minutes=step_minutes * i) for i in range(n_steps)]
    t_idx = np.arange(n_steps, dtype=float)
    t_days = t_idx * (step_minutes / (60.0 * 24.0))

    # --- 1. Macro Hong Kong Weather Series (Winter Monsoon + 2 Cold Surges) ---
    base_temp = 20.8 - 2.6 * np.sin(2.0 * np.pi * t_days / 60.0) + 2.2 * np.sin(
        2.0 * np.pi * (t_days * 24.0 - 9.0) / 24.0
    )
    # Cold surge 1 around day 18-23, Cold surge 2 around day 45-51 (8-10°C sharp drops)
    surge1 = -9.2 * np.exp(-0.5 * ((t_days - 20.5) / 2.2) ** 2)
    surge2 = -10.4 * np.exp(-0.5 * ((t_days - 48.0) / 2.4) ** 2)
    # Minor warm spell around day 33
    warm_spell = 4.2 * np.exp(-0.5 * ((t_days - 33.0) / 2.5) ** 2)
    city_temp = np.clip(base_temp + surge1 + surge2 + warm_spell + rng.normal(0.0, 0.35, n_steps), 7.5, 33.5)

    # Humidity & rainfall
    city_humidity = np.clip(
        76.0 - 1.4 * np.maximum(0.0, 15.0 - city_temp) + 8.0 * np.sin(2.0 * np.pi * t_days / 9.0)
        + rng.normal(0.0, 2.5, n_steps),
        38.0,
        98.0,
    )
    rain_event = np.where((t_days > 11.0) & (t_days < 12.2), 18.0, 0.0) + np.where(
        (t_days > 36.5) & (t_days < 37.4), 24.0, 0.0
    )

    # --- 2. Regional AQHI Episode Series (18 EPD stations) ---
    # Two strong winter regional pollution plumes (days 19-22 and days 46-50, overlapping cold/stagnation)
    aqhi_base = (
        3.6
        + 0.7 * np.sin(2.0 * np.pi * (t_days * 24.0 - 13.0) / 24.0)
        + 4.4 * np.exp(-0.5 * ((t_days - 21.0) / 1.8) ** 2)
        + 5.2 * np.exp(-0.5 * ((t_days - 48.8) / 1.9) ** 2)
        + 2.8 * np.exp(-0.5 * ((t_days - 34.5) / 1.5) ** 2)
    )

    # Collect unique AQHI stations from topology + 3 roadside stations
    aqhi_stations_set: set[str] = set()
    for h in topology.hospitals:
        aqhi_stations_set.add(h.aqhi_station)
        if h.roadside_aqhi_station:
            aqhi_stations_set.add(h.roadside_aqhi_station)
    aqhi_stations = sorted(aqhi_stations_set)
    roadside_set = {"Causeway Bay", "Central", "Mong Kok"}

    station_aqhi_series: dict[str, np.ndarray] = {}
    for st in aqhi_stations:
        offset = 1.4 if st in roadside_set else (0.6 if st in {"Kwun Tong", "Tuen Mun", "Yuen Long", "Tung Chung"} else 0.0)
        vals = np.rint(np.clip(aqhi_base + offset + rng.normal(0.0, 0.65, n_steps), 1.0, 11.0)).astype(int)
        station_aqhi_series[st] = vals

    # --- 3. Weekly CHP Flu Express Surveillance Wave ---
    # Gradual onset of HK winter influenza season peaking in final 2 weeks
    week_dates = sorted({(ts - timedelta(days=(ts.weekday() - 5) % 7)).strftime("%Y-%m-%d") for ts in timestamps})
    flu_rows: list[dict[str, Any]] = []
    week_pos_map: dict[str, float] = {}
    for idx_w, w_date in enumerate(week_dates):
        frac = idx_w / max(1, len(week_dates) - 1)
        pos_pct = float(np.clip(4.6 + 13.8 * np.exp(-0.5 * ((frac - 0.84) / 0.24) ** 2) + rng.normal(0, 0.35), 2.5, 24.0))
        ili_gp = float(np.clip(31.0 + 2.35 * pos_pct + rng.normal(0, 1.5), 24.0, 95.0))
        ili_gopc = float(np.clip(3.2 + 0.36 * pos_pct + rng.normal(0, 0.25), 2.0, 16.0))
        week_pos_map[w_date] = pos_pct
        flu_rows.append(
            {
                "week_end_date": w_date,
                "ingested_at_hkt": end_dt.isoformat(),
                "ili_gopc_per_1000": round(ili_gopc, 2),
                "ili_gp_per_1000": round(ili_gp, 2),
                "flu_positivity_pct": round(pos_pct, 2),
                "flu_activity_tier": flu_activity_tier(pos_pct, ili_gp),
                "data_source": "bootstrap",
            }
        )

    # Map each 30-min timestamp to active week positivity
    step_flu_pos = np.array(
        [
            week_pos_map[(ts - timedelta(days=(ts.weekday() - 5) % 7)).strftime("%Y-%m-%d")]
            for ts in timestamps
        ],
        dtype=float,
    )

    # --- 4. Per-Hospital Weather & Environmental Exposure Arrays ---
    hospitals = topology.hospitals
    n_hosp = len(hospitals)
    code_to_idx = {h.hospital_code: i for i, h in enumerate(hospitals)}

    hosp_temps = np.zeros((n_steps, n_hosp), dtype=float)
    hosp_aqhi = np.zeros((n_steps, n_hosp), dtype=float)
    for j, h in enumerate(hospitals):
        # NT inland stations run ~1.2°C cooler overnight than urban HK Island/Kowloon
        nt_cooling = -1.1 if h.region == "New Territories" else (0.3 if h.region == "Hong Kong Island" else 0.0)
        hosp_temps[:, j] = np.clip(city_temp + nt_cooling + rng.normal(0.0, 0.22, n_steps), 6.5, 34.5)
        hosp_aqhi[:, j] = station_aqhi_series[h.aqhi_station]

    # Rolling 24h temperature drop and 12h max AQHI (48 steps = 24h, 24 steps = 12h)
    temp_drop_24h = np.zeros_like(hosp_temps)
    aqhi_max_12h = np.zeros_like(hosp_aqhi)
    for i in range(n_steps):
        w24 = max(0, i - 48)
        w12 = max(0, i - 24)
        temp_drop_24h[i] = np.maximum(0.0, np.max(hosp_temps[w24 : i + 1], axis=0) - hosp_temps[i])
        aqhi_max_12h[i] = np.max(hosp_aqhi[w12 : i + 1], axis=0)

    # Precompute incoming spillover edges per target hospital
    incoming_edges: dict[int, list[tuple[int, float]]] = {j: [] for j in range(n_hosp)}
    for edge in topology.spillover_edges:
        if edge.source in code_to_idx and edge.target in code_to_idx:
            incoming_edges[code_to_idx[edge.target]].append((code_to_idx[edge.source], edge.weight))

    # --- 5. Simulate Coupled 18-Hospital A&E Wait-Time Dynamics ---
    wait_t45p95 = np.zeros((n_steps, n_hosp), dtype=float)
    wait_t45p50 = np.zeros((n_steps, n_hosp), dtype=float)
    wait_t3p95 = np.zeros((n_steps, n_hosp), dtype=float)
    wait_t3p50 = np.zeros((n_steps, n_hosp), dtype=float)
    resus_flags = np.zeros((n_steps, n_hosp), dtype=bool)

    ar_state = np.zeros(n_hosp, dtype=float)
    elderly_factors = np.array([h.elderly_share_pct / 22.0 for h in hospitals], dtype=float)
    baselines = np.array([h.baseline_wait_hours for h in hospitals], dtype=float)
    spillover_thresh = topology.spillover_trigger_hours

    for i, ts in enumerate(timestamps):
        hour_f = ts.hour + ts.minute / 60.0
        diurnal = _diurnal_multiplier(hour_f)
        dow = _dow_multiplier(ts.weekday())

        # Environmental triggers operate with clinical 6h-12h arrival lag
        lag_env_idx = max(0, i - 12)  # 6 hours earlier
        lag_cold_idx = max(0, i - 24)  # 12 hours earlier

        cold_drop_eff = np.maximum(0.0, temp_drop_24h[lag_cold_idx] - 3.5) * 0.16 * elderly_factors
        cold_level_eff = np.maximum(0.0, 13.0 - hosp_temps[lag_cold_idx]) * 0.14 * elderly_factors
        heat_eff = np.maximum(0.0, hosp_temps[lag_env_idx] - 31.5) * 0.18
        aqhi_eff = np.maximum(0.0, aqhi_max_12h[lag_env_idx] - 5.5) * 0.24 * elderly_factors
        flu_eff = np.maximum(0.0, step_flu_pos[i] - 6.0) * 0.085 * elderly_factors
        # Interaction: sudden cold drop + high AQHI spikes elderly cardiopulmonary admissions
        combo_interaction = (
            (temp_drop_24h[lag_cold_idx] >= 6.0).astype(float)
            * (aqhi_max_12h[lag_env_idx] >= 7.0).astype(float)
            * 0.85
            * elderly_factors
        )

        # Cluster spillover from adjacent hospitals exceeding >4h wait 1-2 hours earlier
        spillover_eff = np.zeros(n_hosp, dtype=float)
        if i >= 4:
            lag1_waits = wait_t45p95[i - 2]  # 1 hour ago
            lag2_waits = wait_t45p95[i - 4]  # 2 hours ago
            for target_j, edges in incoming_edges.items():
                if not edges:
                    continue
                weighted_pressure = 0.0
                weight_sum = 0.0
                for src_j, w in edges:
                    src_peak = max(lag1_waits[src_j], lag2_waits[src_j])
                    if src_peak >= spillover_thresh:
                        weighted_pressure += w * min(2.0, (src_peak - spillover_thresh) * 0.45 + 0.55)
                    weight_sum += w
                if weight_sum > 0:
                    spillover_eff[target_j] = 0.95 * (weighted_pressure / weight_sum)

        # Autoregressive persistence (ED backlog clears gradually)
        ar_state = 0.78 * ar_state + rng.normal(0.0, 0.24, n_hosp)
        expected = (
            baselines * diurnal * dow
            + cold_drop_eff
            + cold_level_eff
            + heat_eff
            + aqhi_eff
            + flu_eff
            + combo_interaction
            + spillover_eff
            + ar_state
        )
        # Occasional localized trauma / ward-bed exit-block shock
        if i > 0:
            shock_mask = rng.random(n_hosp) < 0.008
            expected = expected + shock_mask * rng.uniform(0.9, 2.2, n_hosp)

        cur_t45p95 = np.clip(np.round(expected * 2.0) / 2.0, 0.5, 10.5)
        wait_t45p95[i] = cur_t45p95
        wait_t45p50[i] = np.clip(
            np.round((cur_t45p95 * rng.uniform(0.52, 0.64, n_hosp)) * 4.0) / 4.0, 0.25, 7.5
        )
        wait_t3p95[i] = np.clip(
            np.round((0.35 + cur_t45p95 * rng.uniform(0.18, 0.28, n_hosp)) * 4.0) / 4.0, 0.25, 3.5
        )
        wait_t3p50[i] = np.clip(
            np.round((wait_t3p95[i] * rng.uniform(0.42, 0.58, n_hosp)) * 4.0) / 4.0, 0.15, 2.0
        )
        # Rare resuscitation overload marker when wait is severe
        resus_flags[i] = (cur_t45p95 >= 6.5) & (rng.random(n_hosp) < 0.04)

    # --- 6. Assemble Normalized Bronze DataFrames ---
    ts_iso = [ts.isoformat() for ts in timestamps]
    ingested_iso = end_dt.isoformat()

    ae_records: list[dict[str, Any]] = []
    hko_records: list[dict[str, Any]] = []
    for i in range(n_steps):
        cw = int(city_temp[i] <= 12.2)
        wh = int(city_temp[i] >= 32.5)
        rw = int(rain_event[i] >= 15.0)
        warns = [w for flag, w in ((cw, "WCOLD"), (wh, "WHOT"), (rw, "WRAINA")) if flag]
        warn_str = ",".join(warns) if warns else "NONE"

        for j, h in enumerate(hospitals):
            w95 = float(wait_t45p95[i, j])
            is_resus = bool(resus_flags[i, j])
            ae_records.append(
                {
                    "snapshot_ts_hkt": ts_iso[i],
                    "ingested_at_hkt": ingested_iso,
                    "hospital_code": h.hospital_code,
                    "hospital_name": h.hospital_name,
                    "cluster_code": h.cluster_code,
                    "t3p50_hours": float(wait_t3p50[i, j]),
                    "t3p95_hours": float(wait_t3p95[i, j]),
                    "t45p50_hours": float(wait_t45p50[i, j]),
                    "t45p95_hours": w95,
                    "raw_wait_label": "Not applicable" if is_resus else f"Around {w95:.1f} hours",
                    "resuscitation_flag": is_resus,
                    "schema_version": "v2",
                    "data_source": "bootstrap",
                }
            )
            hko_records.append(
                {
                    "snapshot_ts_hkt": ts_iso[i],
                    "ingested_at_hkt": ingested_iso,
                    "hospital_code": h.hospital_code,
                    "hko_station": h.hko_station,
                    "temp_c": round(float(hosp_temps[i, j]), 2),
                    "humidity_pct": round(float(city_humidity[i]), 1),
                    "rainfall_mm": round(float(rain_event[i]), 1),
                    "cold_weather_warning": cw,
                    "very_hot_warning": wh,
                    "rainstorm_warning": rw,
                    "typhoon_warning": 0,
                    "active_warnings": warn_str,
                    "data_source": "bootstrap",
                }
            )

    aqhi_records: list[dict[str, Any]] = []
    # AQHI is hourly -> emit on the hour (every 2 steps for 30-min cadence)
    for i in range(0, n_steps, 2):
        for st in aqhi_stations:
            val = int(station_aqhi_series[st][i])
            aqhi_records.append(
                {
                    "snapshot_ts_hkt": ts_iso[i],
                    "ingested_at_hkt": ingested_iso,
                    "aqhi_station": st,
                    "station_type": "roadside" if st in roadside_set else "general",
                    "aqhi_value": val,
                    "health_risk": aqhi_health_risk_band(val),
                    "data_source": "bootstrap",
                }
            )

    return {
        "ae_waiting": pd.DataFrame(ae_records),
        "hko_weather": pd.DataFrame(hko_records),
        "epd_aqhi": pd.DataFrame(aqhi_records),
        "chp_flu": pd.DataFrame(flu_rows),
    }


def write_bootstrap_parquet(
    topology: TopologyConfig,
    paths: ProjectPaths,
    days: int = 60,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate and persist calibrated bootstrap Parquet files under data/bootstrap/."""
    paths.ensure_dirs()
    frames = generate_bootstrap_dataset(topology=topology, days=days, seed=seed)
    written: dict[str, Path] = {}
    for name, df in frames.items():
        out_path = paths.data_bootstrap_dir / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        written[name] = out_path
    return written
