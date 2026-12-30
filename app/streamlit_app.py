"""Streamlit Executive BI & Configurable Actuarial Claims Triage Simulator.

Hong Kong Public Healthcare & A&E Surge Prediction Engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hk_ae_surge.config import ProjectPaths, load_topology
from hk_ae_surge.ingest.bootstrap import write_bootstrap_parquet
from hk_ae_surge.ml.actuarial import (
    ActuarialParams,
    ScenarioSpec,
    compute_diversion_and_claims,
    simulate_what_if_scenario,
)
from hk_ae_surge.ml.explain import compute_shap_insights
from hk_ae_surge.ml.train import load_model_bundle, predict_horizon_bundle, train_surge_models
from hk_ae_surge.warehouse.duckdb_runner import (
    PBI_EXPORT_TABLES,
    build_warehouse,
    load_gold_features,
    load_latest_hospital_state,
)

st.set_page_config(
    page_title="HK Public Healthcare & A&E Surge Prediction Engine",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing DuckDB warehouse & LightGBM/XGBoost models...")
def load_engine_state() -> dict[str, Any]:
    topology = load_topology()
    paths = ProjectPaths.from_root()
    paths.ensure_dirs()

    if not paths.duckdb_path.exists():
        write_bootstrap_parquet(topology=topology, paths=paths, days=60, seed=42)
        build_warehouse(topology=topology, paths=paths)

    gold_df = load_gold_features(paths)
    latest_df = load_latest_hospital_state(paths)

    model_file = paths.models_dir / "surge_models.joblib"
    if not model_file.exists():
        train_surge_models(gold_df=gold_df, paths=paths, n_cv_splits=5, fast_mode=True)

    bundle = load_model_bundle(paths.models_dir)
    shap_path = paths.models_dir / "shap_insights.json"
    if not shap_path.exists():
        shap_insights = compute_shap_insights(bundle=bundle, gold_df=gold_df, models_dir=paths.models_dir)
    else:
        shap_insights = json.loads(shap_path.read_text(encoding="utf-8"))

    metrics_path = paths.models_dir / "benchmark_metrics.json"
    benchmarks = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    return {
        "topology": topology,
        "paths": paths,
        "gold_df": gold_df,
        "latest_df": latest_df,
        "bundle": bundle,
        "benchmarks": benchmarks,
        "shap": shap_insights,
    }


def _color_for_wait(wait_h: float) -> str:
    if wait_h >= 6.0:
        return "#EF4444"
    if wait_h >= 3.0:
        return "#F59E0B"
    return "#10B981"


def main() -> None:
    state = load_engine_state()
    topology = state["topology"]
    latest_df: pd.DataFrame = state["latest_df"]
    gold_df: pd.DataFrame = state["gold_df"]
    bundle: dict[str, Any] = state["bundle"]
    benchmarks: dict[str, Any] = state["benchmarks"]
    shap_insights: dict[str, Any] = state["shap"]

    with st.sidebar:
        lang = st.radio("Language / 語言", ["English", "繁體中文"], horizontal=True)
        is_zh = lang == "繁體中文"
        st.divider()
        st.header("精算組合控制" if is_zh else "Actuarial Portfolio Controls")
        defaults = topology.actuarial_defaults
        insured_lives = st.slider(
            "受保成員人數" if is_zh else "Insured Portfolio Lives",
            min_value=20_000,
            max_value=500_000,
            value=int(defaults.insured_portfolio_lives),
            step=10_000,
        )
        gp_cost = st.slider(
            "Private GP Unit Cost (HK$)",
            min_value=300,
            max_value=950,
            value=int(defaults.private_gp_unit_cost_hkd),
            step=20,
        )
        opd_cost = st.slider(
            "Private Hospital OPD/A&E (HK$)",
            min_value=1200,
            max_value=4500,
            value=int(defaults.private_hospital_opd_unit_cost_hkd),
            step=100,
        )
        tele_cost = st.slider(
            "Telemedicine Consult (HK$)",
            min_value=180,
            max_value=600,
            value=int(defaults.telemedicine_unit_cost_hkd),
            step=20,
        )
        tele_deflection = st.slider(
            "Telemedicine Deflection Rate (%)",
            min_value=0,
            max_value=60,
            value=int(defaults.telemedicine_deflection_rate * 100),
            step=5,
        )

        actuarial_params = ActuarialParams(
            insured_portfolio_lives=insured_lives,
            baseline_daily_outpatient_incidence_per_10k=defaults.baseline_daily_outpatient_incidence_per_10k,
            private_gp_unit_cost_hkd=float(gp_cost),
            private_hospital_opd_unit_cost_hkd=float(opd_cost),
            telemedicine_unit_cost_hkd=float(tele_cost),
            channel_split_gp=defaults.channel_split_gp,
            channel_split_private_opd=defaults.channel_split_private_opd,
            channel_split_telemedicine=defaults.channel_split_telemedicine,
            max_diversion_uplift_pct=defaults.max_diversion_uplift_pct,
            telemedicine_deflection_rate=tele_deflection / 100.0,
        )

        st.divider()
        cluster_choices = ["ALL"] + [c.cluster_code for c in topology.clusters]
        selected_cluster = st.selectbox("Filter HA Cluster", cluster_choices)

    st.title(
        "🏥 香港公營醫療及急症室輪候高峰預測引擎"
        if is_zh
        else "🏥 Hong Kong Public Healthcare & A&E Surge Prediction Engine"
    )
    st.caption(
        "全港 18 間急症室實時負荷及 +6/+24 小時預測、TreeSHAP 環境歸因及保險精算私營門診分流工作台"
        if is_zh
        else "Real-time 18-Hospital HA A&E Congestion Forecasting (+6h / +24h), TreeSHAP Environmental "
        "Trigger Attribution & Configurable Actuarial Private Clinic Diversion Workbench"
    )

    scored = compute_diversion_and_claims(
        predict_horizon_bundle(bundle, latest_df),
        topology=topology,
        params=actuarial_params,
    )
    filtered = scored if selected_cluster == "ALL" else scored[scored["cluster_code"] == selected_cluster]

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("全港平均急症輪候 (p95)" if is_zh else "Avg Current Wait (p95)", f"{filtered['t45p95_hours'].mean():.2f}h")
    k2.metric(
        "+6小時預測平均" if is_zh else "Avg +6h Predicted Wait",
        f"{filtered['pred_wait_6h'].mean():.2f}h",
        delta=f"{filtered['pred_wait_6h'].mean() - filtered['t45p95_hours'].mean():+.2f}h",
        delta_color="inverse",
    )
    k3.metric(
        "≥3小時急症室 (+6h)" if is_zh else "Hospitals >= 3h (+6h)",
        f"{int((filtered['pred_wait_6h'] >= 3.0).sum())} / {len(filtered)}",
    )
    k4.metric("私營分流風險指數" if is_zh else "Diversion Risk Score", f"{filtered['diversion_risk_score'].mean():.1f} / 100")
    k5.metric(
        "每日淨索償升幅" if is_zh else "Net Daily Claims Uplift",
        f"HK${filtered['net_daily_claims_uplift_hkd'].sum():,.0f}",
        delta=f"-HK${filtered['telemed_deflection_savings_hkd'].sum():,.0f} " + ("視像節省" if is_zh else "telemed saved"),
    )

    tab_map, tab_sim, tab_ml, tab_sql = st.tabs(
        [
            "🗺️ 18間急症室聯網地圖" if is_zh else "🗺️ Live 18-Hospital Cluster Map",
            "⚡ 情景模擬及保險精算" if is_zh else "⚡ What-If Weather, Flu & Actuarial Simulator",
            "🧠 模型基準及 TreeSHAP" if is_zh else "🧠 ML Benchmarks & TreeSHAP Drivers",
            "🧱 SQL 血緣及 Power BI" if is_zh else "🧱 SQL Lineage & Power BI Star Schema",
        ]
    )

    with tab_map:
        horizon_view = st.radio(
            "Map Color Metric",
            ["Current Wait (t45p95)", "+6h Predicted Wait", "+24h Predicted Wait", "Diversion Risk Score"],
            horizontal=True,
        )
        col_map = {
            "Current Wait (t45p95)": "t45p95_hours",
            "+6h Predicted Wait": "pred_wait_6h",
            "+24h Predicted Wait": "pred_wait_24h",
            "Diversion Risk Score": "diversion_risk_score",
        }[horizon_view]

        fig_map = px.scatter_mapbox(
            filtered,
            lat="lat",
            lon="lon",
            size="pred_wait_6h",
            color=col_map,
            hover_name="hospital_name",
            hover_data={
                "cluster_code": True,
                "t45p95_hours": ":.2f",
                "pred_wait_6h": ":.2f",
                "pred_wait_24h": ":.2f",
                "prob_surge_3h_6h": ":.1%",
                "diversion_risk_score": ":.1f",
                "net_daily_claims_uplift_hkd": ":,.0f",
                "lat": False,
                "lon": False,
            },
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            zoom=10.2,
            center={"lat": 22.345, "lon": 114.135},
            mapbox_style="carto-positron",
            height=480,
        )
        fig_map.update_layout(margin={"l": 0, "r": 0, "t": 8, "b": 0})
        st.plotly_chart(fig_map, use_container_width=True)

        st.subheader("18-Hospital Operational & Private Clinic Diversion Watchlist")
        display_cols = [
            "hospital_code",
            "short_name",
            "cluster_code",
            "t3p95_hours",
            "t45p95_hours",
            "pred_wait_6h",
            "pred_wait_24h",
            "prob_surge_3h_6h",
            "prob_surge_6h_6h",
            "cluster_spillover_index",
            "diversion_risk_score",
            "diversion_tier",
            "net_daily_claims_uplift_hkd",
        ]
        st.dataframe(
            filtered[display_cols].sort_values("pred_wait_6h", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    with tab_sim:
        st.subheader("Interactive Cold Surge, AQHI, Influenza & Spillover Stress Tester")
        c1, c2, c3, c4 = st.columns(4)
        sim_temp_drop = c1.slider("24h Temperature Drop (°C)", 0.0, 12.0, 8.0, 0.5)
        sim_aqhi = c2.slider("EPD AQHI Level (11 = 10+)", 1, 11, 8, 1)
        sim_flu = c3.slider("CHP Flu Positivity (%)", 2.0, 30.0, 18.0, 1.0)
        hub_options = ["None"] + [h.hospital_code for h in topology.hospitals]
        sim_hub = c4.selectbox("Upstream Hub Shock (>7h)", hub_options, index=hub_options.index("QEH"))

        w1, w2 = st.columns(2)
        cold_warn = w1.checkbox("HKO Cold Weather Warning (WCOLD) Active", value=True)
        hot_warn = w2.checkbox("HKO Very Hot Weather Warning (WHOT) Active", value=False)

        sim_spec = ScenarioSpec(
            temp_drop_24h_c=sim_temp_drop,
            cold_weather_warning=cold_warn,
            very_hot_warning=hot_warn and not cold_warn,
            aqhi_level=sim_aqhi,
            flu_positivity_pct=sim_flu,
            upstream_hub_shock=None if sim_hub == "None" else sim_hub,
        )
        sim_out = simulate_what_if_scenario(
            latest_df=latest_df,
            bundle=bundle,
            topology=topology,
            scenario=sim_spec,
            actuarial_params=actuarial_params,
        )
        s_sum = sim_out["summary"]
        sim_hosp = sim_out["scenario_hospitals"]
        base_hosp = sim_out["baseline_hospitals"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Avg +6h Wait", f"{s_sum['scenario_avg_wait_6h']:.2f}h", delta=f"{s_sum['delta_avg_wait_6h']:+.2f}h", delta_color="inverse")
        m2.metric("Hospitals >=3h / >=6h", f"{s_sum['scenario_hospitals_over_3h']} / {s_sum['scenario_hospitals_over_6h']}")
        m3.metric("Gross Daily Claims Uplift", f"HK${s_sum['scenario_daily_claims_hkd']:,.0f}", delta=f"+HK${s_sum['incremental_scenario_claims_hkd']:,.0f} vs base", delta_color="inverse")
        m4.metric("Telemed Deflection Savings", f"HK${s_sum['scenario_telemed_savings_hkd']:,.0f}/day", delta=f"Net: HK${s_sum['scenario_net_daily_claims_hkd']:,.0f}")

        comp = pd.DataFrame(
            {
                "hospital": sim_hosp["hospital_code"],
                "Baseline +6h Wait (h)": base_hosp["pred_wait_6h"].to_numpy(),
                "Scenario +6h Wait (h)": sim_hosp["pred_wait_6h"].to_numpy(),
                "Diversion Score": sim_hosp["diversion_risk_score"].to_numpy(),
            }
        ).sort_values("Scenario +6h Wait (h)", ascending=False)

        fig_cmp = go.Figure()
        fig_cmp.add_bar(name="Baseline +6h Wait", x=comp["hospital"], y=comp["Baseline +6h Wait (h)"], marker_color="#94A3B8")
        fig_cmp.add_bar(name="Scenario +6h Wait", x=comp["hospital"], y=comp["Scenario +6h Wait (h)"], marker_color="#EF4444")
        fig_cmp.add_hline(y=3.0, line_dash="dash", line_color="#F59E0B", annotation_text="3h Surge")
        fig_cmp.add_hline(y=6.0, line_dash="dash", line_color="#DC2626", annotation_text="6h Critical")
        fig_cmp.update_layout(barmode="group", height=390, margin={"l": 10, "r": 10, "t": 20, "b": 10})
        st.plotly_chart(fig_cmp, use_container_width=True)

    with tab_ml:
        st.subheader("Dual-Head Model Benchmarks (5-Fold Chronological TimeSeriesSplit + 24h Embargo Holdout)")
        col_clf, col_reg = st.columns(2)
        with col_clf:
            st.markdown("**Surge Classification Heads (`>3h` & `>6h` at `+6h` / `+24h`)**")
            clf_rows = []
            for tgt, models_dict in benchmarks.get("classification_benchmarks", {}).items():
                for m_name, metrics in models_dict.items():
                    clf_rows.append({"target": tgt, "model": m_name, **metrics})
            if clf_rows:
                st.dataframe(pd.DataFrame(clf_rows), use_container_width=True, hide_index=True)

        with col_reg:
            st.markdown("**Expected-Wait Regression Heads (`+6h` & `+24h`)**")
            reg_rows = []
            for tgt, models_dict in benchmarks.get("regression_benchmarks", {}).items():
                for m_name, metrics in models_dict.items():
                    reg_rows.append({"target": tgt, "model": m_name, **metrics})
            if reg_rows:
                st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

        st.subheader("TreeSHAP Global & Environmental Trigger Attribution (+6h Wait Hours)")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            top_feats = pd.DataFrame(shap_insights.get("top_features", [])[:12])
            if not top_feats.empty:
                fig_shap = px.bar(
                    top_feats.sort_values("mean_abs_shap_hours"),
                    x="mean_abs_shap_hours",
                    y="feature",
                    color="group",
                    orientation="h",
                    title="Top 12 Predictors by Mean |SHAP| (Hours)",
                )
                st.plotly_chart(fig_shap, use_container_width=True)
        with s_col2:
            wf = shap_insights.get("stress_episode_waterfall", {})
            steps = pd.DataFrame(wf.get("steps", []))
            if not steps.empty:
                st.markdown(
                    f"**High-Stress Episode Waterfall — {wf.get('hospital_name')} ({wf.get('cluster_code')})**  \n"
                    f"Temp: `{wf.get('temp_c')}°C` (24h drop `{wf.get('temp_drop_24h')}°C`) · "
                    f"AQHI: `{wf.get('aqhi_max_12h')}` · Flu: `{wf.get('flu_positivity_pct')}%` → "
                    f"Predicted `+6h` Wait: **`{wf.get('predicted_wait_6h')}h`**"
                )
                fig_wf = px.bar(
                    steps.sort_values("shap_hours"),
                    x="shap_hours",
                    y="feature",
                    color="group",
                    orientation="h",
                    title="Feature Contributions to Surge Forecast (Hours)",
                )
                st.plotly_chart(fig_wf, use_container_width=True)

    with tab_sql:
        st.subheader("DuckDB Gold Feature Mart & Power BI Kimball Star Schema")
        st.write(
            f"Gold Feature Mart Rows: **{len(gold_df):,}** | "
            f"Power BI Star Schema Export Tables: **{len(PBI_EXPORT_TABLES)}** (`data/powerbi/*.parquet` & `*.csv`)"
        )
        st.dataframe(gold_df.tail(25), use_container_width=True, hide_index=True)
        guide_path: Path = state["paths"].docs_dir / "POWER_BI_GUIDE.md"
        if guide_path.exists():
            with st.expander("View Power BI Star Schema & 12 Executive DAX Measures"):
                st.markdown(guide_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
