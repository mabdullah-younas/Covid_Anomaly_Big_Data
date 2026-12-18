"""
Interactive Streamlit Dashboard — COVID-19 Hospital Anomaly Detection (2020–2024)

Loads precomputed analytical datasets and tables only (never reruns the ML pipeline
on filter changes). Launch from the project root via:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

st.set_page_config(
    page_title="US Hospital Anomaly Detection (2020–2024)",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached Data Loaders (Precomputed Outputs Only)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading precomputed summary tables...")
def load_summary_tables():
    tables = {
        "anomaly_summary": pd.read_csv(config.TABLES_DIR / "final_anomaly_summary.csv"),
        "top_hospitals": pd.read_csv(config.TABLES_DIR / "top_anomalous_hospitals.csv"),
        "state_anomalies": pd.read_csv(config.TABLES_DIR / "state_anomaly_summary.csv"),
        "temporal_anomalies": pd.read_csv(config.TABLES_DIR / "temporal_anomaly_summary.csv"),
        "model_config": pd.read_csv(config.TABLES_DIR / "model_configuration.csv"),
        "model_comparison": pd.read_csv(config.ANOMALY_RESULTS_DIR / "model_comparison.csv"),
        "synthetic_val": pd.read_csv(config.TABLES_DIR / "synthetic_validation_results.csv"),
        "sensitivity": pd.read_csv(config.TABLES_DIR / "sensitivity_analysis_results.csv"),
        "cleaning_audit": pd.read_csv(config.TABLES_DIR / "data_cleaning_audit.csv"),
    }
    tables["temporal_anomalies"]["collection_week"] = pd.to_datetime(
        tables["temporal_anomalies"]["collection_week"]
    )
    # Optional Notebook 08 Advanced Insights tables
    adv_files = {
        "adv_drivers": "adv_demand_vs_capacity_drivers.csv",
        "adv_drivers_yearly": "adv_demand_vs_capacity_yearly.csv",
        "adv_ed_lag": "adv_ed_lead_lag_correlation.csv",
        "adv_ed_lift": "adv_ed_early_warning_lift.csv",
        "adv_resp_weekly": "adv_respiratory_cocirculation_weekly.csv",
        "adv_resp_regime": "adv_respiratory_regime_summary.csv",
        "adv_county_sat": "adv_county_saturation_summary.csv",
        "adv_metro_rural": "adv_metro_vs_rural_weekly.csv",
    }
    for key, fname in adv_files.items():
        fpath = config.TABLES_DIR / fname
        if fpath.exists():
            df_tmp = pd.read_csv(fpath)
            if "collection_week" in df_tmp.columns:
                df_tmp["collection_week"] = pd.to_datetime(df_tmp["collection_week"])
            tables[key] = df_tmp
    return tables


@st.cache_data(show_spinner="Loading validated anomaly records...")
def load_flagged_records():
    """Load only flagged (non-Normal) records for fast interactive exploration."""
    df_flagged = (
        pl.scan_parquet(config.FINAL_ANOMALIES_PATH)
        .filter(pl.col("anomaly_category") != "Normal")
        .collect()
        .to_pandas()
    )
    df_flagged["collection_week"] = pd.to_datetime(df_flagged["collection_week"])
    df_flagged["year"] = df_flagged["collection_week"].dt.year
    return df_flagged


@st.cache_data(show_spinner="Loading weekly national trends...")
def load_weekly_national_trends():
    df_wk = (
        pl.scan_parquet(config.FINAL_ANOMALIES_PATH)
        .group_by("collection_week")
        .agg([
            pl.len().alias("reporting_hospitals"),
            pl.col("covid_adult_admissions").sum().alias("covid_adult_admissions"),
            pl.col("inpatient_occupancy_pct").median().alias("median_inpatient_occ_pct"),
            pl.col("icu_occupancy_pct").median().alias("median_icu_occ_pct"),
            (pl.col("anomaly_category") == "Category 1: Operational Anomaly").sum().alias("cat1_operational"),
            (pl.col("anomaly_category") == "Category 2: Reporting / Data-Quality Anomaly").sum().alias("cat2_reporting"),
            (pl.col("anomaly_category") == "Category 3: Requires Further Investigation").sum().alias("cat3_investigate"),
        ])
        .sort("collection_week")
        .collect()
        .to_pandas()
    )
    df_wk["collection_week"] = pd.to_datetime(df_wk["collection_week"])
    return df_wk


@st.cache_data(show_spinner="Loading hospital timeline...")
def load_hospital_timeline(hospital_pk: str):
    df_h = (
        pl.scan_parquet(config.FINAL_ANOMALIES_PATH)
        .filter(pl.col("hospital_pk") == hospital_pk)
        .sort("collection_week")
        .collect()
        .to_pandas()
    )
    df_h["collection_week"] = pd.to_datetime(df_h["collection_week"])
    return df_h


# ---------------------------------------------------------------------------
# Guardrail: Ensure Pipeline Outputs Exist
# ---------------------------------------------------------------------------
if not config.FINAL_ANOMALIES_PATH.exists():
    st.error(
        "Precomputed anomaly outputs were not found. Please run Notebooks 01–07 first to generate "
        f"`{config.FINAL_ANOMALIES_PATH}`."
    )
    st.stop()

tables = load_summary_tables()
df_flagged = load_flagged_records()
df_weekly = load_weekly_national_trends()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Global Info
# ---------------------------------------------------------------------------
st.sidebar.title("🏥 Hospital Anomaly Dashboard")
st.sidebar.caption("US HHS COVID-19 Hospital Capacity (2020–2024)")
st.sidebar.markdown("---")

section = st.sidebar.radio(
    "Navigate Section",
    [
        "A. Overview",
        "B. Geographical Analysis",
        "C. Temporal Analysis",
        "D. Hospital Analysis",
        "E. Anomaly Explorer",
        "F. Model Comparison & Validation",
        "G. Advanced Anomaly Insights",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Data Panel:** Sunday-anchored weekly series (186 weeks: `2020-08-02` to `2024-02-18`).\n\n"
    "**Note:** Statistical and ML anomalies indicate unusual operational or reporting patterns and "
    "are not automatically confirmed clinical emergencies."
)

# ---------------------------------------------------------------------------
# SECTION A: OVERVIEW
# ---------------------------------------------------------------------------
if section == "A. Overview":
    st.title("Anomaly Detection in US Hospital Demand & Capacity (2020–2024)")
    st.markdown(
        "Evidence-based historical analysis of **923,894** hospital-week reports across **5,155** US facilities, "
        "combining stratified statistical baselines (IQR, Robust Z-Score, Past-Only Temporal Rolling) with "
        "unsupervised machine learning (**Isolation Forest** & **LOF**)."
    )

    anom_sum = tables["anomaly_summary"].set_index("anomaly_category")
    total_records = int(anom_sum["hospital_weeks"].sum())
    cat1_cnt = int(anom_sum.loc["Category 1: Operational Anomaly", "hospital_weeks"])
    cat2_cnt = int(anom_sum.loc["Category 2: Reporting / Data-Quality Anomaly", "hospital_weeks"])
    cat3_cnt = int(anom_sum.loc["Category 3: Requires Further Investigation", "hospital_weeks"])

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Hospital-Week Records", f"{total_records:,}")
    c2.metric("Unique Hospitals", "5,155")
    c3.metric("States & Territories", "56")
    c4.metric("Operational Anomalies", f"{cat1_cnt:,}", f"{cat1_cnt/total_records*100:.2f}%")
    c5.metric("Reporting Anomalies", f"{cat2_cnt:,}", f"{cat2_cnt/total_records*100:.2f}%")
    c6.metric("Reporting Period", "2020–2024", "186 Weeks")

    st.markdown("---")
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("Evidence-Based Anomaly Classification Summary")
        st.dataframe(tables["anomaly_summary"], use_container_width=True, hide_index=True)

    with col_right:
        flagged_only = tables["anomaly_summary"][tables["anomaly_summary"]["anomaly_category"] != "Normal"]
        fig_cat = px.bar(
            flagged_only,
            x="hospital_weeks",
            y="anomaly_category",
            orientation="h",
            color="anomaly_category",
            text="pct_of_panel",
            title="Flagged Hospital-Weeks by Evidence Category",
            labels={"hospital_weeks": "Flagged Hospital-Weeks", "anomaly_category": ""},
            color_discrete_sequence=["#4e79a7", "#e15759", "#f28e2b"],
        )
        fig_cat.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_cat.update_layout(showlegend=False, height=340, margin=dict(l=10, r=40, t=40, b=20))
        st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("Data Cleaning & Bronze-to-Silver Audit")
    st.dataframe(tables["cleaning_audit"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION B: GEOGRAPHICAL ANALYSIS
# ---------------------------------------------------------------------------
elif section == "B. Geographical Analysis":
    st.title("Geographical Concentration of Hospital Anomalies (RQ2)")
    st.markdown(
        "All state comparisons are **normalized by reporting hospital-weeks** to avoid bias from state size."
    )

    state_df = tables["state_anomalies"].copy()
    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        min_hosp = st.slider("Minimum Unique Hospitals in State/Territory", 1, 50, 10)
    with col_f2:
        metric_choice = st.selectbox(
            "Map Metric",
            [
                ("cat1_rate_pct", "Category 1 Operational Anomaly Rate (%)"),
                ("cat2_rate_pct", "Category 2 Reporting Anomaly Rate (%)"),
                ("pct_hospitals_with_cat1", "% of Hospitals Experiencing Operational Anomaly"),
            ],
            format_func=lambda x: x[1],
        )

    filtered_states = state_df[state_df["unique_hospitals"] >= min_hosp].copy()

    fig_map = px.choropleth(
        filtered_states,
        locations="state",
        locationmode="USA-states",
        color=metric_choice[0],
        scope="usa",
        hover_name="state",
        hover_data=["unique_hospitals", "total_hospital_weeks", "cat1_operational_weeks", "cat2_reporting_weeks"],
        color_continuous_scale="Reds" if metric_choice[0] != "cat2_rate_pct" else "Oranges",
        title=f"US State-Level {metric_choice[1]}",
    )
    fig_map.update_layout(height=480, margin=dict(l=0, r=0, t=45, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        top15 = filtered_states.sort_values(metric_choice[0], ascending=False).head(15)
        fig_bar = px.bar(
            top15.iloc[::-1],
            x=metric_choice[0],
            y="state",
            orientation="h",
            title=f"Top 15 States — {metric_choice[1]}",
            color=metric_choice[0],
            color_continuous_scale="Reds",
        )
        fig_bar.update_layout(showlegend=False, coloraxis_showscale=False, height=450)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.subheader("State-Level Normalized Anomaly Table")
        st.dataframe(
            filtered_states.sort_values(metric_choice[0], ascending=False),
            use_container_width=True,
            height=410,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# SECTION C: TEMPORAL ANALYSIS
# ---------------------------------------------------------------------------
elif section == "C. Temporal Analysis":
    st.title("Temporal Trends & Anomaly Waves (2020–2024)")

    years = sorted(df_weekly["collection_week"].dt.year.unique().tolist())
    selected_years = st.multiselect("Filter Years", years, default=years)
    wk_f = df_weekly[df_weekly["collection_week"].dt.year.isin(selected_years)]

    fig_adm = px.area(
        wk_f,
        x="collection_week",
        y="covid_adult_admissions",
        title="National Weekly Confirmed Adult COVID-19 Admissions",
        labels={"collection_week": "Collection Week", "covid_adult_admissions": "Weekly Admissions"},
    )
    fig_adm.update_layout(height=340)
    st.plotly_chart(fig_adm, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_occ = go.Figure()
        fig_occ.add_trace(go.Scatter(x=wk_f["collection_week"], y=wk_f["median_inpatient_occ_pct"], name="Median Inpatient Occ (%)", line=dict(color="#2ca02c", width=2)))
        fig_occ.add_trace(go.Scatter(x=wk_f["collection_week"], y=wk_f["median_icu_occ_pct"], name="Median Adult ICU Occ (%)", line=dict(color="#d62728", width=2)))
        fig_occ.update_layout(title="Median Hospital Inpatient & Adult ICU Occupancy (%)", yaxis_title="Occupancy (%)", height=360)
        st.plotly_chart(fig_occ, use_container_width=True)

    with col2:
        fig_anom_t = go.Figure()
        fig_anom_t.add_trace(go.Scatter(x=wk_f["collection_week"], y=wk_f["cat1_operational"], name="Category 1: Operational", line=dict(color="#e15759", width=2)))
        fig_anom_t.add_trace(go.Scatter(x=wk_f["collection_week"], y=wk_f["cat2_reporting"], name="Category 2: Reporting", line=dict(color="#f28e2b", width=2)))
        fig_anom_t.update_layout(title="Weekly Operational vs. Reporting Anomaly Counts", yaxis_title="Flagged Hospitals", height=360)
        st.plotly_chart(fig_anom_t, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION D: HOSPITAL ANALYSIS
# ---------------------------------------------------------------------------
elif section == "D. Hospital Analysis":
    st.title("Facility-Level Historical Trends & Persistence Analysis (RQ4)")
    top_h = tables["top_hospitals"].copy()

    st.markdown("Select from the **Top 100 Ranked Hospitals** (ordered by recurring multi-method operational anomalies):")
    hosp_options = {
        f"{r.hospital_pk} | {r.hospital_name} ({r.state}) — {int(r.cat1_operational_weeks)} op wks, max streak {int(r.max_consecutive_op_weeks)}": str(r.hospital_pk)
        for r in top_h.itertuples()
    }
    selected_label = st.selectbox("Select Hospital", list(hosp_options.keys()))
    selected_pk = hosp_options[selected_label]

    row_meta = top_h[top_h["hospital_pk"].astype(str) == selected_pk].iloc[0]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("State / Subtype", f"{row_meta['state']} | {row_meta['hospital_subtype']}")
    m2.metric("Size Tier", row_meta["hospital_size_tier"])
    m3.metric("Operational Anomaly Wks", int(row_meta["cat1_operational_weeks"]))
    m4.metric("Max Consecutive Streak", f"{int(row_meta['max_consecutive_op_weeks'])} wks")
    m5.metric("Peak Robust Z-Score", f"{row_meta['peak_robust_z']:.2f}")

    h_ts = load_hospital_timeline(selected_pk)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_h1 = px.line(h_ts, x="collection_week", y="covid_adult_admissions", title="Weekly Confirmed Adult COVID-19 Admissions")
        cat1_pts = h_ts[h_ts["anomaly_category"] == "Category 1: Operational Anomaly"]
        fig_h1.add_trace(go.Scatter(x=cat1_pts["collection_week"], y=cat1_pts["covid_adult_admissions"], mode="markers", name="Cat 1 Operational Anomaly", marker=dict(color="red", size=8)))
        fig_h1.update_layout(height=360)
        st.plotly_chart(fig_h1, use_container_width=True)

    with col_b:
        fig_h2 = go.Figure()
        fig_h2.add_trace(go.Scatter(x=h_ts["collection_week"], y=h_ts["inpatient_occupancy_pct"], name="Inpatient Occ (%)", line=dict(color="#2ca02c")))
        fig_h2.add_trace(go.Scatter(x=h_ts["collection_week"], y=h_ts["icu_occupancy_pct"], name="Adult ICU Occ (%)", line=dict(color="#9467bd")))
        fig_h2.add_trace(go.Scatter(x=cat1_pts["collection_week"], y=cat1_pts["inpatient_occupancy_pct"], mode="markers", name="Cat 1 Anomaly", marker=dict(color="red", size=8)))
        fig_h2.update_layout(title="Inpatient & Adult ICU Occupancy History (%)", yaxis_title="Occupancy (%)", height=360)
        st.plotly_chart(fig_h2, use_container_width=True)

    st.subheader("Flagged Weeks for Selected Hospital")
    h_flagged = h_ts[h_ts["anomaly_category"] != "Normal"][[
        "collection_week", "anomaly_category", "covid_adult_admissions", "inpatient_occupancy_pct",
        "icu_occupancy_pct", "max_robust_z_score", "if_decision_score", "total_methods_agreed", "flag_explanation"
    ]]
    st.dataframe(h_flagged, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION E: ANOMALY EXPLORER
# ---------------------------------------------------------------------------
elif section == "E. Anomaly Explorer":
    st.title("Interactive Flagged-Record Explorer")
    st.markdown(f"Explore all **{len(df_flagged):,}** non-Normal hospital-week records with model scores and transparent flag explanations.")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cats = sorted(df_flagged["anomaly_category"].unique().tolist())
        sel_cats = st.multiselect("Anomaly Category", cats, default=["Category 1: Operational Anomaly", "Category 2: Reporting / Data-Quality Anomaly"])
    with f2:
        states = sorted(df_flagged["state"].unique().tolist())
        sel_states = st.multiselect("State (empty = all)", states, default=[])
    with f3:
        yrs = sorted(df_flagged["year"].unique().tolist())
        sel_yrs = st.multiselect("Year", yrs, default=yrs)
    with f4:
        min_z = st.slider("Min Max Robust Z-Score", 0.0, 20.0, 0.0, step=0.5)

    search_txt = st.text_input("Search Hospital Name, ID, or Explanation", "")

    sub = df_flagged[df_flagged["anomaly_category"].isin(sel_cats) & df_flagged["year"].isin(sel_yrs)]
    if sel_states:
        sub = sub[sub["state"].isin(sel_states)]
    if min_z > 0:
        sub = sub[sub["max_robust_z_score"].fillna(0) >= min_z]
    if search_txt.strip():
        q = search_txt.strip().lower()
        sub = sub[
            sub["hospital_pk"].astype(str).str.lower().str.contains(q)
            | sub["hospital_name"].astype(str).str.lower().str.contains(q)
            | sub["flag_explanation"].astype(str).str.lower().str.contains(q)
        ]

    st.write(f"Matching flagged records: **{len(sub):,}** (showing top 500 ordered by methods agreed & Robust Z-Score)")
    display_cols = [
        "hospital_pk", "hospital_name", "state", "hospital_subtype", "collection_week",
        "anomaly_category", "total_methods_agreed", "covid_adult_admissions",
        "inpatient_occupancy_pct", "icu_occupancy_pct", "max_robust_z_score",
        "if_decision_score", "flag_explanation"
    ]
    st.dataframe(
        sub.sort_values(["total_methods_agreed", "max_robust_z_score"], ascending=[False, False])[display_cols].head(500),
        use_container_width=True,
        height=480,
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# SECTION F: MODEL COMPARISON & VALIDATION
# ---------------------------------------------------------------------------
elif section == "F. Model Comparison & Validation":
    st.title("Model Comparison, Synthetic Validation & Sensitivity Analysis")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ML Model Configurations & Runtime Benchmarks")
        st.dataframe(tables["model_config"], use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Method Comparison (Stratified 50,001 Sample)")
        st.dataframe(tables["model_comparison"], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Controlled Synthetic Anomaly Validation (20,000 Clean Hospital-Weeks)")
    st.caption(
        "Measures detector sensitivity (recall %) to artificially injected shocks; does not represent accuracy on verified real-world ground truth."
    )
    synth = tables["synthetic_val"].copy()
    synth["label"] = synth["scenario"] + " — " + synth["magnitude"]
    fig_synth = go.Figure()
    fig_synth.add_trace(go.Bar(name="Temporal Robust Z (>3.5)", x=synth["label"], y=synth["temporal_robust_z_recall_pct"], marker_color="#1f77b4"))
    fig_synth.add_trace(go.Bar(name="Isolation Forest (2%)", x=synth["label"], y=synth["isolation_forest_recall_pct"], marker_color="#ff7f0e"))
    fig_synth.add_trace(go.Bar(name="Hybrid (Temporal OR IF)", x=synth["label"], y=synth["combined_hybrid_recall_pct"], marker_color="#2ca02c"))
    fig_synth.update_layout(barmode="group", yaxis_title="Detection Sensitivity / Recall (%)", yaxis_range=[0, 108], height=420)
    st.plotly_chart(fig_synth, use_container_width=True)

    st.subheader("Threshold Sensitivity Analysis")
    st.dataframe(tables["sensitivity"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION G: ADVANCED ANOMALY INSIGHTS (NOTEBOOK 08)
# ---------------------------------------------------------------------------
elif section == "G. Advanced Anomaly Insights":
    st.title("Advanced Anomaly Insights (Deep-Dive Extensions)")
    st.markdown(
        "Four deeper operational and epidemiological anomaly analyses built in **Notebook 08** using "
        "additional verified columns from the 94-column HHS dataset."
    )

    if "adv_drivers" not in tables:
        st.warning("Advanced insight tables not found. Run `notebooks/08_advanced_anomaly_insights.ipynb` first.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Demand vs. Staffing Contraction",
        "2. ED Early-Warning Lead-Lag",
        "3. COVID + Influenza Compound Surges",
        "4. County Saturation & Metro vs. Rural",
    ])

    # --- Tab 1: Demand vs. Staffing Contraction ---
    with tab1:
        st.subheader("Decomposing High-Occupancy (>=80%) Category 1 Anomalies")
        st.caption(
            "Separates occupancy spikes caused by rising patient volume (numerator surge) from those caused by "
            "sudden drops in staffed beds (denominator contraction, e.g., nurse staffing shortages or wing closures)."
        )
        drv = tables["adv_drivers"]
        supply_row = drv[drv["occupancy_anomaly_driver"].str.contains("Supply")].iloc[0]
        comp_row = drv[drv["occupancy_anomaly_driver"].str.contains("Compound")].iloc[0]
        dem_row = drv[drv["occupancy_anomaly_driver"].str.contains("Demand")].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Demand-Driven Surges", f"{int(dem_row['hospital_weeks']):,}", f"{dem_row['share_pct']}%")
        k2.metric("Supply/Staffing Contractions", f"{int(supply_row['hospital_weeks']):,}", f"{supply_row['share_pct']}%")
        k3.metric("Compound (Surge + Drop)", f"{int(comp_row['hospital_weeks']):,}", f"{comp_row['share_pct']}%")
        k4.metric("Median Staffed-Bed Drop (Supply)", f"{supply_row['median_staffed_beds_chg_pct']:.1f}%", f"Occ: {supply_row['median_inpatient_occ_pct']:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            fig_d = px.bar(
                drv.sort_values("hospital_weeks"),
                x="hospital_weeks",
                y="occupancy_anomaly_driver",
                orientation="h",
                text="share_pct",
                color="occupancy_anomaly_driver",
                title="High-Occupancy Anomaly Drivers (Hospital-Weeks)",
                labels={"hospital_weeks": "Hospital-Weeks", "occupancy_anomaly_driver": ""},
            )
            fig_d.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_d.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_d, use_container_width=True)

        with c2:
            yr_df = tables["adv_drivers_yearly"].copy()
            fig_dy = px.bar(
                yr_df,
                x="year",
                y="hospital_weeks",
                color="occupancy_anomaly_driver",
                barmode="stack",
                title="Annual Evolution of Occupancy Anomaly Drivers (2020–2024)",
                labels={"year": "Year", "hospital_weeks": "Hospital-Weeks", "occupancy_anomaly_driver": "Driver"},
            )
            fig_dy.update_layout(height=380)
            st.plotly_chart(fig_dy, use_container_width=True)

        st.dataframe(drv, use_container_width=True, hide_index=True)

    # --- Tab 2: ED Early-Warning Lead-Lag ---
    with tab2:
        st.subheader("Emergency Department (ED) Visits as a 1–2 Week Early-Warning Signal")
        lift = tables["adv_ed_lift"]
        lag = tables["adv_ed_lag"]

        m1, m2, m3 = st.columns(3)
        m1.metric("ED Spike Events Analyzed", f"{int(lift['ed_spike_events_n'].iloc[0]):,}")
        m2.metric("Next-Week (t+1) Risk Lift", f"{lift.iloc[1]['risk_lift_ratio']:.2f}x", f"{lift.iloc[1]['cat1_rate_after_ed_spike_pct']:.2f}% vs {lift.iloc[1]['baseline_cat1_rate_pct']:.2f}%")
        m3.metric("Two-Week (t+2) Risk Lift", f"{lift.iloc[2]['risk_lift_ratio']:.2f}x", f"{lift.iloc[2]['cat1_rate_after_ed_spike_pct']:.2f}% vs {lift.iloc[2]['baseline_cat1_rate_pct']:.2f}%")

        c1, c2 = st.columns(2)
        with c1:
            fig_lag = go.Figure()
            fig_lag.add_trace(go.Scatter(x=lag["ed_lead_weeks"], y=lag["corr_with_covid_admissions"], mode="lines+markers", name="vs. COVID Admissions"))
            fig_lag.add_trace(go.Scatter(x=lag["ed_lead_weeks"], y=lag["corr_with_cat1_anomalies"], mode="lines+markers", name="vs. Cat 1 Anomalies"))
            fig_lag.add_vline(x=0, line_dash="dash", line_color="gray")
            fig_lag.update_layout(title="National Lead-Lag Correlation (Positive = ED Leads)", xaxis_title="ED Lead (Weeks)", yaxis_title="Pearson r", height=380)
            st.plotly_chart(fig_lag, use_container_width=True)

        with c2:
            fig_lift = go.Figure()
            fig_lift.add_trace(go.Bar(name="Panel Baseline (%)", x=lift["horizon"], y=lift["baseline_cat1_rate_pct"], marker_color="#aec7e8"))
            fig_lift.add_trace(go.Bar(name="After Facility ED Spike (%)", x=lift["horizon"], y=lift["cat1_rate_after_ed_spike_pct"], marker_color="#d62728"))
            fig_lift.update_layout(barmode="group", title="Category 1 Operational Anomaly Probability After ED Spike", yaxis_title="Probability (%)", height=380)
            st.plotly_chart(fig_lift, use_container_width=True)

        st.dataframe(lift, use_container_width=True, hide_index=True)

    # --- Tab 3: COVID + Influenza Compound Surges ---
    with tab3:
        st.subheader("Compound Respiratory ('Tripledemic') Surges: COVID-19 + Influenza")
        rw = tables["adv_resp_weekly"]
        rw_sub = rw[rw["collection_week"] >= "2021-10-01"]
        reg = tables["adv_resp_regime"]

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=rw_sub["collection_week"], y=rw_sub["nat_covid_inpatient_avg"], name="COVID-19 Adult Inpatient (Daily Avg)", line=dict(color="#1f77b4", width=2)))
        fig_r.add_trace(go.Scatter(x=rw_sub["collection_week"], y=rw_sub["nat_flu_inpatient_avg"], name="Influenza Inpatient (Daily Avg)", line=dict(color="#ff7f0e", width=2), fill="tozeroy"))
        fig_r.update_layout(title="National COVID-19 vs. Influenza Inpatient Co-Circulation (Oct 2021 – Feb 2024)", yaxis_title="Daily Average Hospitalized Patients", height=380)
        st.plotly_chart(fig_r, use_container_width=True)

        c1, c2 = st.columns([1.15, 1])
        with c1:
            fig_reg = go.Figure()
            fig_reg.add_trace(go.Bar(name="Median Inpatient Occ (%)", y=reg["respiratory_regime"], x=reg["median_inpatient_occ_pct"], orientation="h", marker_color="#2ca02c"))
            fig_reg.add_trace(go.Bar(name="Median Adult ICU Occ (%)", y=reg["respiratory_regime"], x=reg["median_icu_occ_pct"], orientation="h", marker_color="#d62728"))
            fig_reg.update_layout(barmode="group", title="Occupancy Under Compound vs. Single-Pathogen Regimes", xaxis_title="Median Occupancy (%)", height=360)
            st.plotly_chart(fig_reg, use_container_width=True)
        with c2:
            st.markdown("**Respiratory Regime Summary (Oct 2021 – Feb 2024)**")
            st.dataframe(reg, use_container_width=True, hide_index=True)

    # --- Tab 4: County Saturation & Metro vs. Rural ---
    with tab4:
        st.subheader("County-Level Simultaneous Saturation & Metro vs. Rural Spillover")
        csat = tables["adv_county_sat"]
        mr = tables["adv_metro_rural"]

        s1, s2, s3 = st.columns(3)
        s1.metric("Unique Saturated Counties", f"{len(csat):,}")
        s2.metric("Total County Saturation Weeks", f"{int(csat['saturation_weeks'].sum()):,}")
        s3.metric("Top County Saturation Weeks", f"{int(csat['saturation_weeks'].max())} wks", f"FIPS {csat.iloc[0]['fips_code']} ({csat.iloc[0]['state']})")

        c1, c2 = st.columns(2)
        with c1:
            mr_plot = mr.copy()
            mr_plot["Setting"] = mr_plot["is_metro_micro"].map({True: "Metro / Micro", False: "Rural (Non-Metro)"})
            fig_mr = px.line(
                mr_plot,
                x="collection_week",
                y="cat1_rate_pct",
                color="Setting",
                title="Metro/Micro vs. Rural Category 1 Operational Anomaly Rate (%)",
                labels={"collection_week": "Collection Week", "cat1_rate_pct": "Operational Anomaly Rate (%)"},
            )
            fig_mr.update_layout(height=390)
            st.plotly_chart(fig_mr, use_container_width=True)

        with c2:
            top15_c = csat.head(15).copy()
            top15_c["county"] = "FIPS " + top15_c["fips_code"].astype(str) + " (" + top15_c["state"] + ")"
            fig_cs = px.bar(
                top15_c.iloc[::-1],
                x="saturation_weeks",
                y="county",
                orientation="h",
                color="median_occ_during_saturation",
                color_continuous_scale="Reds",
                title="Top 15 Counties by Simultaneous Multi-Hospital Saturation Weeks",
                labels={"saturation_weeks": "Saturation Weeks", "county": "", "median_occ_during_saturation": "Median Occ %"},
            )
            fig_cs.update_layout(height=390)
            st.plotly_chart(fig_cs, use_container_width=True)

        st.markdown("**Searchable County Saturation Table (All 342 Affected Counties)**")
        st_filter = st.multiselect("Filter by State", sorted(csat["state"].unique().tolist()), default=[])
        csat_show = csat[csat["state"].isin(st_filter)] if st_filter else csat
        st.dataframe(csat_show, use_container_width=True, height=340, hide_index=True)
