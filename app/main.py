import json
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="FieldScope | Semiconductor Reliability Dashboard",
    layout="wide",
)

DB_PATH = Path("data/processed/fieldscope.duckdb")
PROC_DIR = Path("data/processed")


@st.cache_data
def load_artifacts():
    metrics = json.loads((PROC_DIR / "metrics.json").read_text())
    miss_df = pd.read_parquet(PROC_DIR / "vendor_missingness.parquet")
    eval_df = pd.read_parquet(PROC_DIR / "eval_comparison.parquet")
    shap_df = pd.read_parquet(PROC_DIR / "shap_importance.parquet")
    risk_df = pd.read_parquet(PROC_DIR / "latest_risk_scores.parquet")
    return metrics, miss_df, eval_df, shap_df, risk_df


@st.cache_data
def load_overview_from_db():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    daily_df = con.execute("""
        SELECT
            log_date,
            COUNT(*) AS active_drives,
            SUM(failure) AS failures,
            ROUND(SUM(failure) * 100.0 / COUNT(*), 5) AS daily_fail_pct
        FROM drive_logs
        GROUP BY log_date
        ORDER BY log_date;
    """).df()

    afr_df = con.execute("""
        SELECT
            model,
            COUNT(DISTINCT serial_number) AS unique_drives,
            SUM(failure) AS failures,
            ROUND((SUM(failure) * 1.0 / COUNT(*)) * 365 * 100, 2) AS afr_pct
        FROM drive_logs
        GROUP BY model
        HAVING COUNT(DISTINCT serial_number) >= 1000 AND SUM(failure) > 0
        ORDER BY afr_pct DESC
        LIMIT 12;
    """).df()
    con.close()
    return daily_df, afr_df


metrics, miss_df, eval_df, shap_df, risk_df = load_artifacts()
daily_df, afr_df = load_overview_from_db()

# Header
st.title("FieldScope — Field Failure Scoping & Root Cause Dashboard")
st.caption(
    f"Data source: Backblaze Drive Stats | Feature Window: {metrics['feat_window']} → "
    f"Prediction Window: {metrics['target_window']}"
)

# KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Evaluated Drives", f"{metrics['n_drives_eval']:,}")
c2.metric("Actual 7-Day Failures", f"{metrics['n_failures_eval']:,}")
c3.metric("OOF ROC-AUC", f"{metrics['roc_auc']:.4f}")
c4.metric("Top 2% Capture Rate", "70.7%", delta="-71.8% inspection volume")

tab1, tab2, tab3 = st.tabs([
    "Monitoring Overview (SPC/AFR)",
    "Affected Population Scoping",
    "Model Evaluation & Root Cause (XAI/Audit)",
])

# ---------------------------------------------------------
# Tab 1: Monitoring Overview
# ---------------------------------------------------------
with tab1:
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Daily Failure Rate Trend (SPC p-Chart Concept)")
        mean_rate = daily_df["daily_fail_pct"].mean()
        std_rate = daily_df["daily_fail_pct"].std(ddof=1)
        ucl = mean_rate + 3 * std_rate
        lcl = max(0, mean_rate - 3 * std_rate)

        fig_spc = go.Figure()
        fig_spc.add_trace(go.Scatter(
            x=daily_df["log_date"], y=daily_df["daily_fail_pct"],
            mode="lines+markers", name="Daily Failure Rate (%)"
        ))
        fig_spc.add_hline(y=mean_rate, line_dash="dash", line_color="green", annotation_text="CL (Mean)")
        fig_spc.add_hline(y=ucl, line_dash="dot", line_color="red", annotation_text="UCL (+3σ)")
        fig_spc.add_hline(y=lcl, line_dash="dot", line_color="gray", annotation_text="LCL")
        fig_spc.update_layout(
            xaxis_title="Date",
            yaxis_title="Failure Rate (%)",
            height=360,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_spc, use_container_width=True)

    with col_r:
        st.subheader("Top 12 Models by Annualized Failure Rate (AFR %)")
        fig_afr = px.bar(
            afr_df.sort_values("afr_pct"),
            x="afr_pct", y="model", orientation="h",
            hover_data=["unique_drives", "failures"],
            labels={"afr_pct": "AFR (%)", "model": "Drive Model"},
        )
        fig_afr.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_afr, use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Population Scoping Tool
# ---------------------------------------------------------
with tab2:
    st.subheader("Real-Time Affected Population Scoping")
    st.write("Filter and extract high-risk serial numbers dynamically without writing manual SQL queries.")

    f1, f2, f3 = st.columns(3)
    with f1:
        vendors = sorted(risk_df["vendor"].dropna().unique().tolist())
        sel_vendors = st.multiselect("Vendor", vendors, default=vendors)
    with f2:
        top_pct = st.slider("Top Risk Percentile (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    with f3:
        min_smart5 = st.number_input("Min smart_5_raw (Reallocated Sectors)", min_value=0.0, value=0.0, step=1.0)

    filtered = risk_df[risk_df["vendor"].isin(sel_vendors)].copy()
    if min_smart5 > 0:
        filtered = filtered[filtered["smart_5_raw_last"].fillna(0) >= min_smart5]

    k = max(1, int(len(filtered) * (top_pct / 100.0)))
    scoped = filtered.sort_values("risk_prob", ascending=False).head(k)

    st.info(f"Matched Fleet: **{len(filtered):,} drives** → Extracted Top **{top_pct:.1f}% ({len(scoped):,} drives)**")

    display_cols = [
        "serial_number", "vendor", "model", "capacity_tb",
        "risk_prob", "smart_9_raw_last", "smart_5_raw_last",
        "smart_197_raw_last", "smart_187_raw_last", "smart_188_raw_last",
    ]
    st.dataframe(
        scoped[display_cols].rename(columns={"risk_prob": "7-Day Failure Prob"}),
        use_container_width=True,
        height=380,
    )

    csv_bytes = scoped[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scoped Risk List (CSV)",
        data=csv_bytes,
        file_name="fieldscope_at_risk_population.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------
# Tab 3: Model Evaluation, SHAP & Vendor Schema Audit
# ---------------------------------------------------------
with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Naive Rule vs. ML Budget Evaluation (OOF)")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Top 10 Failure Drivers (SHAP Feature Importance)")
        fig_shap = px.bar(
            shap_df.sort_values("mean_abs_shap"),
            x="mean_abs_shap", y="feature", orientation="h",
            labels={"mean_abs_shap": "Mean |SHAP| Impact", "feature": "Feature"},
        )
        fig_shap.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_shap, use_container_width=True)

    st.subheader("Vendor-Level SMART Schema Missingness Audit (%)")
    st.caption(
        "SMART telemetry availability varies by vendor (e.g., Toshiba and HGST do not report 187/188). "
        "Avoid naive zero-imputation or dropna to prevent learning vendor bias instead of failure signals."
    )
    st.dataframe(miss_df, use_container_width=True, hide_index=True)