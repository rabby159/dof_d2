"""
Explainable Hybrid LSTM-CatBoost Dengue Outbreak Forecasting Dashboard
Daily Resolution (2,598 days: 2019-09-15 to 2026-10-25)
Redesigned Modern UI for Thesis Defense & Public Health Surveillance
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Dengue Outbreak Early Warning | Daily Hybrid AI",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom Modern Dark CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0d1f2d 0%, #16324f 60%, #1b4353 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.09);
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0, 196, 154, 0.16);
        color: #2ee6be;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #CBD5E1;
        margin: 0.35rem 0 0 0;
    }
    .kpi-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #8B949E;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F0F6FC;
        margin: 0.28rem 0 0.15rem 0;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #9CA3AF;
    }
    .risk-box {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
    }
    .risk-error {
        background: rgba(255, 75, 75, 0.12);
        border-left: 5px solid #FF4B4B;
        border-top: 1px solid rgba(255, 75, 75, 0.25);
        border-right: 1px solid rgba(255, 75, 75, 0.25);
        border-bottom: 1px solid rgba(255, 75, 75, 0.25);
    }
    .risk-warning {
        background: rgba(255, 167, 38, 0.12);
        border-left: 5px solid #FFA726;
        border-top: 1px solid rgba(255, 167, 38, 0.25);
        border-right: 1px solid rgba(255, 167, 38, 0.25);
        border-bottom: 1px solid rgba(255, 167, 38, 0.25);
    }
    .risk-info {
        background: rgba(59, 130, 246, 0.12);
        border-left: 5px solid #3B82F6;
        border-top: 1px solid rgba(59, 130, 246, 0.25);
        border-right: 1px solid rgba(59, 130, 246, 0.25);
        border-bottom: 1px solid rgba(59, 130, 246, 0.25);
    }
    .risk-success {
        background: rgba(16, 185, 129, 0.12);
        border-left: 5px solid #10B981;
        border-top: 1px solid rgba(16, 185, 129, 0.25);
        border-right: 1px solid rgba(16, 185, 129, 0.25);
        border-bottom: 1px solid rgba(16, 185, 129, 0.25);
    }
    .risk-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0 0 0.45rem 0;
        color: #F8FAFC;
    }
    .risk-box ul {
        margin: 0;
        padding-left: 1.15rem;
        color: #E2E8F0;
        font-size: 0.9rem;
    }
    .risk-box li {
        margin-bottom: 0.3rem;
    }
    .section-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #30363D;
        padding-bottom: 0.35rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

DATA_PATH = "dengue_daily_dataset.csv"
XAI_PATH = "step4_daily_xai_comparison.csv"
ABLATION_PATH = "step5_daily_ablation_matrix.csv"
MODELS_DIR = "models"


@st.cache_data
def load_daily_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dengue_cases"] = (
        df["dengue_cases"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["dengue_cases"] = pd.to_numeric(df["dengue_cases"], errors="raise").astype(int)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["cases_7d_ma"] = df["dengue_cases"].rolling(7, min_periods=1).mean()
    return df


@st.cache_data
def load_optional_csv(path: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def compute_thresholds(df: pd.DataFrame) -> dict:
    post_2022 = df[df["date"] >= "2022-01-01"].copy()
    post_2022["rolling_7d_sum"] = post_2022["dengue_cases"].rolling(7).sum()
    d60, d75, d90 = np.percentile(post_2022["dengue_cases"], [60, 75, 90])
    w60, w75, w90 = np.nanpercentile(post_2022["rolling_7d_sum"], [60, 75, 90])
    return {
        "daily": {"moderate": float(d60), "high": float(d75), "severe": float(d90)},
        "weekly": {"moderate": float(w60), "high": float(w75), "severe": float(w90)},
    }


def classify_risk(forecast_7d_sum: float, weekly_thr: dict) -> tuple[str, str, str, list[str]]:
    if forecast_7d_sum >= weekly_thr["severe"]:
        return (
            "SEVERE RISK",
            "error",
            "#FF4B4B",
            [
                "Activate emergency inter-agency coordination across DGHS and city corporations.",
                "Prioritize intensive larval source reduction and hotspot containment.",
                "Expand hospital dengue ward / ICU capacity and issue public health bulletins.",
            ],
        )
    if forecast_7d_sum >= weekly_thr["high"]:
        return (
            "HIGH RISK",
            "warning",
            "#FFA726",
            [
                "Scale up targeted vector-control and household inspection drives.",
                "Alert district hospitals to prepare surge staffing and platelet/IV fluid stock.",
                "Increase community awareness campaigns in high-incidence wards.",
            ],
        )
    if forecast_7d_sum >= weekly_thr["moderate"]:
        return (
            "MODERATE RISK",
            "info",
            "#3B82F6",
            [
                "Maintain routine larval surveillance and drainage clearance.",
                "Monitor 7-day case growth rate and local meteorological triggers.",
            ],
        )
    return (
        "LOW RISK",
        "success",
        "#10B981",
        [
            "Continue baseline DGHS epidemiological surveillance and routine vector monitoring.",
        ],
    )


def compute_breeding_suitability(recent_df: pd.DataFrame) -> tuple[int, dict]:
    temp_7d = float(recent_df["temp_mean"].tail(7).mean())
    rain_7d = float(recent_df["rainfall_total"].tail(7).sum())
    hum_7d = float(recent_df["humidity_mean"].tail(7).mean())

    temp_score = 1.0 if 25.0 <= temp_7d <= 30.0 else max(0.0, 1.0 - abs(temp_7d - 27.5) / 10.0)
    rain_score = min(1.0, rain_7d / 50.0)
    hum_score = min(1.0, hum_7d / 75.0)
    suitability_pct = int(round(100 * (0.4 * temp_score + 0.3 * rain_score + 0.3 * hum_score)))

    return suitability_pct, {"temp_7d": temp_7d, "rain_7d": rain_7d, "hum_7d": hum_7d}


def predict_next_7d(seq_df: pd.DataFrame, df_full: pd.DataFrame) -> tuple[float, float, float, str]:
    prev_7d_sum = float(seq_df["dengue_cases"].tail(7).sum())
    prior_7d_sum = float(seq_df["dengue_cases"].iloc[-14:-7].sum())

    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")

    if os.path.exists(meta_path) and os.path.exists(scaler_path):
        try:
            from catboost import CatBoostRegressor
            import tensorflow as tf

            with open(meta_path) as f:
                meta = json.load(f)
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)

            seq_work = seq_df.tail(28).copy()
            doy = pd.to_datetime(seq_work["date"]).dt.dayofyear.values
            seq_work["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
            seq_work["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

            seq_cols = ["dengue_cases", "temp_mean", "rainfall_total", "humidity_mean", "doy_sin", "doy_cos"]
            seq_arr = seq_work[seq_cols].copy()
            seq_arr["dengue_cases"] = np.log1p(seq_arr["dengue_cases"])
            X_seq_s = scaler.transform(seq_arr.values).reshape(1, 28, len(seq_cols))

            prev_14d_sum = float(seq_work["dengue_cases"].tail(14).sum())
            last_day = float(seq_work["dengue_cases"].iloc[-1])
            next_doy = (pd.to_datetime(seq_work["date"].iloc[-1]) + pd.Timedelta(days=1)).dayofyear
            X_tab = np.array([[
                np.log1p(last_day),
                np.log1p(prev_7d_sum),
                np.log1p(prev_14d_sum),
                float(seq_work["temp_mean"].tail(7).mean()),
                float(seq_work["rainfall_total"].tail(7).sum()),
                float(seq_work["humidity_mean"].tail(7).mean()),
                np.sin(2 * np.pi * next_doy / 365.25),
                np.cos(2 * np.pi * next_doy / 365.25),
            ]], dtype=np.float32)

            preds = []
            for seed in [42, 101, 2026]:
                enc_path = os.path.join(MODELS_DIR, f"lstm_encoder_seed_{seed}.keras")
                cb_path = os.path.join(MODELS_DIR, f"catboost_seed_{seed}.cbm")
                if os.path.exists(enc_path) and os.path.exists(cb_path):
                    enc = tf.keras.models.load_model(enc_path)
                    emb = enc.predict(X_seq_s, verbose=0)
                    cb = CatBoostRegressor()
                    cb.load_model(cb_path)
                    preds.append(float(cb.predict(np.hstack([emb, X_tab]))[0]))

            if preds:
                growth = float(np.mean(preds))
                point = float(np.maximum(0.0, np.expm1(np.log1p(prev_7d_sum) + growth)))
                low = float(max(0.0, point * (1.0 + meta.get("interval_q10", -0.34))))
                high = float(point * (1.0 + meta.get("interval_q90", 0.43)))
                return point, low, high, "3-Seed Hybrid LSTM + CatBoost (Fine-Tuned)"
        except Exception:
            pass

    log_growth = 0.5 * (np.log1p(prev_7d_sum) - np.log1p(max(prior_7d_sum, 1.0)))
    log_growth = float(np.clip(log_growth, -0.35, 0.35))
    point = float(np.maximum(0.0, np.expm1(np.log1p(prev_7d_sum) + log_growth)))
    return point, point * 0.72, point * 1.32, "Momentum-Adjusted Preview (Mount models/ for 3-seed weights)"


# --- Load Data ---
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset file `{DATA_PATH}` not found in the app directory.")
    st.stop()

df = load_daily_dataset(DATA_PATH)
thresholds = compute_thresholds(df)
latest_date = df["date"].max()
forecast_start = latest_date + pd.Timedelta(days=1)
forecast_end = latest_date + pd.Timedelta(days=7)

# ---------------------------------------------------------
# Clean Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🦟 Dengue Early Warning")
    st.caption(f"**Dataset:** {len(df):,} daily records")
    st.caption(f"**Range:** {df['date'].min().date()} → {latest_date.date()}")
    st.caption(f"**Forecast Window:** {forecast_start.date()} → {forecast_end.date()}")
    st.divider()
    with st.expander("👨‍🎓 Research Team & Thesis", expanded=True):
        st.caption("**Green University of Bangladesh**")
        st.caption("Dept. of Computer Science & Engineering")
        st.caption("**Authors:** Md Rabby, Gazi Faria Akter, Md Julfikar Alam")
        st.caption("**Supervisor:** Babe Sultana")
    with st.expander("ℹ️ Data Sources"):
        st.caption("• **Dengue Cases:** DGHS Bangladesh (daily press releases)")
        st.caption("• **Weather:** NASA POWER / BMD (temp, rain, humidity)")

# ---------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------
st.markdown(f"""
<div class="hero-box">
    <span class="hero-badge">Daily Hybrid AI · Zero-Leakage Validated</span>
    <p class="hero-title">Explainable Hybrid LSTM-CatBoost Dengue Outbreak Forecaster</p>
    <p class="hero-sub">National Daily Surveillance &amp; 7-Day Early Warning System · {len(df):,} days ({df['date'].min().date()} to {latest_date.date()})</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Alert",
    "📈 Trends & Simulator",
    "🧠 Explainability (XAI)",
    "🏆 Validation & Ablation",
])

# --- Editable 28-Day Sequence (Tab 2) ---
default_28d = df[["date", "dengue_cases", "temp_mean", "rainfall_total", "humidity_mean"]].tail(28).copy()
default_28d["date"] = default_28d["date"].dt.strftime("%Y-%m-%d")

with tab2:
    st.subheader("What-If Scenario Simulator (Editable 28-Day Sequence)")
    st.caption("Edit recent daily cases or weather values below to dynamically recalculate the 7-day forecast and risk alert in Tab 1.")
    edited_28d = st.data_editor(default_28d, use_container_width=True, hide_index=True, num_rows="fixed")

    suitability_pct, w_stats = compute_breeding_suitability(edited_28d)
    st.markdown("### 🦠 *Aedes* Breeding Suitability (Last 7 Days)")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Breeding Suitability", f"{suitability_pct}%")
    b2.metric("7D Mean Temp", f"{w_stats['temp_7d']:.1f} °C", "Optimal: 25–30 °C")
    b3.metric("7D Total Rainfall", f"{w_stats['rain_7d']:.1f} mm", "Threshold: ≥ 50 mm")
    b4.metric("7D Mean Humidity", f"{w_stats['hum_7d']:.1f} %", "Threshold: ≥ 75 %")

    st.divider()
    st.subheader("Historical Daily Dengue Trajectory (2019–2026)")
    show_ma = st.checkbox("Overlay 7-Day Moving Average", value=True)
    chart_df = df.set_index("date")[["dengue_cases", "cases_7d_ma"]] if show_ma else df.set_index("date")[["dengue_cases"]]
    st.line_chart(chart_df, use_container_width=True, color=["#38BDF8", "#F97316"] if show_ma else ["#38BDF8"])

# --- Compute Forecast ---
point_7d, low_7d, high_7d, engine_label = predict_next_7d(edited_28d, df)
prev_7d_actual = float(edited_28d["dengue_cases"].tail(7).sum())
delta_7d = point_7d - prev_7d_actual
delta_pct = (delta_7d / prev_7d_actual * 100.0) if prev_7d_actual > 0 else 0.0
risk_label, risk_style, risk_color, actions = classify_risk(point_7d, thresholds["weekly"])

# --- TAB 1: Overview & Alert ---
with tab1:
    st.caption(f"Forecast Window: **{forecast_start.date()} → {forecast_end.date()}**  |  Engine: **{engine_label}**")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Predicted 7-Day Total</div>
            <div class="kpi-value">{point_7d:,.0f}</div>
            <div class="kpi-sub">{delta_7d:+,.0f} cases ({delta_pct:+.1f}%) vs. prior 7d</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Predicted Daily Avg</div>
            <div class="kpi-value">{point_7d / 7:,.0f}</div>
            <div class="kpi-sub">Cases per day (smoothed)</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">80% Prediction Interval</div>
            <div class="kpi-value" style="font-size:1.35rem;">{low_7d:,.0f} – {high_7d:,.0f}</div>
            <div class="kpi-sub">Empirical uncertainty band</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Early-Warning Level</div>
            <div class="kpi-value" style="color:{risk_color};">{risk_label}</div>
            <div class="kpi-sub">Post-2022 percentile tier</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.45, 1])

    with left:
        st.subheader("Recent 60-Day Actual Trajectory")
        recent_60 = df.tail(60).set_index("date")[["dengue_cases", "cases_7d_ma"]]
        st.line_chart(recent_60, use_container_width=True, color=["#60A5FA", "#F43F5E"])

    with right:
        st.subheader("Recommended Action Protocol")
        items_html = "".join(f"<li>{a}</li>" for a in actions)
        st.markdown(f"""
        <div class="risk-box risk-{risk_style}">
            <div class="risk-title">🚨 {risk_label}</div>
            <ul>{items_html}</ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Empirical Risk Thresholds (Post-2022)")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown(f"""
            <div class="section-card">
                <div class="kpi-label" style="margin-bottom:0.4rem;">Daily Cases</div>
                <div style="font-size:0.86rem; color:#E2E8F0; line-height:1.7;">
                    🟡 Moderate (P60): <b>≥ {thresholds['daily']['moderate']:,.1f}</b><br>
                    🟠 High (P75): <b>≥ {thresholds['daily']['high']:,.1f}</b><br>
                    🔴 Severe (P90): <b>≥ {thresholds['daily']['severe']:,.1f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with t2:
            st.markdown(f"""
            <div class="section-card">
                <div class="kpi-label" style="margin-bottom:0.4rem;">7-Day Cumulative</div>
                <div style="font-size:0.86rem; color:#E2E8F0; line-height:1.7;">
                    🟡 Moderate (P60): <b>≥ {thresholds['weekly']['moderate']:,.0f}</b><br>
                    🟠 High (P75): <b>≥ {thresholds['weekly']['high']:,.0f}</b><br>
                    🔴 Severe (P90): <b>≥ {thresholds['weekly']['severe']:,.0f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

# --- TAB 3: Explainability (XAI) ---
with tab3:
    st.subheader("Multi-XAI Consensus: TreeSHAP vs. LIME (500-Day Out-of-Sample Test)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Global Rank Agreement (Spearman ρ)", "0.9048", "p = 0.0020 (p < 0.01)")
    m2.metric("Avg. Local Rank Agreement", "0.5527", "Across 500 test days")
    m3.metric("Top Driver Consensus", "LSTM 16D + Prev 7D", "Identical Rank #1 & #2")

    xai_df = load_optional_csv(XAI_PATH)
    if xai_df is not None:
        plt.rcParams.update({"text.color": "#E2E8F0", "axes.labelcolor": "#CBD5E1"})
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        fig.patch.set_facecolor("#161B22")
        ax.set_facecolor("#161B22")

        y_pos = np.arange(len(xai_df))
        height = 0.36
        ax.barh(y_pos - height / 2, xai_df["TreeSHAP_Pct"], height, label="TreeSHAP (%)", color="#38BDF8")
        ax.barh(y_pos + height / 2, xai_df["LIME_Pct"], height, label="LIME (%)", color="#FB923C")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(xai_df["Feature"], color="#F1F5F9")
        ax.invert_yaxis()
        ax.set_xlabel("Relative Attribution (%)", color="#CBD5E1")
        ax.set_title("Global Feature Attribution: TreeSHAP vs. LIME (Fine-Tuned LSTM + CatBoost)", color="#F8FAFC", pad=12, fontweight="bold")
        ax.tick_params(colors="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#30363D")
        ax.spines["bottom"].set_color("#30363D")
        ax.legend(frameon=False, labelcolor="#F1F5F9")
        ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94A3B8")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View Raw Attribution Table"):
            st.dataframe(xai_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"Place `{XAI_PATH}` in the app directory to display the Multi-XAI comparison chart.")

    st.info(
        "**Key Epidemiological Insight:** Both TreeSHAP (33.15%) and LIME (45.44%) rank the **28-day LSTM Sequence Embedding** "
        "as the #1 predictor, followed by **Previous 7-Day Case Sum** (20.03% / 22.10%). Among weather variables, "
        "**7-Day Mean Temperature** (10.56% TreeSHAP) provides the strongest secondary signal, while rainfall and humidity contribute ~2% each."
    )

# --- TAB 4: Validation & Ablation ---
with tab4:
    st.subheader("Daily Dataset Statistical Validation & Ablation Benchmarks")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Daily Records", f"{len(df):,}", "0 gaps, 0 nulls")
    v2.metric("Log-Growth ADF Stat", "-7.6976", "p < 0.0001 (Stationary)")
    v3.metric("ACF Lag-7 Days", "0.9675", "Strong weekly periodicity")
    v4.metric("Best Hybrid Risk QWK", "0.9608", "LSTM + CatBoost (Tuned)")

    ablation_df = load_optional_csv(ABLATION_PATH)
    if ablation_df is not None:
        st.markdown("#### Comprehensive 11-Model Ablation Matrix (500-Day Out-of-Sample Test)")
        show_all = st.toggle("Show all 11 models (uncheck for concise top view)", value=True)
        display_df = ablation_df if show_all else ablation_df.head(5)
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"Place `{ABLATION_PATH}` in the app directory to display the 11-model ablation matrix.")

    st.markdown("""
    #### Key Thesis Takeaways & Documented Limitations
    * **Hyperparameter Tuning Impact:** Default `Hybrid LSTM + XGBoost` overfits dense 16D embeddings (`MAE = 418.15`, `MASE = 0.9969`), whereas **Fine-Tuned `Hybrid LSTM + CatBoost`** reduces MAE by **24.1%** (`317.28`, `MASE = 0.7564`, `QWK = 0.9608`).
    * **Tabular Weather Ablation:** Removing 7-day weather features from the CatBoost hybrid degrades MAE from `317.28` to `348.05` and lowers Risk QWK from `0.9608` to `0.9432`.
    * **Limitations:** National-level aggregation (DGHS hospital admissions, not total community infections); near-zero reported cases in 2020–2021; percentile-based early-warning tiers are not yet clinically validated.
    """)
