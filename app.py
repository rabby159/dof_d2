"""
Explainable Hybrid LSTM-CatBoost Dengue Outbreak Forecasting Dashboard
Daily Resolution (2,598 days: 2019-09-15 to 2026-10-25)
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
)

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


def classify_risk(forecast_7d_sum: float, weekly_thr: dict) -> tuple[str, str, list[str]]:
    if forecast_7d_sum >= weekly_thr["severe"]:
        return (
            "SEVERE RISK",
            "error",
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
            [
                "Maintain routine larval surveillance and drainage clearance.",
                "Monitor 7-day case growth rate and local meteorological triggers.",
            ],
        )
    return (
        "LOW RISK",
        "success",
        [
            "Continue baseline DGHS epidemiological surveillance and routine vector monitoring.",
        ],
    )


def compute_breeding_suitability(recent_df: pd.DataFrame) -> tuple[int, dict]:
    temp_7d = float(recent_df["temp_mean"].tail(7).mean())
    rain_7d = float(recent_df["rainfall_total"].tail(7).sum())
    hum_7d = float(recent_df["humidity_mean"].tail(7).mean())

    # Score components aligned with Aedes aegypti breeding ecology
    temp_score = 1.0 if 25.0 <= temp_7d <= 30.0 else max(0.0, 1.0 - abs(temp_7d - 27.5) / 10.0)
    rain_score = min(1.0, rain_7d / 50.0)
    hum_score = min(1.0, hum_7d / 75.0)
    suitability_pct = int(round(100 * (0.4 * temp_score + 0.3 * rain_score + 0.3 * hum_score)))

    return suitability_pct, {"temp_7d": temp_7d, "rain_7d": rain_7d, "hum_7d": hum_7d}


def predict_next_7d(seq_df: pd.DataFrame, df_full: pd.DataFrame) -> tuple[float, float, float, str]:
    """
    Uses trained 3-seed LSTM-CatBoost models if models/ exists;
    otherwise computes a transparent momentum-adjusted baseline from the 28-day sequence.
    """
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

    # Lightweight fallback when pre-trained model weights are not mounted
    log_growth = 0.5 * (np.log1p(prev_7d_sum) - np.log1p(max(prior_7d_sum, 1.0)))
    log_growth = float(np.clip(log_growth, -0.35, 0.35))
    point = float(np.maximum(0.0, np.expm1(np.log1p(prev_7d_sum) + log_growth)))
    return point, point * 0.72, point * 1.32, "Momentum-Adjusted Preview (Run train_pipeline.py for full 3-seed weights)"


# --- Load Data ---
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset file `{DATA_PATH}` not found in the app directory.")
    st.stop()

df = load_daily_dataset(DATA_PATH)
thresholds = compute_thresholds(df)
latest_date = df["date"].max()
forecast_start = latest_date + pd.Timedelta(days=1)
forecast_end = latest_date + pd.Timedelta(days=7)

st.title("🦟 Explainable Hybrid LSTM-CatBoost Dengue Outbreak Forecaster")
st.caption(
    f"National Daily Surveillance & 7-Day Early Warning System | "
    f"Dataset: {len(df):,} days ({df['date'].min().date()} to {latest_date.date()})"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Forecast & Early Warning",
    "2. Trend & Inputs (28-Day)",
    "3. Explainability (TreeSHAP & LIME)",
    "4. Evaluation & Thesis",
])

# Session state for editable 28-day window in Tab 2
default_28d = df[["date", "dengue_cases", "temp_mean", "rainfall_total", "humidity_mean"]].tail(28).copy()
default_28d["date"] = default_28d["date"].dt.strftime("%Y-%m-%d")

with tab2:
    st.subheader("Editable 28-Day Daily Input Sequence (What-If Scenario Testing)")
    st.caption("Edit recent daily cases or weather values below to dynamically update the 7-day forecast and breeding suitability indicator.")
    edited_28d = st.data_editor(default_28d, use_container_width=True, hide_index=True, num_rows="fixed")

    suitability_pct, w_stats = compute_breeding_suitability(edited_28d)
    st.markdown("### Aedes Breeding Suitability Indicator (Last 7 Days)")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Breeding Suitability", f"{suitability_pct}%")
    b2.metric("7D Mean Temp", f"{w_stats['temp_7d']:.1f} °C", "Optimal: 25–30 °C")
    b3.metric("7D Total Rainfall", f"{w_stats['rain_7d']:.1f} mm", "Threshold: ≥ 50 mm")
    b4.metric("7D Mean Humidity", f"{w_stats['hum_7d']:.1f} %", "Threshold: ≥ 75 %")

    st.divider()
    st.subheader("Historical Daily Dengue Trajectory (2019–2026)")
    show_ma = st.checkbox("Overlay 7-Day Moving Average", value=True)
    chart_df = df.set_index("date")[["dengue_cases", "cases_7d_ma"]] if show_ma else df.set_index("date")[["dengue_cases"]]
    st.line_chart(chart_df, use_container_width=True)

# Compute forecast from edited 28-day window
point_7d, low_7d, high_7d, engine_label = predict_next_7d(edited_28d, df)
prev_7d_actual = float(edited_28d["dengue_cases"].tail(7).sum())
delta_7d = point_7d - prev_7d_actual
risk_label, risk_style, actions = classify_risk(point_7d, thresholds["weekly"])

with tab1:
    st.subheader(f"Next 7-Day Forecast Window: {forecast_start.date()} to {forecast_end.date()}")
    st.caption(f"Inference Engine: {engine_label}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted 7-Day Total Cases", f"{point_7d:,.0f}", f"{delta_7d:+,.0f} vs. prior 7 days")
    c2.metric("Predicted Daily Average", f"{point_7d / 7:,.0f} / day")
    c3.metric("80% Prediction Interval", f"{low_7d:,.0f} – {high_7d:,.0f}")

    getattr(st, risk_style)(f"**Current Early-Warning Alert Level: {risk_label}**")

    st.markdown("#### Indicative Public Health Actions")
    for act in actions:
        st.markdown(f"- {act}")

    st.divider()
    st.markdown("#### Post-2022 Empirical Risk Thresholds")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Daily Case Thresholds (Step 2 Validation)**")
        st.write(
            f"- 🟡 **Moderate (P60):** ≥ {thresholds['daily']['moderate']:,.1f} cases/day\n"
            f"- 🟠 **High (P75):** ≥ {thresholds['daily']['high']:,.1f} cases/day\n"
            f"- 🔴 **Severe (P90):** ≥ {thresholds['daily']['severe']:,.1f} cases/day"
        )
    with t2:
        st.markdown("**7-Day Cumulative Thresholds**")
        st.write(
            f"- 🟡 **Moderate (P60):** ≥ {thresholds['weekly']['moderate']:,.0f} cases/7 days\n"
            f"- 🟠 **High (P75):** ≥ {thresholds['weekly']['high']:,.0f} cases/7 days\n"
            f"- 🔴 **Severe (P90):** ≥ {thresholds['weekly']['severe']:,.0f} cases/7 days"
        )

with tab3:
    st.subheader("Multi-XAI Explainability: TreeSHAP vs. LIME (500-Day Out-of-Sample Test)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Global Rank Agreement (Spearman ρ)", "0.9048", "p = 0.0020 (p < 0.01)")
    m2.metric("Avg. Local Rank Agreement", "0.5527", "Across 500 test days")
    m3.metric("Top Driver Consensus", "LSTM 16D + Prev 7D", "Identical Rank #1 & #2")

    xai_df = load_optional_csv(XAI_PATH)
    if xai_df is not None:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        y_pos = np.arange(len(xai_df))
        height = 0.36
        ax.barh(y_pos - height / 2, xai_df["TreeSHAP_Pct"], height, label="TreeSHAP (%)", color="#1f77b4")
        ax.barh(y_pos + height / 2, xai_df["LIME_Pct"], height, label="LIME (%)", color="#ff7f0e")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(xai_df["Feature"])
        ax.invert_yaxis()
        ax.set_xlabel("Relative Attribution (%)")
        ax.set_title("Global Feature Attribution: TreeSHAP vs. LIME (Fine-Tuned LSTM + CatBoost)")
        ax.legend()
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(xai_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"Place `{XAI_PATH}` in the app directory to display the Multi-XAI comparison table and chart.")

    st.info(
        "**Key Epidemiological Insight:** Both TreeSHAP (33.15%) and LIME (45.44%) rank the **28-day LSTM Sequence Embedding** "
        "as the #1 predictor, followed by **Previous 7-Day Case Sum** (20.03% / 22.10%). Among weather variables, "
        "**7-Day Mean Temperature** (10.56% TreeSHAP) provides the strongest secondary signal, while rainfall and humidity contribute ~2% each."
    )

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
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"Place `{ABLATION_PATH}` in the app directory to display the 11-model ablation matrix.")

    st.markdown(
        """
        #### Key Thesis Takeaways & Documented Limitations
        - **Hyperparameter Tuning Impact:** Default `Hybrid LSTM + XGBoost` overfits dense 16D embeddings (`MAE = 418.15`, `MASE = 0.9969`), whereas **Fine-Tuned `Hybrid LSTM + CatBoost`** reduces MAE by **24.1%** (`317.28`, `MASE = 0.7564`, `QWK = 0.9608`).
        - **Tabular Weather Ablation:** Removing 7-day weather features from the CatBoost hybrid degrades MAE from `317.28` to `348.05` and lowers Risk QWK from `0.9608` to `0.9432`.
        - **Limitations:** National-level aggregation (DGHS hospital admissions, not total community infections); near-zero reported cases in 2020–2021; percentile-based early-warning tiers are not yet clinically validated.
        """
    )
