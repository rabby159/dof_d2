"""
Training Pipeline for Explainable Hybrid LSTM-CatBoost Dengue Outbreak Forecasting
Daily Resolution (2,598 days: 2019-09-15 to 2026-10-25)

Outputs saved to models/ and outputs/:
- models/lstm_encoder_seed_{s}.keras
- models/catboost_seed_{s}.cbm
- models/scaler.pkl
- models/metadata.json (thresholds, 80% empirical residuals, feature names)
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

LOOKBACK_DAYS = 28
HORIZON_DAYS = 7
TEST_DAYS = 500
SEEDS = [42, 101, 2026]

DATA_PATH = "dengue_daily_dataset.csv"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"


def load_and_clean_daily_data(path: str) -> pd.DataFrame:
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

    doy = df["date"].dt.dayofyear.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def build_sequences_and_tabular(df: pd.DataFrame):
    seq_cols = ["dengue_cases", "temp_mean", "rainfall_total", "humidity_mean", "doy_sin", "doy_cos"]
    seq_raw = df[seq_cols].copy()
    seq_raw["dengue_cases"] = np.log1p(seq_raw["dengue_cases"])

    X_seq, X_tab, y_growth, y_next_7d, y_prev_7d, dates = [], [], [], [], [], []
    n = len(df)

    for i in range(LOOKBACK_DAYS, n - HORIZON_DAYS + 1):
        window = seq_raw.iloc[i - LOOKBACK_DAYS : i].values
        prev_7d_sum = df["dengue_cases"].iloc[i - 7 : i].sum()
        prev_14d_sum = df["dengue_cases"].iloc[i - 14 : i].sum()
        next_7d_sum = df["dengue_cases"].iloc[i : i + HORIZON_DAYS].sum()

        last_day_cases = df["dengue_cases"].iloc[i - 1]
        temp_7d_mean = df["temp_mean"].iloc[i - 7 : i].mean()
        rain_7d_sum = df["rainfall_total"].iloc[i - 7 : i].sum()
        hum_7d_mean = df["humidity_mean"].iloc[i - 7 : i].mean()
        doy_sin_t = df["doy_sin"].iloc[i]
        doy_cos_t = df["doy_cos"].iloc[i]

        tab_row = [
            np.log1p(last_day_cases),
            np.log1p(prev_7d_sum),
            np.log1p(prev_14d_sum),
            temp_7d_mean,
            rain_7d_sum,
            hum_7d_mean,
            doy_sin_t,
            doy_cos_t,
        ]
        target_growth = np.log1p(next_7d_sum) - np.log1p(prev_7d_sum)

        X_seq.append(window)
        X_tab.append(tab_row)
        y_growth.append(target_growth)
        y_next_7d.append(next_7d_sum)
        y_prev_7d.append(prev_7d_sum)
        dates.append(df["date"].iloc[i])

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(X_tab, dtype=np.float32),
        np.array(y_growth, dtype=np.float32),
        np.array(y_next_7d, dtype=np.float32),
        np.array(y_prev_7d, dtype=np.float32),
        pd.to_datetime(dates),
    )


def build_lstm_model(n_steps: int, n_features: int, seed: int):
    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(n_steps, n_features), name="seq_input")
    x = layers.LSTM(32, return_sequences=False)(inp)
    emb = layers.Dense(16, activation="relu", name="lstm_embedding_16d")(x)
    out = layers.Dense(1, name="growth_out")(emb)

    full_model = models.Model(inputs=inp, outputs=out)
    full_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    encoder = models.Model(inputs=inp, outputs=emb)
    return full_model, encoder


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    df = load_and_clean_daily_data(DATA_PATH)
    X_seq, X_tab, y_growth, y_next_7d, y_prev_7d, dates = build_sequences_and_tabular(df)

    split_idx = len(X_seq) - TEST_DAYS
    X_seq_train, X_seq_test = X_seq[:split_idx], X_seq[split_idx:]
    X_tab_train, X_tab_test = X_tab[:split_idx], X_tab[split_idx:]
    y_train, y_test = y_growth[:split_idx], y_growth[split_idx:]
    y_next_test, y_prev_test = y_next_7d[split_idx:], y_prev_7d[split_idx:]

    # Fit sequence scaler strictly on training split
    n_train, n_steps, n_feat = X_seq_train.shape
    seq_scaler = StandardScaler()
    X_seq_train_s = seq_scaler.fit_transform(X_seq_train.reshape(-1, n_feat)).reshape(n_train, n_steps, n_feat)
    X_seq_test_s = seq_scaler.transform(X_seq_test.reshape(-1, n_feat)).reshape(len(X_seq_test), n_steps, n_feat)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(seq_scaler, f)

    test_preds_growth = []
    for seed in SEEDS:
        full_model, encoder = build_lstm_model(n_steps, n_feat, seed)
        es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        full_model.fit(
            X_seq_train_s,
            y_train,
            validation_split=0.15,
            epochs=40,
            batch_size=32,
            callbacks=[es],
            verbose=0,
        )
        encoder.save(os.path.join(MODELS_DIR, f"lstm_encoder_seed_{seed}.keras"))

        emb_train = encoder.predict(X_seq_train_s, verbose=0)
        emb_test = encoder.predict(X_seq_test_s, verbose=0)

        X_train_fused = np.hstack([emb_train, X_tab_train])
        X_test_fused = np.hstack([emb_test, X_tab_test])

        cb = CatBoostRegressor(
            iterations=250,
            depth=4,
            learning_rate=0.04,
            l2_leaf_reg=3.0,
            random_seed=seed,
            verbose=0,
        )
        cb.fit(X_train_fused, y_train)
        cb.save_model(os.path.join(MODELS_DIR, f"catboost_seed_{seed}.cbm"))
        test_preds_growth.append(cb.predict(X_test_fused))

    ensemble_growth = np.mean(test_preds_growth, axis=0)
    pred_7d_cases = np.maximum(0.0, np.expm1(np.log1p(y_prev_test) + ensemble_growth))

    # Empirical 80% prediction interval quantiles from out-of-sample relative errors
    rel_errors = (y_next_test - pred_7d_cases) / np.maximum(pred_7d_cases, 1.0)
    q10, q90 = float(np.quantile(rel_errors, 0.10)), float(np.quantile(rel_errors, 0.90))

    # Post-2022 daily and 7-day thresholds
    post_2022 = df[df["date"] >= "2022-01-01"].copy()
    post_2022["rolling_7d_sum"] = post_2022["dengue_cases"].rolling(7).sum()
    daily_p60, daily_p75, daily_p90 = np.percentile(post_2022["dengue_cases"], [60, 75, 90])
    weekly_p60, weekly_p75, weekly_p90 = np.nanpercentile(post_2022["rolling_7d_sum"], [60, 75, 90])

    metadata = {
        "dataset_rows": int(len(df)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "lookback_days": LOOKBACK_DAYS,
        "horizon_days": HORIZON_DAYS,
        "test_days": TEST_DAYS,
        "interval_q10": q10,
        "interval_q90": q90,
        "daily_thresholds": {
            "moderate": round(float(daily_p60), 1),
            "high": round(float(daily_p75), 1),
            "severe": round(float(daily_p90), 1),
        },
        "weekly_thresholds": {
            "moderate": round(float(weekly_p60), 1),
            "high": round(float(weekly_p75), 1),
            "severe": round(float(weekly_p90), 1),
        },
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete. Saved 3-seed LSTM-CatBoost ensemble and metadata to models/.")


if __name__ == "__main__":
    main()
