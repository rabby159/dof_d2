### 🦟 Explainable Hybrid LSTM-CatBoost Framework for Dengue Outbreak Forecasting

Capstone thesis, Dept. of CSE, Green University of Bangladesh.  
**Supervisor:** Babe Sultana | **Authors:** Md Rabby, Gazi Faria Akter, Md Julfikar Alam  
**Live App:** [https://dofbd26.streamlit.app/](https://dofbd26.streamlit.app/)

---

#### What It Does
Forecasts national dengue hospital admissions in Bangladesh **7 days ahead** (`next_7d_sum`) from daily epidemiological and meteorological records, and maps the forecast to an early-warning risk tier (**Low / Moderate / High / Severe**). Each forecast is accompanied by an empirical **80% prediction interval** and **Multi-XAI explanations (TreeSHAP & LIME)**.

* **Task Definition:** At day *t*, the model uses only information up to day *t* (a **28-day historical lookback window** of daily cases, temperature, rainfall, humidity, and cyclical day-of-year seasonality `doy_sin` / `doy_cos`) to predict the **7-day log-growth** target:
  $$\Delta y = \log(1 + \text{next\_7d\_sum}) - \log(1 + \text{prev\_7d\_sum})$$
  Same-week future weather is strictly excluded to prevent data leakage.
* **Model Architecture:** A PyTorch/Keras **LSTM** encodes the 28-day multivariate sequence into a **16-dimensional latent embedding**. This embedding is concatenated with 8 tabular features (`Last_Day_Cases`, `Prev_7D_Sum`, `Prev_14D_Sum`, `Temp_7D_Mean`, `Rain_7D_Sum`, `Humidity_7D_Mean`, `DOY_Sin`, `DOY_Cos`) and passed to a **Fine-Tuned CatBoost Regressor** (`iterations=250`, `depth=4`, `learning_rate=0.04`, `l2_leaf_reg=3.0`). The production model uses a **3-seed ensemble** (`seeds: 42, 101, 2026`).
* **Explainability (Multi-XAI):** Exact **TreeSHAP** and model-agnostic **LIME** are evaluated across the 500-day test horizon, grouping the 16 LSTM embedding dimensions into a single composite sequence feature (`LSTM_Seq_Embedding (16D)`).

---

#### Dataset & Statistical Validation (`dengue_daily_dataset.csv`)
* **Coverage:** **2,598 daily records** from **2019-09-15 to 2026-10-25** (`728,844` total cases; `0` missing values; `0` duplicate dates; `0` temporal gaps).
* **Source:** DGHS dengue dashboard (*"Dengue affected (Admitted) by date"*) paired with daily meteorological observations (`temp_mean`, `rainfall_total`, `humidity_mean`). Hospital admissions represent severe/reported cases rather than all community infections. 2020–2021 contain near-zero reported cases and are retained as a documented limitation.
* **Stationarity (ADF Test):** Raw `log1p(dengue_cases)` is non-stationary (`ADF = -2.1812`, `p = 0.2131`), whereas **daily log-growth is strongly stationary** (`ADF = -7.6976`, `p < 0.0001`), mathematically justifying log-growth target modeling.
* **Periodicity & Surge Audit:** Autocorrelation peaks at **Lag 7 days (`0.9675`)** > Lag 1 day (`0.9626`), confirming strong weekly reporting/transmission cycles. All 89 days with `Z > 3` (`3.43%`) occur exclusively during the **2023 (81 days)** and **2026 (8 days)** epidemic peaks.
* **Post-2022 Daily Risk Thresholds:**
  * 🟢 **Low:** `< 240.8` cases/day (`< P60`)
  * 🟡 **Moderate:** `240.8 – 595.2` cases/day (`P60–P75`)
  * 🟠 **High:** `595.2 – 1,593.0` cases/day (`P75–P90`)
  * 🔴 **Severe:** `≥ 1,593.0` cases/day (`≥ P90`)

---

#### Results: Comprehensive Ablation Study (500-Day Out-of-Sample Test)
All models are evaluated out-of-sample on the final **500 days** (with scalers and LSTM encoders fit strictly on the training split to prevent leakage).

| Model Architecture | MAE (Cases) | RMSE | MASE | MAPE (%) | R² | QWK (Risk) | Architectural Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Persistence Baseline** (`Prev 7D = Next 7D`) | 419.44 | 632.37 | 1.0000 | 22.78% | 0.9650 | 0.9426 | Naive 7-day reference standard |
| **Linear Ridge Regression (Tabular)** | **288.82** | 462.36 | **0.6886** | **16.97%** | 0.9813 | **0.9709** | Linear tabular baseline |
| **XGBoost-only (Standalone Tabular)** | 300.60 | **436.17** | 0.7167 | 17.50% | **0.9834** | 0.9455 | Depth-wise trees without LSTM memory |
| **LightGBM-only (Standalone Tabular)** | 310.95 | 452.48 | 0.7413 | 17.15% | 0.9821 | 0.9512 | Leaf-wise trees without LSTM memory |
| **CatBoost-only (Standalone Tabular)** | 326.31 | 490.47 | 0.7780 | 18.56% | 0.9790 | 0.9445 | Symmetric trees without LSTM memory |
| **LSTM-only (28-Day Sequence)** | 375.38 | 591.02 | 0.8949 | 19.79% | 0.9694 | 0.9629 | Deep sequence learner without boosting |
| **Hybrid LSTM + XGBoost (Default)** | 418.15 | 637.28 | 0.9969 | 22.08% | 0.9645 | 0.9386 | Unregularized hybrid baseline |
| **Hybrid LSTM + XGBoost (Fine-Tuned)** | 344.52 | 510.29 | 0.8214 | 18.92% | 0.9772 | 0.9460 | Regularized depth-wise hybrid |
| **Hybrid LSTM + LightGBM (Fine-Tuned)** | 386.64 | 635.58 | 0.9218 | 19.51% | 0.9647 | 0.9512 | Leaf-wise hybrid meta-learner |
| **Hybrid LSTM + CatBoost (No Tabular Weather)** | 348.05 | 526.94 | 0.8298 | 18.89% | 0.9757 | 0.9432 | Ablation excluding tabular weather lags |
| **Hybrid LSTM + CatBoost (Fine-Tuned)** 🏆 | **317.28** | **472.54** | **0.7564** | **18.08%** | **0.9805** | **0.9608** | **Best hybrid architecture** |

**Key Findings:**
* **Tuning & Symmetric Trees Matter for Hybrids:** Default `Hybrid LSTM + XGBoost` (`MAE = 418.15`) barely improves over naive persistence (`419.44`), whereas fine-tuned **`Hybrid LSTM + CatBoost`** reduces MAE by **24.1%** (`317.28`, `MASE = 0.7564`, `QWK = 0.9608`) and beats `LSTM-only` (`375.38`) by **15.5%**.
* **Weather Features Help the Hybrid:** Removing tabular 7-day weather lags increases `Hybrid LSTM + CatBoost` MAE from `317.28` to `348.05` and lowers Risk QWK from `0.9608` to `0.9432`.
* **Tabular vs. Hybrid Trade-off:** On high-resolution daily data, well-regularized standalone tabular models (`Linear Ridge`, `XGBoost-only`) achieve the lowest raw point error because `Prev_7D_Sum` and `Prev_14D_Sum` already capture strong short-term momentum.

---

#### Multi-XAI Attribution Consistency (TreeSHAP vs. LIME)
Evaluated across the 500-day out-of-sample test set on **Fine-Tuned Hybrid LSTM + CatBoost**:

| Feature | TreeSHAP (%) | TreeSHAP Rank | LIME (%) | LIME Rank |
| :--- | :---: | :---: | :---: | :---: |
| **LSTM_Seq_Embedding (16D)** | **33.15%** | 1 | **45.44%** | 1 |
| **Prev_7D_Sum** | **20.03%** | 2 | **22.10%** | 2 |
| **Prev_14D_Sum** | 17.50% | 3 | 7.87% | 4 |
| **Temp_7D_Mean** | 10.56% | 4 | 5.27% | 5 |
| **Seasonality (DOY Sin/Cos)** | 8.94% | 5 | 11.82% | 3 |
| **Last_Day_Cases** | 5.28% | 6 | 3.01% | 6 |
| **Rain_7D_Sum** | 2.50% | 7 | 2.16% | 8 |
| **Humidity_7D_Mean** | 2.04% | 8 | 2.33% | 7 |

* **Global Rank Agreement (Spearman $\rho$):** **`0.9048`** (`p = 0.0020`) — statistically significant agreement confirming that explanation rankings are robust across explainers.

---

#### Dashboard Structure (`app.py`)
1. **Tab 1 — Forecast & Early Warning:** Next-7-day forecast, 80% empirical prediction interval, post-2022 risk alert level, and public-health action checklist.
2. **Tab 2 — Trend & Inputs:** Editable 28-day daily input table (`st.data_editor`) for scenario testing, Aedes Breeding Suitability Indicator, and full 2,598-day trend plot with 7-day rolling mean toggle.
3. **Tab 3 — Explainability (TreeSHAP & LIME):** Side-by-side Multi-XAI attribution chart, feature table, and Spearman rank agreement metric.
4. **Tab 4 — Evaluation & Thesis:** Statistical validation summary (`ADF`, `ACF`, `QWK`) and the 11-model daily ablation study matrix.

---

#### Run Locally
```bash
# 1. Install runtime dependencies and launch the dashboard
pip install -r requirements.txt
streamlit run app.py

# 2. (Optional) Retrain the 3-seed Hybrid LSTM-CatBoost ensemble
pip install -r requirements-train.txt
python train_pipeline.py    # saves artifacts to models/ and outputs/

# 3. Run automated tests
pip install -r requirements-dev.txt
python -m pytest -q
```

---

#### Limitations
* **National Aggregation & Reporting Scope:** Country-level daily hospital admissions (`dengue_cases`) capture severe hospitalized cases rather than total community infections, with only one major historical peak (2023) prior to 2026.
* **2020–2021 Anomaly:** Near-zero reported cases during COVID-19 restrictions are retained in the series.
* **Prototype Status:** Risk thresholds (`P60 / P75 / P90` of post-2022 daily cases) are empirically derived and not clinically validated. This system is an academic research prototype, not an operational public-health decision tool.

#### License
MIT
