# 13.02 — Time-Series Forecasting & Anomaly Detection

## 1. What You Will Learn & Real ML Problem

Imagine you are building a daily inventory demand forecaster for a retail chain with 5,000 stores. If you under-predict demand for a popular item, shelves go empty and you lose revenue. If you over-predict, perishable food spoils in the warehouse.

In standard tabular ML, you shuffle your rows and run 5-fold random cross-validation. If you do that on time-series data, your model sees Tuesday's and Thursday's sales while training to predict Wednesday's sales. On your laptop, validation error looks amazing. The day you deploy to production—where you only have the past to predict the future—accuracy collapses.

In this lesson, you will learn how to prevent temporal data leakage with **walk-forward validation**, engineer **strictly causal** lag/rolling/calendar features, predict full **P10 / P50 / P90 uncertainty intervals** with **Pinball Loss**, compare classical vs GBDT vs Deep/Foundation models (N-BEATS, TFT, Chronos/TimesFM), and detect spikes with **EWMA** and **Autoencoders**.

---

## 2. Watch It Break (Minimal Example)

Look at how a single careless line—normalizing with the full dataset's mean and standard deviation before splitting—leaks the future into training:

```python
# Demand over 10 days (days 0..6 = train, days 7..9 = future test)
demand = [10, 12, 11, 13, 12, 14, 15,  50, 55, 60]  # holiday spike in test!

# BROKEN: Global normalization computed across ALL rows (including future!)
global_mean = sum(demand) / len(demand)  # 25.2 (inflated by days 7..9!)

# Day 0's normalized value (-15.2) already "knows" a huge spike is coming later.
# Even worse: centered rolling windows like mean(y[t-1 : t+2]) read y[t+1]!
```

**Why it broke:** Computing `global_mean` or `global_std` before splitting, or using centered rolling windows (`center=True` in pandas), injects future information into past training rows. In production, you only know `demand[0..t-1]`. Every scaler, lag, and rolling statistic must be **strictly causal**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Stationarity, Decomposition & Classical Baselines (ETS / ARIMA)

A time series is **stationary** if its mean and variance stay constant over time. Real business series are rarely stationary—they decompose into:

```text
  y[t] = Trend[t] + Seasonality[t] + Residual[t]
```

- **ACF (Autocorrelation Function):** Correlation between `y[t]` and `y[t - k]` (including indirect effects through `t-1, t-2, ...`). A spike at `k = 7` means weekly seasonality.
- **PACF (Partial ACF):** Direct correlation between `y[t]` and `y[t - k]` after removing intermediate lags.
- **Seasonal Naive Baseline:** `y_hat[t] = y[t - period]` (e.g., predict this Tuesday equals last Tuesday). Never ship a complex ML model unless it beats Seasonal Naive on walk-forward CV.
- **ETS (Exponential Smoothing) & ARIMA:** Classical per-series statistical models. Great for single-series smooth demand with short history, but they struggle to share patterns across 10,000 SKUs or use rich external features (promotions, weather).

### B. Walk-Forward Cross-Validation (No Future Leakage)

Instead of random K-fold, we slide an expanding (or fixed) training window forward in time:

```text
  Time --->  0         90       97      104      111
  Fold 1:    [===TRAIN===][TEST]
  Fold 2:    [=====TRAIN=====][TEST]
  Fold 3:    [=======TRAIN=======][TEST]
```

Inside **each** fold independently:
1. Fit any scalers (`mean`, `std`) **only** on `TRAIN`.
2. Build lags (`y[t-1]`, `y[t-7]`) and rolling stats (`mean(y[t-7 : t])`) using **only indices `< t`**.

### C. Global LightGBM Forecasting: Recursive vs Direct Multi-Horizon

Modern retail/cloud teams train a **single global GBDT (LightGBM/XGBoost)** across all 10,000 SKUs at once using:
- **Lags:** `y[t-1]`, `y[t-7]`, `y[t-28]`
- **Rolling stats:** `rolling_mean_7`, `rolling_std_7` (computed over `[t-7 : t)`)
- **Calendar features:** `day_of_week` (encoded as `sin/cos`), `is_holiday`, `days_to_payday`
- **Static SKU metadata:** `category`, `store_id`

When predicting `H = 7` days ahead (`t+1` through `t+7`), you have two strategies:
1. **Recursive:** Train one 1-step model. Predict `t+1`, plug that prediction in as `lag_1` to predict `t+2`, and repeat. *Trade-off:* Simple, but prediction errors compound over long horizons.
2. **Direct Multi-Horizon:** Train `H` separate heads (or pass horizon `h` as a feature / output `(B, H)` from a neural net). *Trade-off:* Zero error compounding, but slightly more compute.

### D. Quantile Forecasting & Pinball Loss (P10 / P50 / P90)

A single point forecast (`100 units`) is not enough for inventory or cloud capacity planning—you need uncertainty bounds (`P10 = 80`, `P50 = 100`, `P90 = 135`).

We train models directly on **Pinball Loss** for quantile `q in (0, 1)`:

```text
PinballLoss_q(y, y_hat) = max(q * (y - y_hat), (q - 1) * (y - y_hat))
```

Let's plug in concrete numbers when actual demand is `y = 10`:
- At `q = 0.9` (P90, upper bound):
  - If we **under-predict** (`y_hat = 8`, `err = +2`): `max(0.9 * 2, -0.1 * 2) = 1.80` (9x heavier penalty!).
  - If we **over-predict** (`y_hat = 12`, `err = -2`): `max(0.9 * -2, -0.1 * -2) = 0.20`.
- At `q = 0.5` (P50, median): `0.5 * |y - y_hat|`.

Because under-predicting P90 costs 9x more than over-predicting it, the model learns to output the 90th percentile of the conditional distribution.

### E. Deep & Foundation Time-Series Models

- **N-BEATS:** Pure-MLP stack with residual blocks that decompose the signal into interpretable trend and seasonality basis functions.
- **Temporal Fusion Transformer (TFT):** Combines LSTM local encoding, self-attention for long-range dependencies, variable selection networks (for static vs known-future vs past-only inputs), and direct multi-horizon quantile outputs.
- **Foundation Models (Chronos / TimesFM):** Pretrained on billions of time-series points; support zero-shot probabilistic forecasting on new series with minimal history.

### F. Anomaly Detection (EWMA, Isolation Forest, Autoencoders)

- **EWMA (Exponentially Weighted Moving Average):** Online streaming detector with `O(1)` memory. Updates running mean `mu` and variance `var` with decay `alpha` (e.g., `0.2`). Flags `|y[t] - mu| / sigma > z_thresh` (e.g., `3.5`). *Crucial detail:* When a spike is flagged, **skip** updating `mu` and `var` with that spike, or your baseline will get poisoned!
- **Isolation Forest:** Randomly splits feature space; anomalies are isolated in fewer tree splits (shorter path length). Great for tabular/multivariate metrics.
- **Autoencoder:** Learns to compress normal multivariate windows `(W, C)` into a small latent bottleneck and reconstruct them. High MSE reconstruction error signals an anomaly.

---

## 4. Code Walkthrough

1. **`implementations/timeseries_walkforward_scratch.py` (Pure Python):**
   - `walk_forward_splits`: Generates non-overlapping expanding `(train_range, test_range)` folds.
   - `build_causal_features(series, t)`: Computes `lag_1`, `lag_7`, `rolling_mean_7`, `rolling_std_7`, and `sin/cos(day_of_week)` reading strictly `series[:t]`.
   - `QuantileLinearForecaster`: Fits feature standardization strictly inside each training fold, then runs subgradient descent on Pinball Loss (`grad = -q` if `y > y_hat` else `1 - q`) for `q = 0.1, 0.5, 0.9`.
   - `ewma_anomaly_detector`: Tracks EWMA `mu` and `var`, skips baseline updates on flagged spikes, and catches all 3 injected anomalies.

2. **`implementations/timeseries_quantile_pytorch.py` (Production PyTorch):**
   - `torch_pinball_loss`: Vectorized `(B, H, Q)` quantile loss across batch, horizon, and `[P10, P50, P90]`.
   - `DirectMultiHorizonQuantileNet`: Encodes lookback `(B, L)` into `(B, hidden)`, expands across horizon `H`, concatenates known future calendar features `(B, H, C_fut)`, and outputs `(B, H, 3)` quantiles in one forward pass.
   - `TimeSeriesAutoencoder`: Compresses `(B, W, C)` windows and computes per-window MSE `anomaly_score`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **Always benchmark Seasonal Naive first:** On noisy retail or traffic series, a bad neural net can easily lose to `y[t - 7]`.
- **GBDT vs Deep Learning:** Global LightGBM with solid lag/rolling/calendar features wins most tabular demand-forecasting benchmarks with 10x lower training cost than Transformers. Reach for TFT/N-BEATS/Chronos when you have complex multi-horizon covariates or zero-shot cold-start series.
- **Quantile Crossing:** Independent quantile heads can occasionally predict `P10 > P50`. In production, either sort quantiles at inference (`sorted([p10, p50, p90])`) or predict `P50` + non-negative `softplus` deltas.

### Common Interview Traps
1. **Computing global normalization or target lags using future rows:** Always fit scalers inside each walk-forward fold and verify causality with a unit test that mutates `series[t:]`.
2. **Using `y[t-1]` in direct `t+7` forecasting:** At prediction time `t`, you do NOT know `y[t+6]`! Features for horizon `h` must only use data available at forecast origin `t`.
3. **Evaluating anomaly detectors with accuracy:** Anomalies are <1% of points—predicting "normal" everywhere gives 99% accuracy. Use **Precision-Recall AUC (PR-AUC)** or event-level F1 with tolerance windows.

### Practice Plan
1. Run the pure-Python walk-forward forecaster and EWMA detector:
   ```powershell
   python 13_specialized_industry_ml/02_time_series_and_anomaly_detection/implementations/timeseries_walkforward_scratch.py
   ```
2. Complete all 5 functions in `exercises/ex_01_walkforward_quantile.py`.
3. Run the automated tests (including the future-leakage test):
   ```powershell
   python 13_specialized_industry_ml/02_time_series_and_anomaly_detection/exercises/verify_ex_01.py
   ```
