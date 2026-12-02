# 13.02 — Time-Series Forecasting & Anomaly Detection

## First-Principles Intuition
Demand, cloud capacity, energy, and trading systems run on temporal forecasting where random splits leak the future.

## Core Internals
- Stationarity, trend/seasonality decomposition, ACF/PACF, ETS/ARIMA.
- Global LightGBM Forecasting (lags, rolling stats, calendar features, recursive vs direct multi-horizon).
- Deep & Foundation TS: N-BEATS, Temporal Fusion Transformer (TFT), Chronos/TimesFM.
- Anomaly Detection: Isolation Forest, Autoencoder error, EWMA.

## Key Equations & Mental Checks
- `PinballLoss_q(y, y_hat) = max(q*(y-y_hat), (q-1)*(y-y_hat))`

## Industry Context
Retail, logistics, cloud ops, and quant firms test walk-forward CV heavily.

## Common Interview Traps
- Computing global mean/std normalization or lag targets using future validation rows.

## Implementation Targets
- Walk-forward forecaster comparing Seasonal Naive vs LightGBM lags with Pinball quantile loss.

## Exercises
- Ex 13.2.1: Build a multi-horizon demand forecaster with strict walk-forward TimeSeriesSplit and P10/P50/P90 intervals.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
