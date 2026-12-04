# 02.04 — OOF Target Encoding, Point-in-Time ASOF Joins & Temporal Features

## 1. What You Will Learn & Real ML Problem

Raw IDs (`merchant_id`, `zip_code`, `device_model`) and timestamps are the backbone of tabular ML, yet both are easy to get wrong:
- **High-cardinality IDs:** One-hot encoding 50,000 `merchant_id`s creates 50,000 sparse columns. Naive target encoding (`mean(is_fraud)` per merchant) leaks each row's own label into its own feature—a merchant seen once with fraud gets `1.0`, so the tree splits on `enc == 1.0` and memorizes training noise.
- **Unaligned table joins:** Joining a `user_profile_history` table by `user_id` alone (or nearest timestamp) pulls tomorrow's credit-limit downgrade into yesterday's transaction.
- **Linear hour/day features:** Treating `hour_of_day` as `0..23` tells a neural net or linear model that `23:00` and `00:00` are maximally far apart.

In this lesson, you will learn **Out-of-Fold (OOF) Empirical-Bayes Target Encoding**, **Point-in-Time ASOF Joins**, and **Cyclical Sin/Cos Time Encoding**.

---

## 2. Watch It Break (Minimal Example)

Look at what happens when you compute target encoding in-sample without OOF or smoothing:

```python
# BUG 1: Row i's own label y[i] is included in its own feature!
# BUG 2: A merchant seen once (n=1, y=1) gets encoded as 1.000!
means = train_df.groupby("merchant_id")["is_fraud"].mean()
train_df["merchant_enc"] = train_df["merchant_id"].map(means)

# Result: On train, merchant_enc == 1.0 predicts fraud with 100% accuracy.
# On unseen test rows, that rare merchant's true fraud rate is ~2% -> massive overfitting.
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Empirical Bayes Smoothing

To stop rare categories (`n = 1` or `n = 2`) from swinging wildly to `0.0` or `1.0`, we pull every category's sample mean $\bar{y}_c$ toward the global prior $\bar{y}_{\text{global}}$ using a smoothing weight $m$ (typically `m = 10` to `50`):

$$\text{enc}(c) = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}_{\text{global}}}{n_c + m}$$

**Concrete numbers** (suppose $\bar{y}_{\text{global}} = 0.02$, $m = 10$):
- **Rare merchant** ($n_c = 1$, 1 fraud, $\bar{y}_c = 1.0$):
  $$\text{enc} = \frac{1 \cdot 1.0 + 10 \cdot 0.02}{1 + 10} = \frac{1.20}{11} = 0.109 \quad (\text{shrunk 9x toward prior!})$$
- **High-volume merchant** ($n_c = 1000$, 150 frauds, $\bar{y}_c = 0.15$):
  $$\text{enc} = \frac{1000 \cdot 0.15 + 10 \cdot 0.02}{1000 + 10} = \frac{150.2}{1010} = 0.1487 \quad (\text{trusts the data})$$
- **Unseen category at test time** ($n_c = 0$):
  $$\text{enc} = \bar{y}_{\text{global}} = 0.02$$

### B. Out-of-Fold (OOF) Target Encoding

Smoothing alone does not stop row $i$'s own label $y_i$ from leaking into row $i$'s feature during training. To prevent self-leakage, we split training into $K$ folds (e.g., $K = 5$):

```text
5-Fold Out-of-Fold (OOF) Target Encoding (for Training Set)
=======================================================================
  Fold 1 rows  <-- encoded using (sum_y, count) from Folds {2, 3, 4, 5}
  Fold 2 rows  <-- encoded using (sum_y, count) from Folds {1, 3, 4, 5}
  ...
  Fold 5 rows  <-- encoded using (sum_y, count) from Folds {1, 2, 3, 4}

  Test Set     <-- encoded using (sum_y, count) from ALL 5 Train Folds
=======================================================================
```

Row $i$ **never** sees its own label $y_i$ when computing its training feature!

### C. Point-in-Time ASOF Joins

Suppose a transaction happens at `t = 105`. Your `user_risk_snapshots` table has two rows for that user:
- Snapshot A: `ts = 100`, `risk_score = 0.12`
- Snapshot B: `ts = 106`, `risk_score = 0.95` (updated *after* the fraud!)

A nearest-neighbor join would pick `ts = 106` (distance 1 vs distance 5)—leaking the future! A **backward ASOF join** enforces `snapshot.ts <= event.ts` and picks the *most recent* valid snapshot (`ts = 100`, `risk_score = 0.12`).

```text
Timeline:   ---[Snap A: ts=100]----[TXN: ts=105]--[Snap B: ts=106]--->
                                        |
            Backward ASOF Join ---------+ (picks Snap A, NEVER Snap B)
```

### D. Cyclical Sin/Cos Encoding

For periodic time features like `hour` (period $P = 24$) or `day_of_week` ($P = 7$):

$$x_{\sin} = \sin\left(\frac{2\pi \cdot t}{P}\right), \qquad x_{\cos} = \cos\left(\frac{2\pi \cdot t}{P}\right)$$

Now `hour = 23` and `hour = 0` sit right next to each other on the unit circle!

---

## 4. Code Walkthrough

### 1. `implementations/oof_target_encoder_scratch.py` (Pure Python, Zero Dependencies)
- `OOFSmoothedTargetEncoder`: Implements `fit_transform_oof(categories, y)` using K-fold out-of-fold smoothed stats, and `transform(categories)` using full training stats with fallback to `global_mean` for unseen categories.
- `asof_join_backward(events, snapshots)`: Sorts snapshots by timestamp per `user_id` and uses binary search (`bisect_right`) to find the latest snapshot with `snapshot_ts <= event_ts` in $O(\log N)$ per event.
- `cyclical_encode(value, period)`: Maps periodic integers onto $(\sin, \cos)$ coordinates.

### 2. `implementations/production_feature_craft.py` (Production Pattern)
- Implements a scikit-learn-compatible `OOFSmoothedTargetEncoder(BaseEstimator, TransformerMixin)` ready to drop into a `Pipeline`.
- Demonstrates `polars.DataFrame.join_asof(..., strategy="backward")` for point-in-time feature enrichment.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **OOF Target Encoding vs. Frequency Encoding:** Frequency encoding (`count(c)`) is unsupervised and never leaks labels, making it a safe baseline. OOF smoothed target encoding is much stronger when specific categories have genuinely different target rates, *provided* you fit it strictly inside CV.
- **Temporal OOF vs. Random OOF:** On time-series data, even random K-Fold OOF encoding can leak future trends into past rows; use **expanding-window (causal) target encoding** (`sum_y` and `count` strictly from `ts < current_ts`) when time drift is strong.

### Common Interview Traps
1. **"Why do we need `m` (smoothing) if we already use Out-of-Fold encoding?"** — OOF stops *self*-leakage, but a category with `n=2` in the other 4 folds still has huge variance (0.0, 0.5, or 1.0). Smoothing shrinks noisy low-count estimates toward the global prior.
2. **Using `bisect_left` vs `bisect_right` in ASOF joins:** If a snapshot has the *exact* same timestamp as the event (`snapshot_ts == event_ts`), `bisect_right` includes it (`<=`), whereas `bisect_left` excludes it (`<`). Be explicit about whether `<=` or `<` is valid for your latency SLA.

### Practice Plan
1. Run the pure-Python OOF Target Encoder, ASOF join, and cyclical encoder:
   ```bash
   python 02_data_engineering_and_datacentric_ai/04_feature_engineering_craft/implementations/oof_target_encoder_scratch.py
   ```
2. (Optional, if `scikit-learn` and `polars` are installed) Run the production feature engineering script:
   ```bash
   python 02_data_engineering_and_datacentric_ai/04_feature_engineering_craft/implementations/production_feature_craft.py
   ```
3. Complete the exercise in `exercises/ex_01_oof_target_encoding.py` and verify it:
   ```bash
   python 02_data_engineering_and_datacentric_ai/04_feature_engineering_craft/exercises/verify_ex_01.py
   ```
