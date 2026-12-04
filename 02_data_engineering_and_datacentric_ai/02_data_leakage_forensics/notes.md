# 02.02 — Data Leakage Forensics (Preprocessing, Temporal, Group, Proxy)

## 1. What You Will Learn & Real ML Problem

You build a fraud detection model. On your offline validation set, it scores **0.99 ROC-AUC**. You ship it to production on Monday—and by Tuesday, it performs no better than a **0.52** coin flip.

This is the single most common failure mode in applied ML: **data leakage**. Information from the target label, from the future, or from the test distribution sneaks into your training features or validation split. The model learns a shortcut that exists only in your historical table and vanishes the moment a live user clicks "Pay".

In this lesson, you will learn how to spot and eliminate the **4 classic leakage archetypes**:
1. Preprocessing leakage
2. Temporal leakage
3. Group leakage
4. Proxy-target leakage

---

## 2. Watch It Break (Minimal Example)

Look at this 9-line script. It looks completely normal to beginners, yet it hides **three** separate leaks:

```python
# BUG 1 (Proxy): 'refund_issued' only happens AFTER fraud is discovered!
# BUG 2 (Preprocessing): Scaler sees test-set mean & std before splitting!
X_scaled = StandardScaler().fit_transform(df[["amount", "refund_issued"]])

# BUG 3 (Group + Temporal): Random split puts the same user's future
# transactions in train and past transactions in test!
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["is_fraud"], test_size=0.2)
model.fit(X_train, y_train)
print("Offline AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))  # -> 0.99!
```

**Why it fails in production:**
- At inference time (`t = now`), `refund_issued` is always `0` because the transaction just happened.
- The scaler has never seen live test statistics in advance.
- Live users are unseen or strictly in the future, not interleaved randomly with yesterday's labels.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### The Causal Invariant

Every production feature vector at prediction time $t$ must obey one iron rule:

$$\text{features}(t) \text{ may depend ONLY on events with timestamp } \le t$$

And every validation split must mirror how the model will be tested in production.

```text
TIMELINE & GROUP BOUNDARY
=======================================================================
  Train Window (t <= T_split)        |  Test Window (t > T_split)
  Users: {U1, U2, U3}                |  Users: {U4, U5}  (disjoint!)
                                     |
  1. Drop proxy cols (refund_issued) |  1. Drop proxy cols
  2. Fit Scaler / Imputer HERE ONLY  |  2. .transform() ONLY (no fit!)
  3. Compute rolling features <= t   |  3. Compute rolling features <= t
=======================================================================
```

### The 4 Leakage Archetypes Explained

1. **Preprocessing Leakage:**
   - **What happens:** You fit `StandardScaler`, `SimpleImputer`, `QuantileTransformer`, or `TfidfVectorizer` on `X_all` before splitting into train/val.
   - **Why it matters:** Test-set outliers, missingness patterns, or rare vocabulary tokens shift the training mean/variance/IDF weights. Worse, inside K-Fold CV, every fold peeks at the validation fold's distribution.
   - **Fix:** Always wrap preprocessing inside a `Pipeline` and call `.fit()` **only** on `X_train`.

2. **Temporal Leakage:**
   - **What happens:** You compute a feature like `user_total_tx_count` using `GROUP BY user_id` over the *entire* table, or you use random `KFold` on time-stamped events.
   - **Why it matters:** A transaction on Monday gets a feature value that includes fraud committed on Friday.
   - **Fix:** Split strictly by time (`train_t <= T_split < test_t`) or use `TimeSeriesSplit`, and compute historical aggregates using only rows with `ts < current_ts` (point-in-time).

3. **Group Leakage:**
   - **What happens:** One user (or patient, or device) has 20 rows in the dataset. Random splitting puts 15 rows in train and 5 rows in test.
   - **Why it matters:** If a user has a distinct spending habit or device fingerprint, the model memorizes *that user* instead of learning general fraud patterns. On brand-new users in production, accuracy crashes.
   - **Fix:** Split by `group_id` (`GroupKFold` / `GroupShuffleSplit`) so **zero** entities appear in both train and test.

4. **Proxy-Target Leakage:**
   - **What happens:** A column in your warehouse table is populated *after* the outcome occurs—for example `refund_issued`, `chargeback_code`, `manual_review_notes`, or `account_closed_at`.
   - **Why it matters:** In historical dumps, those columns correlate 95%+ with `is_fraud`. In live serving, they are always `NULL` or `0`.
   - **Fix:** Audit every column's **timestamp of availability**. Ask: *"Is this exact value guaranteed to exist in the database 10 milliseconds before the prediction is made?"*

---

## 4. Code Walkthrough

### 1. `implementations/leakage_forensics_scratch.py` (Pure Python, Zero Dependencies)
Simulates a realistic multi-user, time-stamped transaction dataset with all 4 leaks baked in:
- `build_synthetic_transactions()` creates events with `tx_id`, `user_id`, `timestamp`, `amount`, `refund_issued` (proxy), and `user_all_time_fraud_count` (temporal leak).
- `run_leaky_pipeline()` scales globally, keeps proxy + future features, and splits randomly—achieving artificially inflated accuracy (~0.98+).
- `run_clean_pipeline()` isolates and fixes each leak one by one:
  1. Drops proxy columns (`refund_issued`).
  2. Computes causal `user_past_tx_count` strictly from `ts < current_ts`.
  3. Splits by time AND enforces disjoint `user_id`s between train and test.
  4. Fits mean/std normalization **only** on `X_train` and applies it to `X_test`.

### 2. `implementations/leak_free_sklearn_pipeline.py` (Production Pattern)
Shows how senior ML teams enforce leak-free preprocessing in scikit-learn:
- Uses `ColumnTransformer` + `Pipeline` so imputation, scaling, and one-hot encoding are fitted strictly inside each CV fold.
- Uses `GroupKFold` (or time-ordered split) so shared `user_id`s never cross the train/validation boundary.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **Pure Time Split vs. Group Split:** If your product mostly serves *new* users, use a **Group + Time** split (train on past users, test on future unseen users). If your product mostly serves *repeat* users (e.g., personalized recommendations), use a strict **Time Split** (`t <= T` vs `t > T`) so repeat history is allowed, *provided* all features at time `t` only use events `<= t`.
- **Feature Stores:** Production teams use Feature Stores (Feast, Tecton) specifically to enforce point-in-time correctness between offline training and online serving.

### Common Interview Traps
1. **"My CV score is 0.99, so the model is ready."** — Red flag. In real-world tabular ML (fraud, CTR, churn), a near-perfect score almost always means a leak. Always inspect top feature importances first!
2. **Global TF-IDF / PCA / Oversampling before CV:** Fitting *any* data-dependent transform (even unsupervised PCA or SMOTE) before splitting leaks validation distribution into training.
3. **Deduplicating after splitting:** If duplicate rows exist and you split first, identical rows end up in both train and test. Always deduplicate *before* splitting.

### Practice Plan
1. Run the pure-Python leakage forensics experiment:
   ```bash
   python 02_data_engineering_and_datacentric_ai/02_data_leakage_forensics/implementations/leakage_forensics_scratch.py
   ```
2. (Optional, if `scikit-learn` and `numpy` are installed) Run the production pipeline:
   ```bash
   python 02_data_engineering_and_datacentric_ai/02_data_leakage_forensics/implementations/leak_free_sklearn_pipeline.py
   ```
3. Complete the audit exercise in `exercises/ex_01_leakage_audit.py` and verify it:
   ```bash
   python 02_data_engineering_and_datacentric_ai/02_data_leakage_forensics/exercises/verify_ex_01.py
   ```
