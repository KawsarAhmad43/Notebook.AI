# 02.03 — Missingness (MCAR/MAR/MNAR), Outliers & Extreme Imbalance

## 1. What You Will Learn & Real ML Problem

In fraud detection, ad click-through rate (CTR), and rare-disease screening, positive cases make up **0.01% to 2%** of the data (e.g., 1 fraud per 200 transactions). Three silent mistakes ruin models on this kind of data:
1. **Imputing with the mean and throwing away the missingness flag:** When a user intentionally leaves `income` or `phone_verified` blank (Missing Not At Random), the *fact that it is missing* is often the strongest fraud signal.
2. **Using `StandardScaler` on heavy-tailed features:** One $50,000 transaction blows up the standard deviation and squashes every normal $10–$100 transaction into a tiny decimal range.
3. **Applying SMOTE before splitting & using a 0.50 threshold:** Oversampling before CV leaks synthetic near-duplicates across train and validation folds, and a 0.50 probability cutoff misses almost every fraudster.

In this lesson, you will learn how to handle **MCAR/MAR/MNAR missingness**, **robust outlier scaling**, **leak-free imbalance handling**, **PR-AUC**, and **cost-optimal decision thresholds**.

---

## 2. Watch It Break (Minimal Example)

Here is a 7-line pipeline that scores **99.5% accuracy** and **0.96 CV ROC-AUC**—while catching **zero** fraud in production:

```python
# BUG 1: SMOTE before CV generates synthetic neighbors across train/val folds!
X_res, y_res = SMOTE().fit_resample(X, y)  # 1:200 becomes 1:1 globally

# BUG 2: Accuracy is meaningless at 0.5% positive rate (all-zeros = 99.5%!)
scores = cross_val_score(LogisticRegression(), X_res, y_res, cv=5, scoring="accuracy")

# BUG 3: Default threshold 0.50 ignores that missed fraud ($200) >> false alarm ($5)
preds = (model.predict_proba(X_live)[:, 1] >= 0.50).astype(int)
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Missingness Mechanisms (MCAR, MAR, MNAR)

Not all `NaN` values mean the same thing:
- **MCAR (Missing Completely At Random):** A sensor drops 2% of packets due to random network jitter. Imputing with median loses no label information.
- **MAR (Missing At Random):** Younger users skip the `mortgage_balance` field more often than older users—missingness depends on *observed* column `age`.
- **MNAR (Missing Not At Random):** High-risk borrowers hide their `debt_to_income` ratio, or fraudsters skip `phone_number`. Missingness depends on the *unobserved value or target itself*.

**Rule of thumb:** Whenever a column has >1% missingness in tabular ML, add a binary **missingness indicator flag** (`is_missing_col = 1 if NaN else 0`) *before* imputing with the train-fold median. Tree models and linear models can then use the missingness signal directly.

### B. Robust Scaling vs. StandardScaler Under Heavy Tails

Suppose your `amount` column in training is `[10, 11, 12, 13, 10_000]`:
- **`StandardScaler`:** $\mu = 2009.2$, $\sigma = 3995.4$. The normal values `[10, 11, 12, 13]` all collapse to `[-0.500, -0.499]`—their differences vanish!
- **`RobustScaler`:** Uses $\text{median} = 12$ and $\text{IQR} = Q_{75} - Q_{25} = 13 - 11 = 2$.
  $$x_{\text{robust}} = \frac{x - \text{median}}{\text{IQR}}$$
  The normal values become `[-1.0, -0.5, 0.0, +0.5]`, preserving full resolution even with a $10,000 outlier.

### C. Extreme Imbalance: PR-AUC, Class Weights & Bayes-Optimal Thresholds

```text
1:200 Fraud Dataset (1,000 positives, 200,000 negatives)
===========================================================================
  ROC-AUC: Measures TPR vs FPR. With 200,000 negatives, 2,000 false alarms
           is only FPR = 1%, so ROC-AUC looks great even with 33% precision!

  PR-AUC : Measures Precision vs Recall. Directly exposes false-alarm floods.
===========================================================================
```

**Should you use SMOTE or `class_weight`?**
- If you must oversample (e.g., SMOTE), it **must** happen strictly inside each training fold (`imblearn.pipeline.Pipeline`), never before CV.
- Even better on tabular data: keep the true data distribution, use `class_weight="balanced"` (or `scale_pos_weight = N_neg / N_pos` in XGBoost/LightGBM), **calibrate** probabilities if needed (Platt / isotonic), and tune the **decision threshold** to business cost.

**The Bayes-Optimal Threshold Formula:**

Suppose a False Positive (blocking a good user / manual review) costs $C_{FP}$, and a False Negative (missing a fraudster) costs $C_{FN}$. Flagging a transaction with predicted fraud probability $p$ is profitable whenever expected fraud loss exceeds review cost:

$$p \cdot C_{FN} \ge (1 - p) \cdot C_{FP} \implies p^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

**Concrete numbers:** If a false alarm costs $C_{FP} = \$5$ and a missed fraud costs $C_{FN} = \$200$:

$$p^* = \frac{5}{5 + 200} = 0.0244 \quad (2.44\%)$$

You should flag any transaction with $p \ge 2.44\%$—**not** $50\%$!

---

## 4. Code Walkthrough

### 1. `implementations/imbalance_outliers_scratch.py` (Pure Python, Zero Dependencies)
- `fit_robust_imputer_scaler()` & `transform_robust_imputer_scaler()`: Fits train-only median, IQR, and appends a binary `is_missing` indicator column for MNAR preservation.
- `compute_pr_auc()`: Computes exact Precision-Recall AUC using step-wise integration over sorted prediction scores.
- `compute_net_cost()` & `bayes_optimal_threshold()`: Demonstrates on a 1:200 synthetic fraud dataset how the naive `0.50` threshold misses almost all fraud and loses money, while $p^* = C_{FP} / (C_{FP} + C_{FN})$ minimizes total business loss.

### 2. `implementations/imbalanced_cv_pipeline.py` (Production Pattern)
- Builds a leak-free `Pipeline` with `RobustScaler`, `SimpleImputer(add_indicator=True)`, and `LogisticRegression(class_weight="balanced")`.
- Evaluates with `StratifiedKFold` using `average_precision` (PR-AUC) and optimizes the decision threshold out-of-fold for business cost.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **SMOTE vs. Class Weights + Thresholding:** SMOTE struggles in high dimensions (>30 features) and with categorical columns, and it destroys calibrated probabilities. Top industry teams almost always prefer `scale_pos_weight` / `class_weight` + post-hoc calibration + cost-optimal thresholding.
- **Clip vs. RobustScaler vs. Log1p:** For strictly positive heavy-tailed amounts (`amount > 0`), `log1p(amount)` followed by `StandardScaler` is often even cleaner than `RobustScaler` because it compresses orders of magnitude smoothly.

### Common Interview Traps
1. **"How do you handle 1:1000 class imbalance?"** — Never answer "Apply SMOTE to the dataset and check accuracy." Answer: "Use Stratified CV, evaluate PR-AUC / Brier score, preserve true priors or apply `class_weight` + calibration, and set the decision threshold via $C_{FP} / (C_{FP} + C_{FN})$."
2. **Using `class_weight="balanced"` and treating raw outputs as true probabilities:** Reweighting the loss shifts the predicted log-odds by $\log(N_{neg}/N_{pos})$. If downstream systems need true probabilities (e.g., expected value = $p \times \text{amount}$), you must recalibrate or undo the prior shift.

### Practice Plan
1. Run the pure-Python imbalance, MNAR, and cost-thresholding benchmark:
   ```bash
   python 02_data_engineering_and_datacentric_ai/03_missingness_outliers_imbalance/implementations/imbalance_outliers_scratch.py
   ```
2. (Optional, if `scikit-learn` is installed) Run the production CV pipeline:
   ```bash
   python 02_data_engineering_and_datacentric_ai/03_missingness_outliers_imbalance/implementations/imbalanced_cv_pipeline.py
   ```
3. Complete the exercise in `exercises/ex_01_imbalance_cost.py` and verify it:
   ```bash
   python 02_data_engineering_and_datacentric_ai/03_missingness_outliers_imbalance/exercises/verify_ex_01.py
   ```
