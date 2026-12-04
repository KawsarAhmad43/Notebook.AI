# 03.05 — CART Decision Trees, Random Forests & AdaBoost (From Scratch)

## 1. What You Will Learn & Real ML Problem
Suppose you are predicting loan defaults from tabular data: `income`, `credit_score`, `debt_ratio`. Linear models draw a single straight cut, which fails when risk lives in rectangular pockets (e.g., *high debt AND low income* OR *very low credit score*).

A **CART Decision Tree** carves space into readable `if-else` boxes. Yet a single deep tree is unstable: flip 5 rows in the training set and the whole tree structure can change!
- **Random Forest (Bagging)** tames that variance by averaging many independent trees trained on random subsets of rows and features.
- **AdaBoost (Boosting)** goes the opposite direction: it takes weak 1-split trees (**stumps**) and trains them sequentially, forcing each new stump to focus on the mistakes of previous stumps.

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you fit a single 1-split decision stump on an XOR-style quadrant dataset (positive when `x1` and `x2` have the same sign):

```python
# Class 1: (+, +) and (-, -) | Class 0: (+, -) and (-, +)
# A single stump can only cut along ONE axis: e.g., x1 <= 0.0
# Left side has 50% Class 1 and 50% Class 0 -> 50% accuracy (coin flip)!
```

**Why it broke:** A single axis-aligned cut cannot isolate diagonal quadrants. You need either deeper recursive splits (CART), an ensemble of diverse trees (Random Forest), or weighted combinations of stumps across both axes (AdaBoost).

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. CART Decision Trees (Gini, Entropy, MSE)
At each node, CART checks every feature `j` and every midpoint threshold `t` to find the split `(j, t)` that makes the left and right child nodes as **pure** as possible.

1. **Gini Impurity (Classification):**
   `Gini = 1 - sum_c (p_c)^2`
   - Pure node (`[10, 0]`): `1 - (1.0^2 + 0.0^2) = 0.0` (best).
   - 50/50 split (`[5, 5]`): `1 - (0.5^2 + 0.5^2) = 0.5` (worst for 2 classes).
2. **Entropy (Classification):**
   `Entropy = -sum_c p_c * log2(p_c)` (`0.0` when pure, `1.0` when 50/50).
3. **MSE Variance Reduction (Regression):**
   `MSE = (1 / N) * sum((y_i - mean(y))^2)`

We pick the split maximizing **Information Gain**:
`Gain = Impurity(parent) - [ (N_left / N) * Impurity(left) + (N_right / N) * Impurity(right) ]`

```
        [ x1 <= 0.2 ? ]  (Gini = 0.50)
         /           \
      True           False
       /               \
 [ x2 <= -0.1 ? ]    [ Class 1 ]
```

---

### B. Random Forests (Bagging + Feature Subsampling)
A single deep tree has **low bias, high variance** (it overfits noise). Random Forest reduces variance by averaging `T` decorrelated trees:
1. **Bootstrap Sampling:** Each tree trains on `N` rows sampled *with replacement* (~63.2% unique rows, leaving ~36.8% "out-of-bag").
2. **Feature Subsampling (`sqrt(p)`):** At every split, each tree only considers a random subset of `sqrt(p)` features! Without this, one dominant feature would make all `T` trees look identical, killing the benefit of averaging.
3. **Prediction:** Majority vote across all `T` trees.

---

### C. AdaBoost (Adaptive Boosting)
Instead of deep independent trees, AdaBoost builds `T` **decision stumps** (`max_depth = 1`) sequentially on labels `y_i in {-1, +1}`:
1. Start with equal sample weights: `w_i = 1 / N`.
2. Train stump `t` using `w_i` inside Gini impurity (misclassifying heavy-weight points hurts more!).
3. Compute weighted error `err_t = sum(w_i for misclassified i)`.
4. Compute the stump's voting power:
   `alpha_t = 0.5 * ln((1 - err_t) / err_t)`
   *(If `err_t = 0.1`, `alpha_t = 1.10`. If `err_t = 0.5`, `alpha_t = 0.0`.)*
5. Update weights and normalize so `sum(w_i) = 1`:
   `w_i <- w_i * exp(-alpha_t * y_i * pred_i)`
   - Correct (`y_i * pred_i = +1`): weight shrinks by `exp(-alpha_t)`.
   - Wrong (`y_i * pred_i = -1`): weight grows by `exp(+alpha_t)` so the next stump focuses on it!
6. Final prediction: `sign(sum_t alpha_t * stump_t(x))`.

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/trees_rf_adaboost_scratch.py`](implementations/trees_rf_adaboost_scratch.py):
   - `gini_impurity(y, sample_weights)` handles both unweighted counts and AdaBoost sample weights.
   - `CARTDecisionTree._best_split` tests midpoint thresholds `(vals[k] + vals[k+1]) / 2` across `max_features` randomly sampled columns.
   - `RandomForestClassifier.fit` draws bootstrap indices `[rng.randrange(n) for _ in range(n)]` and sets `max_features = int(sqrt(d))`.
   - `AdaBoostClassifier.fit` maps `{0, 1} -> {-1, +1}`, fits `CARTDecisionTree(max_depth=1)` with `sample_weights`, computes `alpha`, and reweights.
2. [`implementations/production_trees_rf_adaboost.py`](implementations/production_trees_rf_adaboost.py):
   - Demonstrates `DecisionTreeClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, and compares Gini importance vs `permutation_importance` when a noisy high-cardinality ID column is present.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Random Forests:** Reliable, low-tuning baseline for tabular classification/regression and anomaly scoring. Hard to overfit with more trees (`n_estimators`).
- **AdaBoost:** Historical bridge from simple stumps to Gradient Boosting (XGBoost/LightGBM), which generalizes AdaBoost to arbitrary differentiable losses.

### Interview Traps
1. **"Why shouldn't you trust Gini `feature_importances_` on tabular data with user IDs or zip codes?"** High-cardinality features offer many split points and inflate Gini impurity reduction by pure chance. Always verify with **Permutation Importance** on a validation set!
2. **"Does adding more trees to a Random Forest overfit?"** No—averaging more independent trees reduces variance without increasing bias. (Adding more trees to *Boosting*, however, can overfit noisy labels!)
3. **"Do decision trees need `StandardScaler`?"** No—tree splits (`x_j <= t`) are invariant to monotonic scaling of features.

### Practice Plan
```bash
python 03_classical_ml_and_experimentation/05_trees_rf_and_adaboost/implementations/trees_rf_adaboost_scratch.py
python 03_classical_ml_and_experimentation/05_trees_rf_and_adaboost/exercises/verify_ex_01.py
```
