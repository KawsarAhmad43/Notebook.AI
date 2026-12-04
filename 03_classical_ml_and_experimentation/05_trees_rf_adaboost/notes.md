# 03.05 — CART Decision Trees, Random Forests & AdaBoost (From Scratch)

## 1. What You Will Learn & Real ML Problem
Suppose you are predicting loan defaults from tabular data: `income`, `credit_score`, `age`, and `user_id` (a random 6-digit ID). Linear models struggle when rules are non-linear (e.g., *"high risk if income < $30k AND credit_score < 620"*).

**Decision Trees (CART)** learn readable `if-else` rules automatically. Yet a single deep tree has a major flaw: it memorizes tiny quirks in the training set (high variance). Two classic ensemble methods fix this in opposite ways:
1. **Random Forest (Bagging):** Trains many deep, independent trees on random subsets of rows and features, then averages their votes.
2. **AdaBoost (Boosting):** Trains tiny 1-split trees (**stumps**) sequentially, forcing each new stump to focus on the examples the previous stumps got wrong.

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you grow a single deep CART tree on noisy data:

```python
# Dataset: noisy XOR quadrants (6% flipped labels) + 2 pure-noise columns
# deep_tree = CARTDecisionTree(max_depth=12).fit(X_train, y_train)
# Result: Train Accuracy = 99.4%, Test Accuracy = 78.8%!
```

**Why it broke:** A depth-12 tree keeps splitting until every noisy outlier sits in its own private leaf. It achieves nearly 100% on training data and drops over 20% on unseen test data.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. CART Decision Tree (Recursive Splitting)
At each node, CART checks every feature `j` and every threshold `t` between sorted values, splitting rows into `Left (x_j <= t)` and `Right (x_j > t)`.

How does it pick the best split? It minimizes **Impurity**:
- **Gini Impurity (Classification):**
  `Gini = 1 - sum_c (p_c)^2`
  - Pure node `[1, 1, 1, 1]`: `1 - 1^2 = 0.0` (best!)
  - 50/50 split `[1, 1, -1, -1]`: `1 - (0.5^2 + 0.5^2) = 0.5` (worst for 2 classes!)
- **Entropy (Classification):**
  `Entropy = -sum_c p_c * log2(p_c)` (0.0 when pure, 1.0 at 50/50).
- **MSE Variance Reduction (Regression):**
  `MSE = mean((y_i - mean(y))^2)`

**Information Gain** = `Impurity(parent) - [ (N_left/N)*Impurity(left) + (N_right/N)*Impurity(right) ]`.
CART greedily picks the `(feature, threshold)` with the highest Information Gain and recurses until `max_depth` or `min_samples_split`.

---

### B. Random Forest: Bagging + Feature Subsampling
Why not just train 25 trees on the same dataset? Because every tree would make the exact same splits!
Random Forest injects **two** sources of randomness so trees are de-correlated:
1. **Bootstrap Sampling (Bagging):** Each tree trains on `N` rows sampled *with replacement* (~63.2% unique rows per tree).
2. **Feature Subsampling:** At every split, the tree only considers `sqrt(d)` random features (so one dominant feature doesn't make all trees identical).

```
Training Data (N, d)
  ├──> Bootstrap 1 + sqrt(d) feats ──> Tree 1 ──> vote: +1
  ├──> Bootstrap 2 + sqrt(d) feats ──> Tree 2 ──> vote: -1   ==> Majority Vote: +1
  └──> Bootstrap T + sqrt(d) feats ──> Tree T ──> vote: +1
```
Averaging independent trees cuts variance dramatically without increasing bias.

---

### C. AdaBoost: Sequential Reweighting of Mistakes
Instead of parallel deep trees, AdaBoost chains **weak learners** (depth-1 stumps, `max_depth=1`) sequentially:
1. Start with equal sample weights: `w_i = 1 / N`.
2. Train stump `t` using `w_i` (mistakes on heavy-weight samples cost more Gini impurity!).
3. Compute weighted error `err_t = sum(w_i for misclassified i)`.
4. Compute stump voting power:
   `alpha_t = 0.5 * ln((1 - err_t) / err_t)`
   - Notice: if `err_t = 0.1`, `alpha_t = 1.10` (strong vote). If `err_t = 0.5` (coin flip), `alpha_t = 0.0` (useless).
5. Update sample weights:
   `w_i <- w_i * exp(-alpha_t * y_i * pred_i)` and normalize `sum(w) = 1`.
   - If `y_i == pred_i` (`y_i * pred_i = +1`): weight **shrinks** by `exp(-alpha_t)`.
   - If `y_i != pred_i` (`y_i * pred_i = -1`): weight **grows** by `exp(+alpha_t)`!
6. Final prediction: `sign(sum_t alpha_t * stump_t(x))`.

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/trees_rf_adaboost_scratch.py`](implementations/trees_rf_adaboost_scratch.py):
   - `CARTDecisionTree` supports `gini`, `entropy`, and `mse`, plus optional `sample_weights` (for AdaBoost) and `max_features` (for Random Forest).
   - `RandomForestClassifier` creates `n_estimators` bootstrap samples, sets `max_features = int(sqrt(d))`, and takes majority votes.
   - `AdaBoostClassifier` maintains normalized sample weights `w`, fits depth-1 `CARTDecisionTree` stumps, computes `alpha_t`, and scales misclassified weights upward.
2. [`implementations/production_trees_rf_adaboost.py`](implementations/production_trees_rf_adaboost.py):
   - Demonstrates `DecisionTreeClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, and exposes the **Gini importance trap** using `permutation_importance` on a random ID column.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Random Forests:** The go-to low-tuning tabular baseline (credit scoring, churn, medical triage). Hard to overfit with more trees.
- **AdaBoost:** Historical bridge from weak stumps to modern Gradient Boosting (XGBoost/LightGBM). Sensitive to noisy outliers because exponential loss blows up weights on mislabeled points.

### Interview Traps
1. **"Why is Gini feature importance misleading?"** Gini importance is biased toward **high-cardinality** features (like `user_id` or zip codes) because they offer more split points to memorize training noise. Always check **Permutation Importance** on a validation set!
2. **"Do Decision Trees need `StandardScaler`?"** No! Trees only compare `x_j <= threshold`, which is invariant to monotonic scaling.
3. **"Does adding more trees in Random Forest cause overfitting?"** Usually no—averaging more independent trees reduces variance. In contrast, too many rounds in AdaBoost *can* overfit noisy labels.

### Practice Plan
```bash
python 03_classical_ml_and_experimentation/05_trees_rf_and_adaboost/implementations/trees_rf_adaboost_scratch.py
python 03_classical_ml_and_experimentation/05_trees_rf_adaboost/exercises/verify_ex_01.py
```
