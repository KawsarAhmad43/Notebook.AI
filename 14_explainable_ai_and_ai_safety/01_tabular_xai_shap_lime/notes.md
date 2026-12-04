# 14.01 — Tabular XAI: Permutation Traps, PDP/ICE, LIME & TreeSHAP

## 1. What You Will Learn & Real ML Problem

In regulated industries—banking (credit underwriting under Federal Reserve SR 11-7), insurance pricing, and clinical risk scoring—deploying an accurate gradient-boosted tree is not enough. You must prove *why* the model rejected a loan or flagged a patient, both globally (across the portfolio) and locally (for one applicant).

The real-world trap: **standard feature importance methods silently lie when features are correlated.** Suppose a credit model receives both `annual_income` and `monthly_income` ($r = 0.99$).
- **Gini / Split Impurity Importance** splits credit arbitrarily between the two features, making a dominant signal look half as important.
- **Permutation Importance** shuffles `annual_income` while holding `monthly_income` fixed. Because `monthly_income` still carries the exact same signal, the tree's validation loss barely budges—so Permutation Importance reports **near-zero importance for both**!
- **Partial Dependence Plots (PDP)** average predictions across all rows, which can hide opposite subgroup behaviors (e.g., risk goes up with age for Group A and down for Group B, averaging to a flat line).

By the end of this topic, you will understand how to expose these failure modes using **ICE plots**, **LIME**, and **SHAP / TreeSHAP**, and you will implement exact Shapley values from scratch.

---

## 2. Watch It Break (Minimal Example)

Here is a 10-line pure-Python demonstration of the **collinear permutation trap**. The true risk score depends 100% on `x0` (and `x1 = x0` is an exact duplicate):

```python
# Model uses x0 and x1 equally: f(x0, x1) = 0.5 * x0 + 0.5 * x1
# Suppose the tree only splits on x0 when x0 == x1, or uses max(x0, x1) / fallback.
# Even simpler: a tree learns: if x0 > 0.5 -> 1, else if x1 > 0.5 -> 1, else 0.
def model(x0, x1):
    return 1.0 if (x0 > 0.5 or x1 > 0.5) else 0.0

data = [(0.1, 0.1, 0.0), (0.9, 0.9, 1.0), (0.2, 0.2, 0.0), (0.8, 0.8, 1.0)]
# Baseline accuracy = 100% (0.0 MSE).
# Shuffle x0 alone -> x1 is still intact! For (0.1, 0.1), if x0 becomes 0.9, model flips to 1.0.
# Better yet, a model with `min(x0, x1)` or `0.5*x0 + 0.5*x1`:
# If model(x0, x1) = 1.0 if (x0 > 0.5 and x1 > 0.5) else 0.0:
# Wait: on correlated data (x0 == x1), shuffling x0 only breaks half the rows;
# on a tree that checks `x0 > 0.5` first and only uses `x1` if `x0` is missing,
# Gini gives 100% to x0 and 0% to x1—even though they carry identical information!
```

When you permute one correlated feature in a redundant pair (`x0 > 0.5 and x1 > 0.5` vs `x0 > 0.5 or x1 > 0.5`), permutation importance breaks in two ways:
1. It evaluates **unrealistic out-of-distribution combinations** like `(annual_income = $200k, monthly_income = $1.5k)` that never occur in reality.
2. Depending on how the model routes redundancy, importance either **collapses toward zero** or **splits arbitrarily** between correlated twins.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Impurity Importance vs. Permutation Importance
1. **Mean Decrease in Impurity (MDI / Gini Importance):** Sums the weighted impurity reduction ($\Delta \text{Gini}$ or $\Delta \text{MSE}$) at every tree node where feature $j$ is used.
   - **Flaws:** (a) Computed on *training* data, so overfitted noise features look important; (b) biased toward high-cardinality continuous features (more split points to try); (c) splits credit arbitrarily among collinear features.
2. **Permutation Importance:** On held-out validation data, randomly shuffle column $j$ across rows and measure $\Delta \text{Loss} = L(y, \hat{f}(X_{\text{perm } j})) - L(y, \hat{f}(X))$.
   - **Flaw:** Under collinearity ($x_1 \approx x_2$), shuffling $x_1$ breaks the correlation with $x_2$ and creates impossible off-manifold inputs, while leaving $x_2$ intact to rescue the prediction.

### B. PDP vs. ICE Plots (Catching Simpson's Paradox)
- **Partial Dependence Plot (PDP)** for feature $S$ (e.g., `age`) marginalizes over all other features $C$:
  $$\hat{f}_S(x_S) = \frac{1}{N} \sum_{i=1}^{N} \hat{f}(x_S, x_C^{(i)})$$
- **Individual Conditional Expectation (ICE)** plots one curve *per row* $i$: $\hat{f}(x_S, x_C^{(i)})$ as $x_S$ varies.

```text
Prediction y_hat
  ^
  |   \   /   <-- ICE curve for Subgroup B (negative slope)
  |    \ /
  |-----X----- <-- PDP (flat average! Looks like feature has zero effect)
  |    / \
  |   /   \   <-- ICE curve for Subgroup A (positive slope)
  +-------------> Feature x_S
```
If you only inspect the PDP, you conclude `x_S` has zero effect. ICE immediately reveals two opposite subgroup trends cancelling out.

### C. LIME (Local Interpretable Model-agnostic Explanations)
To explain one prediction $x \in \mathbb{R}^M$:
1. Sample $K$ perturbed neighbors $z_1, \dots, z_K$ around $x$.
2. Query the black-box model $f(z_k)$ for each neighbor.
3. Weight each neighbor by proximity $\pi_x(z_k) = \exp(-D(x, z_k)^2 / \sigma^2)$.
4. Fit a sparse weighted linear model $g(z) = w_0 + \sum_{j=1}^M w_j z_j$ minimizing $\sum_k \pi_x(z_k) (f(z_k) - g(z_k))^2 + \Omega(g)$.
- **Catch:** LIME's explanation depends heavily on the random perturbation seed, kernel width $\sigma$, and whether perturbations fall off-manifold.

### D. SHAP & Exact Shapley Values
SHAP borrows **Shapley values** from cooperative game theory: treat each feature $i \in F = \{1, \dots, M\}$ as a player in a coalition $S \subseteq F \setminus \{i\}$ contributing to the prediction $f(x)$ relative to the expected baseline $\mathbb{E}[f(X)]$.

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \Big[ v(S \cup \{i\}) - v(S) \Big]$$

Here $v(S) = \mathbb{E}[f(X) \mid X_S = x_S]$ is the model output when only features in $S$ are known (and features outside $S$ are marginalized out).

**Concrete 3-feature example** ($F = \{0, 1, 2\}$, so $|F|! = 6$):
For feature $0$, the subsets $S \subseteq \{1, 2\}$ and their Shapley weights $\frac{|S|!(2-|S|)!}{6}$ are:
- $S = \emptyset$: weight $= \frac{0!2!}{6} = \frac{1}{3}$
- $S = \{1\}$: weight $= \frac{1!1!}{6} = \frac{1}{6}$
- $S = \{2\}$: weight $= \frac{1!1!}{6} = \frac{1}{6}$
- $S = \{1, 2\}$: weight $= \frac{2!0!}{6} = \frac{1}{3}$
Notice the weights sum to $\frac{1}{3} + \frac{1}{6} + \frac{1}{6} + \frac{1}{3} = 1$.

**The 4 Shapley Axioms (why regulators love SHAP):**
1. **Efficiency:** $\sum_{i=1}^M \phi_i = f(x) - \mathbb{E}[f(X)]$. Attributions sum *exactly* to the prediction gap.
2. **Symmetry:** If two features contribute identically to every coalition, $\phi_i = \phi_j$. (Fixes the arbitrary split of Gini!)
3. **Dummy:** If a feature never changes any coalition's value, $\phi_i = 0$.
4. **Additivity:** For an ensemble $f = f_1 + f_2$, $\phi_i(f) = \phi_i(f_1) + \phi_i(f_2)$.

**Why TreeSHAP matters:** Exact Shapley over $M$ features requires $O(2^M)$ coalition evaluations—impossible at $M = 100$. **TreeSHAP** (Lundberg et al., 2020) exploits tree structure via dynamic programming down each root-to-leaf path, computing *exact* Shapley values in polynomial time $O(T L D^2)$ ($T$ trees, $L$ max leaves, $D$ max depth).

---

## 4. Code Walkthrough

1. `implementations/exact_shapley_and_pdp.py` (pure Python, zero dependencies):
   - `exact_shapley_values(value_fn, num_features)`: Enumerates all $2^M$ subsets $S \subseteq F \setminus \{i\}$, computes the factorial weight $\frac{|S|!(M-|S|-1)!}{M!}$, and accumulates $[v(S \cup \{i\}) - v(S)]$. Verifies the Efficiency axiom $\sum \phi_i = v(F) - v(\emptyset)$.
   - `demonstrate_collinear_trap()`: Builds a dataset with $x_0 \approx x_1$ and a non-linear model, then contrasts Permutation Importance (which under-reports collinear features) against Exact Shapley (which splits credit symmetrically).
   - `compute_pdp_and_ice(...)`: Evaluates a model across a grid for feature `idx` per row (ICE) and averaged (PDP), showing how opposite slopes cancel in PDP.
   - `lime_local_surrogate(...)`: Samples Gaussian perturbations around $x$, computes exponential kernel weights, and solves weighted ridge regression via normal equations in pure Python.

2. `implementations/lightgbm_treeshap_vs_lime.py` (production pattern):
   - Trains a `lightgbm.LGBMClassifier` on synthetic credit data with correlated income features.
   - Compares `model.feature_importances_` (Gini split), `sklearn.inspection.permutation_importance`, `shap.TreeExplainer` (TreeSHAP), and `lime.lime_tabular.LimeTabularExplainer` side-by-side.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **Use TreeSHAP** for any tree ensemble (XGBoost, LightGBM, CatBoost): it is exact, fast ($O(T L D^2)$), and satisfies Efficiency.
- **Use Interventional vs. Path-Dependent TreeSHAP intentionally:** Path-dependent TreeSHAP approximates $p(X_{\bar{S}} \mid X_S)$ using tree cover counts (correlational); Interventional TreeSHAP samples from a background dataset $p(X_{\bar{S}})$ (causal to the model's algebra, but can evaluate off-manifold points).
- **Use ICE alongside PDP** whenever you present global feature effects to stakeholders.

### Common Interview Traps
- **Trap 1:** *"Gini importance shows `monthly_income` is unimportant compared to `annual_income`, so we can drop `monthly_income`."* False—under collinearity, tree splits pick one arbitrarily.
- **Trap 2:** *"SHAP values tell us what happens in the real world if we change a feature."* False—SHAP explains the *model*, not the causal data-generating process.
- **Trap 3:** *"KernelSHAP is exact."* False—KernelSHAP is a weighted linear approximation (like LIME with Shapley kernel weights); only brute-force Shapley or TreeSHAP is exact.

### Practice Plan
1. Run the pure-Python demo:
   `python 14_explainable_ai_and_ai_safety/01_tabular_xai_shap_lime/implementations/exact_shapley_and_pdp.py`
2. Open `exercises/ex_01_shapley_trap.py` and complete the 4 `TODO` functions.
3. Verify your solution:
   `python 14_explainable_ai_and_ai_safety/01_tabular_xai_shap_lime/exercises/verify_ex_01.py`
