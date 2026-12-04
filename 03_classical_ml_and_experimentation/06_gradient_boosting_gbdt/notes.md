# 03.06 — Gradient Boosting, XGBoost, LightGBM & CatBoost (From Scratch)

## 1. What You Will Learn & Real ML Problem

Imagine you are building a credit-risk model on 100,000 loan applications with columns like `annual_income`, `debt_to_income`, `credit_history_months`, and `num_late_payments`.
- A **single decision tree** is too weak (high bias if shallow) or memorizes noise (high variance if deep).
- A **Random Forest** averages 200 independent trees, which lowers variance, but it never fixes the systematic bias of those trees. Every tree makes the same blind spots on hard edge cases.

**Gradient Boosted Decision Trees (GBDTs)** fix this by training trees **sequentially**. Each new tree focuses specifically on the mistakes (gradients) left behind by all previous trees. Adding **2nd-order Taylor approximations** (XGBoost) and **quantile histogram binning** (LightGBM) turns this idea into the fastest, most accurate tabular model family in industry.

By the end of this lesson, you will understand:
1. How Gradient Boosting works as **functional gradient descent**.
2. Why XGBoost uses both **1st-order gradients ($g_i$)** and **2nd-order Hessians ($h_i$)** to compute exact leaf weights and split gains.
3. How LightGBM speeds up split finding from $O(N \cdot F)$ to $O(B \cdot F)$ with **quantile histograms**, **GOSS**, and **EFB** — plus why leaf-wise growth can overfit.
4. How CatBoost prevents target leakage with **ordered target encoding** and **oblivious (symmetric) trees**.

---

## 2. Watch It Break (Minimal Example)

What happens if you train a GBDT with **zero regularization** (`reg_lambda=0`), **no shrinkage** (`learning_rate=1.0`), and deep trees on noisy data? Each tree aggressively memorizes individual noise spikes, so training loss drops to zero while validation loss explodes:

```python
# Broken GBDT configuration: aggressive step size + no L2 regularization
model = SecondOrderGBDT(
    n_estimators=50,
    learning_rate=1.0,   # Full step: over-commits to noisy residuals
    max_depth=6,         # Deep trees memorize individual rows
    reg_lambda=0.0,      # No penalty on extreme leaf weights -G / H
    gamma=0.0,           # Splits even on tiny 0.0001 noise gains
)
model.fit(X_train, y_train, X_val, y_val)
# Result: Train MSE -> 0.0002, Validation MSE -> climbs upward after round 4!
```

**Why it breaks:** When a leaf has only 1 or 2 samples with small Hessian $h_i$, $-G / (H + 0)$ can produce a massive leaf weight that fits a single outlier. Without `learning_rate` shrinkage (typically `0.03–0.15`) and `reg_lambda > 0`, boosting turns from a smooth corrector into a noise amplifier.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Functional Gradient Descent (The Core Intuition)
In linear regression, you update a weight vector: $w \leftarrow w - \eta \nabla_w L$.
In **Gradient Boosting**, there is no single weight vector — your prediction $\hat{y}_i$ is the sum of outputs from $M$ trees:

$$\hat{y}_i^{(M)} = \hat{y}_i^{(0)} + \sum_{m=1}^{M} \eta \cdot f_m(x_i)$$

Instead of updating parameters, each round $m$ fits a new tree $f_m(x)$ to point in the **negative gradient direction** of the loss with respect to the current predictions $\hat{y}_i^{(m-1)}$.

For **Mean Squared Error** $L(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$:
- Gradient: $g_i = \frac{\partial L}{\partial \hat{y}_i} = \hat{y}_i - y_i$
- Negative gradient (residual): $-g_i = y_i - \hat{y}_i$

So for MSE, fitting a tree to the negative gradient is literally fitting a tree to the **residuals** (what is left over).

```
Round 0: Base prediction = mean(y) = 100
         Row 1 true y = 130  --> residual = +30
         Row 2 true y =  85  --> residual = -15

Round 1: Tree_1 predicts +25 for Row 1, -12 for Row 2
         With learning_rate = 0.5:
         New pred Row 1 = 100 + 0.5*(+25) = 112.5  (residual shrinks to +17.5)
         New pred Row 2 = 100 + 0.5*(-12) =  94.0  (residual shrinks to  -9.0)
```

---

### B. XGBoost: 2nd-Order Taylor Approximation ($g_i$ and $h_i$)
For losses like **Log-Loss** (binary classification), residuals alone do not tell you how curved the loss is. A sample with predicted probability $p = 0.50$ has steep curvature ($h = 0.25$), while a sample at $p = 0.99$ is nearly flat ($h = 0.0099$).

XGBoost approximates the loss at round $m$ using a **2nd-order Taylor expansion** plus an L2 penalty $\frac{1}{2}\lambda w_j^2$ on every leaf weight $w_j$ and a split cost $\gamma$ per leaf:

$$\mathcal{L}^{(m)} \approx \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T$$

where for leaf $j$:
- $G_j = \sum_{i \in j} g_i$ (sum of 1st-order gradients)
- $H_j = \sum_{i \in j} h_i$ (sum of 2nd-order Hessians)

Take the derivative with respect to $w_j$ and set it to zero:
$$G_j + (H_j + \lambda) w_j = 0 \implies w_j^* = -\frac{G_j}{H_j + \lambda}$$

Plug $w_j^*$ back in to get the leaf's optimal objective score: $-\frac{1}{2}\frac{G_j^2}{H_j + \lambda}$.
Therefore, splitting a parent node $(G, H)$ into Left $(G_L, H_L)$ and Right $(G_R, H_R)$ gives **Split Gain**:

$$\text{Gain} = \frac{1}{2}\left(\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right) - \gamma$$

#### Concrete 4-Sample Walkthrough
Suppose we are doing binary classification ($\text{Log-Loss}$), $\lambda = 1.0$, $\gamma = 0.1$, and 4 rows land in a node with current probabilities:
- Row 1 ($y=1, p=0.2$): $g_1 = 0.2 - 1 = -0.8$, $h_1 = 0.2(0.8) = 0.16$
- Row 2 ($y=1, p=0.4$): $g_2 = 0.4 - 1 = -0.6$, $h_2 = 0.4(0.6) = 0.24$
- Row 3 ($y=0, p=0.6$): $g_3 = 0.6 - 0 = +0.6$, $h_3 = 0.6(0.4) = 0.24$
- Row 4 ($y=0, p=0.8$): $g_4 = 0.8 - 0 = +0.8$, $h_4 = 0.8(0.2) = 0.16$

Suppose a feature splits $\{1, 2\}$ Left and $\{3, 4\}$ Right:
- **Parent:** $G = 0.0$, $H = 0.80 \implies \frac{G^2}{H+\lambda} = 0$
- **Left:** $G_L = -1.4$, $H_L = 0.40 \implies w_L^* = -\frac{-1.4}{0.4+1.0} = +1.0$, score $= \frac{1.96}{1.4} = 1.40$
- **Right:** $G_R = +1.4$, $H_R = 0.40 \implies w_R^* = -\frac{+1.4}{0.4+1.0} = -1.0$, score $= \frac{1.96}{1.4} = 1.40$
- **Gain:** $0.5 \times (1.40 + 1.40 - 0) - 0.1 = 1.30 > 0 \implies$ **Accept split!**

---

### C. LightGBM: Quantile Histograms, GOSS, EFB & Leaf-Wise Growth
Sorting every feature at every node takes $O(N \log N)$ per feature. LightGBM makes this dramatically faster:
1. **Quantile Histogram Binning:** Before training, each continuous feature is bucketed into $B$ quantile bins (e.g., $B = 255$). At each node, we accumulate `hist_g[bin]` and `hist_h[bin]` in one pass ($O(N)$), then scan only $B$ bins ($O(B)$) to find the exact best split.
2. **GOSS (Gradient-based One-Side Sampling):** Rows with tiny $|g_i|$ are already well-predicted. Keep all top-$a\%$ large-gradient rows, randomly sample $b\%$ of the small-gradient rows, and scale their gradients by $\frac{1-a}{b}$ so the gradient distribution stays unbiased.
3. **EFB (Exclusive Feature Bundling):** Sparse one-hot features rarely take nonzero values at the same time; LightGBM bundles them into a single feature to cut memory and scan time.
4. **Leaf-Wise vs Depth-Wise Growth:**

```
Depth-Wise (XGBoost default)          Leaf-Wise (LightGBM default)
         [Root]                                 [Root]
        /      \                               /      \
     [L1]      [R1]                         [L1]      [R1]
    /   \     /   \                                  /   \
  [L2] [R2] [L3] [R3]                              [L2]  [R2]
                                                         /   \
                                                       [L3]  [R3]
Splits every node at level d          Always splits the single leaf with max Gain
before moving to level d+1.           -> Lower loss faster, but can overfit small data!
```

---

### D. CatBoost: Oblivious Trees & Ordered Target Encoding
- **Symmetric (Oblivious) Trees:** Every node at the same depth uses the **exact same feature and threshold**. Prediction becomes a fast bit-mask lookup, and the strong structural symmetry acts as built-in regularization.
- **Ordered Target Encoding:** Computing `mean(y | category)` on the entire training set leaks the row's own label into its feature. CatBoost sorts rows in a random permutation and encodes row $i$ using only rows $1 \dots i-1$ that came before it.

---

## 4. Code Walkthrough

### `implementations/gbdt_scratch.py` (Zero-Dependency Pure Python)
1. **`QuantileHistogramBinner`** (lines 24–60): Sorts each feature column once in `.fit(X)` and extracts up to `max_bins - 1` quantile thresholds. `.transform(X)` uses binary search to map every float to an integer bin index `0..B-1`.
2. **`SecondOrderTree`** (lines 76–164):
   - `_leaf_weight(G, H)` computes $-G / (H + \lambda)$.
   - `_build(...)` loops over features, accumulates `hist_g` and `hist_h` in $O(N_{\text{node}})$, and sweeps bins left-to-right in $O(B)$ checking `min_child_hessian` and computing `Gain`. If `best_gain <= 0`, it stops and returns a `TreeNode(weight=leaf_w)`.
3. **`SecondOrderGBDT`** (lines 167–258):
   - Initializes `base_score` to `mean(y)` (MSE) or `log(p/(1-p))` (Log-Loss).
   - Each boosting round computes `(g, h)` via `_compute_grad_hess`, fits a `SecondOrderTree`, and updates `raw_train` and `raw_val` by `learning_rate * tree.predict(X)`.

### `implementations/production_gbdt.py`
Demonstrates `HistGradientBoostingClassifier` (Scikit-Learn's built-in histogram GBDT), `XGBClassifier` (`tree_method="hist"`, `reg_lambda`, `early_stopping_rounds`), and `LGBMClassifier` (`num_leaves`, `min_child_samples`, `early_stopping`).

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### When to Use What
- **Tabular data (finance, fraud, churn, pricing, ads CTR):** GBDTs beat neural networks on accuracy, training speed, and missing-value handling 80%+ of the time.
- **XGBoost vs LightGBM vs CatBoost:**
  - Use **LightGBM** for large datasets ($>100\text{k}$ rows) where histogram speed matters.
  - Use **CatBoost** when you have many high-cardinality categorical columns or want strong out-of-the-box defaults.
  - Use **XGBoost** when you want battle-tested deployment ecosystem support and `monotone_constraints`.
- **When NOT to use GBDTs:** Unstructured data (images, audio, raw text), or problems requiring **extrapolation** beyond the training range (trees predict constant piecewise values outside observed min/max).

### Common Interview Traps
1. **LightGBM overfitting trap:** Setting `num_leaves=255` with default `max_depth=-1` on a small dataset without increasing `min_child_samples` (e.g., `50–100`). Leaf-wise growth creates deep, narrow branches that memorize noise.
2. **Confusing Random Forest vs GBDT hyperparameters:** RF uses deep trees (`max_depth=None`) in parallel to reduce variance; GBDT uses **shallow trees** (`max_depth=3..8`) sequentially to reduce bias.
3. **Forgetting `scale_pos_weight` or calibration:** GBDTs on imbalanced data predict skewed probabilities if resampled without recalibration.

### Practice Plan
Run the scratch implementation and complete the exercise:
```bash
python implementations/gbdt_scratch.py
python exercises/ex_01_gbdt.py
python exercises/verify_ex_01.py
```
