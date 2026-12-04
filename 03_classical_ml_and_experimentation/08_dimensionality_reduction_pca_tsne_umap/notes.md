# 03.08 — Dimensionality Reduction: PCA (SVD), LDA, t-SNE & UMAP (From Scratch)

## 1. What You Will Learn & Real ML Problem

Suppose you have 1,536-dimensional text embeddings from an LLM or 784-pixel grayscale images. Storing and searching 1,536 floats per row is slow, noisy features hurt downstream models, and humans cannot see 1,536D space.
- **PCA** compresses vectors linearly while keeping maximum variance (e.g., 1,536D $\to$ 128D for fast retrieval).
- **Fisher LDA** projects data onto directions that maximize separation between known class labels.
- **t-SNE** and **UMAP** bend high-dimensional neighborhoods down to 2D so you can visually inspect clusters, label errors, and LLM representation spaces.

---

## 2. Watch It Break (Minimal Example)

Two classic mistakes break dimensionality reduction:

1. **Running PCA without centering or scaling:**
```python
# Feature 0: height in meters (1.5 - 2.0), Feature 1: salary in dollars (30k - 200k)
# Without StandardScaler, Var(salary) = 2,500,000,000 while Var(height) = 0.02
pca = PCA(n_components=1).fit(unscaled_data)
# Principal Component 1 is literally [0.000, 1.000] — it just copies salary!
```

2. **Measuring global distances in a t-SNE plot:**
```python
# Cluster A is at (-20, 0), Cluster B is at (+20, 0), Cluster C is at (+25, 0)
# Mistake: claiming "B is 8x closer to C than to A in the original 512D space."
# Why it breaks: t-SNE only preserves LOCAL neighborhoods; global inter-cluster
# distances and cluster sizes depend heavily on perplexity and random seed!
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. PCA via Covariance / SVD
**Goal:** Find $k$ orthogonal unit vectors $v_1, \dots, v_k$ such that projecting centered data $X_c = X - \mu$ onto them preserves the **maximum possible variance** (equivalently, minimizes squared reconstruction error).

1. **Center the data:** $\mu = \frac{1}{N}\sum_{i=1}^N x_i$, $X_c = X - \mu$.
2. **SVD equivalence:** Every centered matrix factors as $X_c = U \Sigma V^T$. The columns of $V$ are the eigenvectors of the covariance matrix $C = \frac{1}{N-1} X_c^T X_c$, and the eigenvalues are $\lambda_j = \frac{\sigma_j^2}{N-1}$.
3. **Power Iteration + Deflation:** Pick a random unit vector $v$, repeatedly compute $v \leftarrow \frac{C v}{\|C v\|}$ until it locks onto the top eigenvector. Then subtract its contribution (**Hotelling deflation**): $C \leftarrow C - \lambda_1 v_1 v_1^T$, and repeat for $v_2, \dots, v_k$.
4. **Project & Reconstruct:**
   $$Z = X_c V_k, \qquad \hat{X} = Z V_k^T + \mu$$

**Concrete 2D $\to$ 1D Example:**
Suppose 3 centered points are $(-2, -2), (0, 0), (2, 2)$.
- Covariance $C = \begin{bmatrix} 4 & 4 \\ 4 & 4 \end{bmatrix}$.
- Top eigenvector $v_1 = [0.7071, 0.7071]^T$ with $\lambda_1 = 8$ (100% of variance!).
- Projections $Z = [-2.828, 0, +2.828]$, reconstruction error $= 0$.

---

### B. Fisher LDA (Supervised Projection)
PCA ignores labels. Sometimes the direction of largest variance is *orthogonal* to the direction that separates classes!

```
PCA direction (max total variance) --->  /    Class 0: o o o o
                                        /     Class 1: x x x x
LDA direction (max class separation) -> |  (projects o's left, x's right)
```

Fisher LDA maximizes the ratio of **between-class scatter** $S_B$ to **within-class scatter** $S_W$:
$$S_W = \sum_{c} \sum_{x \in c} (x - \mu_c)(x - \mu_c)^T, \qquad S_B = \sum_{c} N_c (\mu_c - \mu)(\mu_c - \mu)^T$$
The optimal projection directions are the top eigenvectors of $S_W^{-1} S_B$ (at most $C - 1$ non-zero components for $C$ classes).

---

### C. t-SNE (Local Manifold Visualization)
In 100D space, there is vastly more "volume" at medium distances than in 2D. If you try to map Gaussian probabilities directly to 2D, moderately distant points get crushed together (**the crowding problem**).

t-SNE solves this in 3 steps:
1. **High-dim Gaussian affinities ($P$):** For each point $i$, convert distances to probabilities $p_{j|i} \propto \exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)$. Binary search $\sigma_i$ so the entropy matches $\log(\text{perplexity})$ (effective neighborhood size, typically `5–50`). Symmetrize: $p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}$.
2. **Low-dim Student-t affinities ($Q$):** Use a heavy-tailed Student-t distribution ($df = 1$):
   $$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{a \neq b}(1 + \|y_a - y_b\|^2)^{-1}}$$
   Heavy tails let moderately distant points spread out in 2D without crushing local clusters.
3. **Gradient Descent on $KL(P \| Q)$:** Minimize $\sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$ with momentum and early exaggeration ($4 \times P$ for the first 50 steps so clusters form cleanly).

---

### D. UMAP Intuition
UMAP builds a **fuzzy simplicial $k$-NN graph** in high dimensions (each point connects to its $k$ nearest neighbors with smoothly decaying edge weights) and optimizes a 2D graph layout using **binary cross-entropy** instead of KL divergence. Because cross-entropy penalizes *both* pulling non-neighbors together and pushing neighbors apart, UMAP preserves more global topology than t-SNE and runs much faster on large datasets.

---

## 4. Code Walkthrough

### `implementations/dim_reduction_scratch.py` (Zero-Dependency Pure Python)
1. **`PCA`** (lines 42–117): Centers `X`, builds the $D \times D$ covariance matrix, runs `n_power_iters` of `C @ v` with Gram-Schmidt orthogonalization + Hotelling deflation for each component, and implements `transform` and `inverse_transform`.
2. **`FisherLDA`** (lines 120–178): Computes $S_W + \text{reg}\cdot I$ and $S_B$, inverts $S_W$ via Gauss-Jordan elimination (`invert_matrix`), and extracts top eigenvectors of $S_W^{-1} S_B$.
3. **`TSNE`** (lines 181–273): `_compute_joint_p` binary-searches `beta = 1/(2*sigma^2)` for every point to hit `log(perplexity)`; `fit_transform` computes Student-t `Q`, exact gradient $4\sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \|y_i - y_j\|^2)^{-1}$, and updates `Y` with momentum + early exaggeration.

### `implementations/production_dim_reduction.py`
Shows `PCA(n_components=0.95)`, `LinearDiscriminantAnalysis`, `TSNE(init="pca")` (after 50D PCA pre-compression), and `UMAP`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Interpreting t-SNE cluster sizes and distances:** Empty space and cluster diameter in t-SNE are artifacts of perplexity, not true density or distance.
2. **Data leakage with PCA/LDA:** Always fit `StandardScaler` and `PCA`/`LDA` **only on `X_train`**, then call `.transform(X_val)`. Fitting on the full dataset leaks test variance and class means.
3. **t-SNE has no `.transform()` for new points:** t-SNE is non-parametric (it optimizes $Y$ coordinates directly). If you need to project new streaming points, use PCA, LDA, or parametric UMAP.

### Practice Plan
```bash
python implementations/dim_reduction_scratch.py
python exercises/ex_01_dim_reduction.py
python exercises/verify_ex_01.py
```
