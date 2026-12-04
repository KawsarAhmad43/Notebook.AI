# 03.09 — Hybrid & Semi-Supervised ML: Pseudo-Labeling, Label Propagation & Co-Training

## 1. What You Will Learn & Real ML Problem

In real companies, raw data is cheap and labels are expensive. You might have **500 doctor-verified X-rays** (or fraud investigations) and **500,000 unlabeled ones**.
- If you train a supervised model on just the 500 labeled examples, it overfits or draws a straight line where the true boundary is curved.
- If you ignore the 500,000 unlabeled examples, you throw away the geometry of the data!

**Semi-supervised & hybrid ML** combines small labeled sets $L$ with large unlabeled sets $U$ using three core ideas:
1. **Confidence-Gated Self-Training (Pseudo-Labeling)**
2. **Graph-Based Label Propagation**
3. **Co-Training & Hybrid Cluster-Supervised Models**

---

## 2. Watch It Break (Minimal Example)

What happens if you run Pseudo-Labeling with a low confidence threshold like `threshold=0.55`?

```python
# Suppose your initial model (trained on 10 points) is slightly wrong on a boundary cluster
# and predicts p = 0.58 for class 1 on 50 unlabeled points that are actually class 0.
st = SelfTrainingClassifier(threshold=0.55, max_iter=10)
st.fit(X_all, y_semi)
# Iteration 1: All 50 mistakes get pseudo-labeled as class 1 and added to training data!
# Iteration 2: Retraining on those 50 wrong labels locks in the bad boundary forever.
```

**Why it breaks (Confirmation Bias):** Pseudo-labeling amplifies whatever the initial model already believes. A low threshold (`0.55`) turns uncertain guesses into "ground truth," poisoning every future iteration.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Confidence-Gated Self-Training (Pseudo-Labeling)
1. Train a base classifier on the labeled set $L$.
2. Predict class probabilities $p(c \mid x)$ on all remaining unlabeled samples $U$.
3. **Gate by confidence:** Only accept samples where $\max_c p(c \mid x) \ge \tau$ (typically $\tau \ge 0.90$ or $0.95$).
4. Add those confident pseudo-labeled samples to $L$ and retrain. Repeat until no samples pass $\tau$.

```
[Labeled L (5%)] ---> Train Base Model ---> Predict on Unlabeled U (95%)
       ^                                             |
       |                                    Filter: conf >= 0.90
       +-------- Add Pseudo-Labels <-----------------+
```

---

### B. Graph-Based Label Propagation
Instead of relying on a parametric linear boundary, build a **similarity graph** over *all* points ($L \cup U$). Nearby points should share the same label!

1. **RBF Similarity Matrix $W$:**
   $$W_{ij} = \exp\left(-\gamma \|x_i - x_j\|^2\right)$$
2. **Row-Normalize to Transition Matrix $T$:**
   $$T_{ij} = \frac{W_{ij}}{\sum_k W_{ik}}$$
   Each row $T_i$ sums to `1.0` — it is the probability of walking from node $i$ to neighbor $j$.
3. **Clamp Labeled Rows & Diffuse:**
   Let $Y^{(0)}$ be one-hot vectors for labeled rows and `[0, 0]` for unlabeled rows. Repeat until convergence:
   $$Y^{(t+1)} = \alpha \, T Y^{(t)} + (1 - \alpha) Y^{(0)}$$
   and **clamp** labeled rows back to $Y^{(0)}$ after each step so ground-truth labels never drift.

**Concrete 3-Node Example:**
Node 0 is labeled `1` (`[0, 1]`), Node 1 is unlabeled (`[0, 0]`), Node 2 is unlabeled (`[0, 0]`), arranged in a chain `0 -- 1 -- 2`.
- Step 1: Node 1 receives label mass from Node 0 (`[0, 0.45]`). Node 2 is still `[0, 0]`.
- Step 2: Node 1 passes mass to Node 2! Labels smoothly diffuse along the crescent moon manifold even though a straight line could never separate two moons.

---

### C. Co-Training & Hybrid Cluster-Supervised ML
- **Co-Training:** When each example has two independent feature views (e.g., webpage text + incoming anchor links), train Model A on View 1 and Model B on View 2. Model A's most confident predictions become training labels for Model B, and vice versa — reducing confirmation bias.
- **Hybrid Cluster-Supervised:** Run **K-Means++** on *all* data $L \cup U$ to discover $K$ cluster centroids. Convert every point $x$ into $K$ RBF-similarity features $\exp(-\gamma \|x - \mu_k\|^2)$, then train a simple linear classifier on just the labeled subset $L$. Because the cluster features capture non-linear geometry, a linear model can now solve two moons!

---

## 4. Code Walkthrough

### `implementations/semi_supervised_scratch.py` (Zero-Dependency Pure Python)
1. **`SelfTrainingClassifier`** (lines 55–101): Tracks `labeled_idx` and `unlabeled_idx`, fits `LogisticRegressionBase`, gates additions with `max(p, 1.0 - p) >= self.threshold`, and logs `pseudo_added_history_`.
2. **`LabelPropagation`** (lines 104–166): Builds the $N \times N$ RBF matrix $W$, normalizes rows into $T$, initializes one-hot `Y0`, and runs clamped diffusion until `max_diff < tol`.
3. **`HybridClusterSupervised`** (lines 169–215): Runs K-Means++ on all points (`X_all`), maps every point to `k` RBF-distance features (`_featurize`), and fits `LogisticRegressionBase` on the labeled rows.

### `implementations/production_semi_supervised.py`
Shows Scikit-Learn's `SelfTrainingClassifier`, `LabelPropagation`, `LabelSpreading` (soft clamping for noisy labels), and a hybrid `KMeans` + `LogisticRegression` pipeline.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

| Method | Memory / Time | Handles Non-Linear Manifolds? | Main Failure Mode |
| :--- | :--- | :--- | :--- |
| **Self-Training** | Fast ($O(N)$ per iter) | Only if base model is non-linear | Confirmation bias when $\tau$ is too low |
| **Label Propagation** | $O(N^2)$ dense graph | Yes (follows moons/chains) | Expensive for $N > 20\text{k}$ without sparse $k$-NN |
| **Hybrid Cluster+Sup** | Fast ($O(N K)$) | Yes (via local RBF centroids) | Sensitive to choice of $K$ and feature scaling |

### Common Interview Traps
1. **Unfair evaluation / label leakage:** Never evaluate semi-supervised accuracy on the labeled training points, and never include test-set labels during graph diffusion or pseudo-labeling! Keep a strict held-out test split.
2. **Low-threshold pseudo-labeling:** Thresholds like `0.55–0.65` lock in early errors. Start with `0.90–0.95` and monitor validation loss per iteration.
3. **Hard clamping with noisy labels:** If your initial 500 labels contain 10% human labeling errors, `LabelPropagation` (hard clamping) forces neighbors to copy those errors. Use `LabelSpreading` ($\alpha < 1$, soft clamping) instead.

### Practice Plan
```bash
python implementations/semi_supervised_scratch.py
python exercises/ex_01_semi_supervised.py
python exercises/verify_ex_01.py
```
