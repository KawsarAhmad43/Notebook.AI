# 03.07 — Clustering: K-Means++, Hierarchical, DBSCAN & GMM-EM (From Scratch)

## 1. What You Will Learn & Real ML Problem

Suppose you run an e-commerce platform with 500,000 users and zero labels. You want to discover natural user groups (bargain hunters, enterprise buyers, weekend browsers, or bots).
- If your groups are round blobs, **K-Means++** finds them in milliseconds.
- If your groups are nested hierarchies (taxonomy of products or genes), **Agglomerative Hierarchical Clustering** builds a full tree (dendrogram) so you can slice at any granularity.
- If your data has crescent shapes, rings, or noisy bot outliers, K-Means splits crescents in half — **DBSCAN** follows arbitrary density shapes and marks outliers as `-1`.
- If clusters overlap softly or stretch into tilted ellipses, **Gaussian Mixture Models (GMM-EM)** give you calibrated probabilities instead of hard cutoffs.

---

## 2. Watch It Break (Minimal Example)

Two classic mistakes destroy clustering in production:

1. **Running K-Means on unscaled features:**
```python
# Feature 0: annual_income ($20,000 - $200,000)
# Feature 1: age (18 - 80)
users = [[25000, 22], [26000, 65], [150000, 23], [151000, 66]]
km = KMeansPlusPlus(k=2).fit(users)
# Income differences (~125,000^2) completely drown out age differences (~43^2).
# K-Means ignores age 100% unless you StandardScale first!
```

2. **Running K-Means on crescent moons or outliers:**
```python
# Crescent moons + one outlier at [4.0, 4.0]
km = KMeansPlusPlus(k=2).fit(moons_with_outlier)
# K-Means draws a straight Voronoi line cutting both moons in half,
# AND forces the outlier [4.0, 4.0] into one of the clusters (pulling its centroid).
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. K-Means++ & Lloyd's Algorithm
**Goal:** Partition $N$ points into $K$ spherical clusters by minimizing **Inertia** (sum of squared distances to each point's assigned centroid):
$$\text{Inertia} = \sum_{i=1}^{N} \|x_i - \mu_{c(i)}\|^2$$

Why **K-Means++** instead of random centroids? Random init can place two centroids inside the same dense blob, trapping Lloyd's algorithm in a bad local minimum.
**K-Means++ Init:**
1. Pick centroid $\mu_1$ uniformly at random from $X$.
2. For every point $x$, compute $D(x)^2 = \min_{c \in \text{chosen}} \|x - c\|^2$.
3. Pick the next centroid with probability $\frac{D(x)^2}{\sum_{z} D(z)^2}$ — points far away from existing centroids are much more likely to be picked.

**Concrete 4-Point Loop:**
Suppose $X = [0, 2, 10, 12]$ (1D) and initial centroids are $\mu_1 = 0, \mu_2 = 10$:
- **Assign:** $0, 2 \to$ Cluster 0; $10, 12 \to$ Cluster 1.
- **Update:** $\mu_1 = \frac{0+2}{2} = 1.0$, $\mu_2 = \frac{10+12}{2} = 11.0$.
- **Re-assign:** assignments do not change $\implies$ converged! Inertia $= (0-1)^2 + (2-1)^2 + (10-11)^2 + (12-11)^2 = 4.0$.

---

### B. Agglomerative Hierarchical Clustering
Start with $N$ singleton clusters (every point is its own cluster). Repeatedly merge the two closest clusters until $K$ clusters remain.

How do you measure distance between two clusters $A$ and $B$?
- **Single Linkage:** $\min_{a \in A, b \in B} d(a, b)$ — follows chains/moons, but sensitive to noise bridges.
- **Complete Linkage:** $\max_{a \in A, b \in B} d(a, b)$ — produces tight, compact spheres.
- **Average Linkage (UPGMA):** $\frac{1}{|A||B|}\sum_{a \in A, b \in B} d(a, b)$ — balanced middle ground.

```
Dendrogram (merge distances on vertical axis):
  d=3.5 |         +-------+
        |         |       |
  d=1.2 |     +---+---+   |
        |     |       |   |
  d=0.4 |   +-+-+     |   |
        |   A   B     C   D   <-- cut at d=2.0 gives 2 clusters: {A,B,C} and {D}
```

---

### C. DBSCAN (Density-Based Spatial Clustering)
Instead of centroids, DBSCAN defines clusters as **dense neighborhoods separated by empty space**:
- **$\varepsilon$ (`eps`):** Neighborhood radius around a point.
- **`min_samples`:** Minimum points inside radius $\varepsilon$ (including the point itself) to be a **Core Point**.
- **Border Point:** Fewer than `min_samples` neighbors, but sits within $\varepsilon$ of a Core Point.
- **Noise Point (`-1`):** Neither Core nor Border.

```
  * * * *         (Core points: >= min_samples inside eps circle)
 * * * * *  ---   (Border point: inside a core point's circle)
                   x   (Noise point: isolated, labeled -1)
```
Any two Core Points within $\varepsilon$ of each other belong to the same cluster, so DBSCAN effortlessly traces crescent moons, rings, and arbitrary shapes while isolating outliers.

---

### D. 2D Gaussian Mixture Models (GMM) via EM
K-Means assumes every cluster is a hard-edged circle of equal size. **GMM** models data as a weighted sum of $K$ elliptical Gaussian distributions with mixing weights $\pi_k$, means $\mu_k$, and covariance matrices $\Sigma_k$.

**Expectation-Maximization (EM) Loop:**
1. **E-Step (Soft Responsibilities):** For each point $x_n$ and cluster $k$, compute the probability that cluster $k$ generated $x_n$:
   $$\gamma_{nk} = \frac{\pi_k \, \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_n \mid \mu_j, \Sigma_j)}$$
2. **M-Step (Weighted Updates):** Let $N_k = \sum_{n=1}^{N} \gamma_{nk}$:
   $$\pi_k = \frac{N_k}{N}, \qquad \mu_k = \frac{1}{N_k}\sum_{n=1}^{N} \gamma_{nk} x_n, \qquad \Sigma_k = \frac{1}{N_k}\sum_{n=1}^{N} \gamma_{nk}(x_n - \mu_k)(x_n - \mu_k)^T + \epsilon I$$
   (Adding $\epsilon I$, e.g. `1e-5`, prevents a singular covariance matrix if a cluster collapses onto 1 point.)

---

## 4. Code Walkthrough

### `implementations/clustering_scratch.py` (Zero-Dependency Pure Python)
1. **`KMeansPlusPlus`** (lines 22–88): `_init_centroids` implements $D^2$ weighted sampling; `fit` alternates assignment + centroid averaging until centroid shift $< \text{tol}$.
2. **`AgglomerativeClustering`** (lines 91–145): Precomputes the $N \times N$ Euclidean distance matrix, then merges the closest pair of active clusters according to `single`, `complete`, or `average` linkage and logs `merge_history_`.
3. **`DBSCAN`** (lines 148–190): `_region_query` finds all points within `eps^2`; `fit` uses a BFS queue to expand every Core Point's density-reachable neighborhood and tags isolated points as `-1`.
4. **`GMM2D`** (lines 193–275): `_gaussian_2d_pdf` evaluates the exact 2D multivariate Gaussian density using closed-form $2\times 2$ determinant and inverse; `fit` initializes with `KMeansPlusPlus` and runs E-step / M-step until log-likelihood converges.

### `implementations/production_clustering.py`
Shows `StandardScaler` + `KMeans`, `AgglomerativeClustering`, `DBSCAN`, and `GaussianMixture` with `silhouette_score` and `BIC`/`AIC` for choosing $K$.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

| Algorithm | Shape Assumption | Handles Outliers? | Time Complexity | Best Industry Use |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means++** | Equal-variance spheres | No | $O(N K D \cdot \text{iters})$ | Large-scale vector quantization, customer segments |
| **Hierarchical** | Arbitrary (via linkage) | Partially | $O(N^2 \text{ to } N^3)$ | Small-to-medium taxonomies ($N < 10\text{k}$) |
| **DBSCAN** | Arbitrary density | Yes (`-1`) | $O(N^2)$ or $O(N \log N)$ with KD-tree | Spatial/geo clustering, fraud outlier isolation |
| **GMM-EM** | Tilted ellipses (soft) | Softly (low density) | $O(N K D^2 \cdot \text{iters})$ | Soft topic/embedding assignment, density estimation |

### Common Interview Traps
1. **Forgetting feature scaling:** Euclidean distance in K-Means, Hierarchical, and DBSCAN is scale-sensitive. Always `StandardScaler` first unless features share units.
2. **Choosing $K$ in GMM with log-likelihood alone:** Adding more Gaussians *always* increases training log-likelihood. Use **BIC** ($\text{BIC} = -2 \ln L + p \ln N$) or **AIC** to penalize extra parameters.
3. **DBSCAN in high dimensions:** In 100+ dimensions, Euclidean distances concentrate (curse of dimensionality), making a single `eps` fail. Reduce dimensions with PCA/UMAP or use cosine distance first.

### Practice Plan
```bash
python implementations/clustering_scratch.py
python exercises/ex_01_clustering.py
python exercises/verify_ex_01.py
```
