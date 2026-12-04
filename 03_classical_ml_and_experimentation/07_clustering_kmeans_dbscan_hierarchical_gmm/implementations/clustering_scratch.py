"""
03.07 - Clustering: K-Means++, Hierarchical, DBSCAN & 2D GMM-EM (From Scratch)
==============================================================================
Zero-dependency pure Python implementation of 4 core clustering algorithms:
1. KMeansPlusPlus (D^2 weighted initialization + Lloyd's loop + inertia)
2. AgglomerativeClustering (single, complete, average linkage + merge history)
3. DBSCAN (eps, min_samples, core/border/noise=-1 via BFS expansion)
4. GMM2D (2D Gaussian Mixture Model via Expectation-Maximization)

Run:
    python implementations/clustering_scratch.py
"""

import math
import random


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def euclid_dist(a, b):
    return math.sqrt(sq_dist(a, b))


class KMeansPlusPlus:
    """K-Means with D^2 weighted K-Means++ initialization."""

    def __init__(self, k=3, max_iter=100, tol=1e-6, seed=42):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centroids = []
        self.labels_ = []
        self.inertia_ = 0.0

    def _init_centroids(self, X):
        rng = random.Random(self.seed)
        centroids = [list(rng.choice(X))]
        for _ in range(1, self.k):
            dists = [min(sq_dist(x, c) for c in centroids) for x in X]
            total = sum(dists)
            if total == 0:
                centroids.append(list(rng.choice(X)))
                continue
            r = rng.uniform(0.0, total)
            cum = 0.0
            chosen = X[-1]
            for x, d in zip(X, dists):
                cum += d
                if cum >= r:
                    chosen = x
                    break
            centroids.append(list(chosen))
        return centroids

    def fit(self, X):
        dim = len(X[0])
        self.centroids = self._init_centroids(X)
        labels = [0] * len(X)

        for _ in range(self.max_iter):
            # Assignment step
            new_labels = []
            inertia = 0.0
            for x in X:
                best_c, best_d = 0, float("inf")
                for idx, c in enumerate(self.centroids):
                    d = sq_dist(x, c)
                    if d < best_d:
                        best_d = d
                        best_c = idx
                new_labels.append(best_c)
                inertia += best_d

            # Update step
            new_centroids = [[0.0] * dim for _ in range(self.k)]
            counts = [0] * self.k
            for x, lbl in zip(X, new_labels):
                counts[lbl] += 1
                for j in range(dim):
                    new_centroids[lbl][j] += x[j]

            for c_idx in range(self.k):
                if counts[c_idx] > 0:
                    new_centroids[c_idx] = [v / counts[c_idx] for v in new_centroids[c_idx]]
                else:
                    new_centroids[c_idx] = list(self.centroids[c_idx])

            shift = sum(euclid_dist(a, b) for a, b in zip(self.centroids, new_centroids))
            self.centroids = new_centroids
            labels = new_labels
            self.inertia_ = inertia
            if shift < self.tol:
                break

        self.labels_ = labels
        return self


class AgglomerativeClustering:
    """Bottom-up hierarchical clustering supporting single, complete, and average linkage."""

    def __init__(self, n_clusters=2, linkage="average"):
        if linkage not in ("single", "complete", "average"):
            raise ValueError("linkage must be 'single', 'complete', or 'average'")
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = []
        self.merge_history_ = []  # list of (cluster_a, cluster_b, distance, new_size)

    def fit(self, X):
        n = len(X)
        # Precompute pairwise Euclidean distances
        dist_mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = euclid_dist(X[i], X[j])
                dist_mat[i][j] = d
                dist_mat[j][i] = d

        # Active clusters: id -> list of point indices
        clusters = {i: [i] for i in range(n)}
        self.merge_history_ = []

        def cluster_distance(pts_a, pts_b):
            if self.linkage == "single":
                return min(dist_mat[i][j] for i in pts_a for j in pts_b)
            if self.linkage == "complete":
                return max(dist_mat[i][j] for i in pts_a for j in pts_b)
            # average linkage (UPGMA)
            total = sum(dist_mat[i][j] for i in pts_a for j in pts_b)
            return total / (len(pts_a) * len(pts_b))

        next_id = n
        while len(clusters) > self.n_clusters:
            ids = list(clusters.keys())
            best_pair = None
            best_d = float("inf")
            for idx_a in range(len(ids)):
                for idx_b in range(idx_a + 1, len(ids)):
                    ca, cb = ids[idx_a], ids[idx_b]
                    d = cluster_distance(clusters[ca], clusters[cb])
                    if d < best_d:
                        best_d = d
                        best_pair = (ca, cb)

            ca, cb = best_pair
            merged = clusters.pop(ca) + clusters.pop(cb)
            clusters[next_id] = merged
            self.merge_history_.append((ca, cb, best_d, len(merged)))
            next_id += 1

        self.labels_ = [-1] * n
        for cluster_idx, pts in enumerate(clusters.values()):
            for p in pts:
                self.labels_[p] = cluster_idx
        return self


class DBSCAN:
    """Density-Based Spatial Clustering of Applications with Noise."""

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = []

    def _region_query(self, X, idx):
        eps_sq = self.eps ** 2
        return [j for j, xj in enumerate(X) if sq_dist(X[idx], xj) <= eps_sq]

    def fit(self, X):
        n = len(X)
        UNVISITED = -99
        NOISE = -1
        labels = [UNVISITED] * n
        cluster_id = 0

        for i in range(n):
            if labels[i] != UNVISITED:
                continue
            neighbors = self._region_query(X, i)
            if len(neighbors) < self.min_samples:
                labels[i] = NOISE
                continue

            # Expand density-reachable cluster
            labels[i] = cluster_id
            queue = list(neighbors)
            head = 0
            while head < len(queue):
                q = queue[head]
                head += 1
                if labels[q] == NOISE:
                    labels[q] = cluster_id
                if labels[q] != UNVISITED:
                    continue
                labels[q] = cluster_id
                q_neighbors = self._region_query(X, q)
                if len(q_neighbors) >= self.min_samples:
                    queue.extend(q_neighbors)

            cluster_id += 1

        self.labels_ = labels
        return self


class GMM2D:
    """
    2D Gaussian Mixture Model trained with Expectation-Maximization (EM).
    Uses closed-form 2x2 determinant and inverse so zero NumPy is required.
    """

    def __init__(self, k=2, max_iter=100, tol=1e-5, reg_covar=1e-5, seed=42):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed
        self.weights_ = []
        self.means_ = []
        self.covs_ = []
        self.responsibilities_ = []
        self.log_likelihoods_ = []

    @staticmethod
    def _gaussian_2d_pdf(x, mu, cov):
        dx = x[0] - mu[0]
        dy = x[1] - mu[1]
        a, b = cov[0][0], cov[0][1]
        c, d = cov[1][0], cov[1][1]
        det = a * d - b * c
        if det <= 1e-18:
            det = 1e-18
        inv_det = 1.0 / det
        # Inverse of [[a, b], [c, d]] is (1/det) * [[d, -b], [-c, a]]
        quad = inv_det * (d * dx * dx - (b + c) * dx * dy + a * dy * dy)
        norm = 1.0 / (2.0 * math.pi * math.sqrt(det))
        return norm * math.exp(-0.5 * min(quad, 700.0))

    def fit(self, X):
        n = len(X)
        # Initialize means with KMeans++ for stability
        km = KMeansPlusPlus(k=self.k, max_iter=15, seed=self.seed).fit(X)
        self.means_ = [list(m) for m in km.centroids]
        self.weights_ = [1.0 / self.k] * self.k
        self.covs_ = [[[1.0, 0.0], [0.0, 1.0]] for _ in range(self.k)]
        self.log_likelihoods_ = []

        prev_ll = -float("inf")
        for _ in range(self.max_iter):
            # E-step: compute responsibilities gamma_nk
            resp = [[0.0] * self.k for _ in range(n)]
            ll = 0.0
            for i, x in enumerate(X):
                weighted = [
                    self.weights_[j] * self._gaussian_2d_pdf(x, self.means_[j], self.covs_[j])
                    for j in range(self.k)
                ]
                denom = sum(weighted)
                if denom <= 1e-300:
                    for j in range(self.k):
                        resp[i][j] = 1.0 / self.k
                    ll += math.log(1e-300)
                else:
                    for j in range(self.k):
                        resp[i][j] = weighted[j] / denom
                    ll += math.log(denom)

            self.responsibilities_ = resp
            self.log_likelihoods_.append(ll)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # M-step: update weights, means, and 2x2 covariances
            for j in range(self.k):
                nk = sum(resp[i][j] for i in range(n))
                nk_safe = max(nk, 1e-8)
                self.weights_[j] = nk / n
                mx = sum(resp[i][j] * X[i][0] for i in range(n)) / nk_safe
                my = sum(resp[i][j] * X[i][1] for i in range(n)) / nk_safe
                self.means_[j] = [mx, my]

                c00 = sum(resp[i][j] * (X[i][0] - mx) ** 2 for i in range(n)) / nk_safe
                c01 = sum(resp[i][j] * (X[i][0] - mx) * (X[i][1] - my) for i in range(n)) / nk_safe
                c11 = sum(resp[i][j] * (X[i][1] - my) ** 2 for i in range(n)) / nk_safe
                self.covs_[j] = [
                    [c00 + self.reg_covar, c01],
                    [c01, c11 + self.reg_covar],
                ]

        return self

    def predict(self, X):
        preds = []
        for x in X:
            scores = [
                self.weights_[j] * self._gaussian_2d_pdf(x, self.means_[j], self.covs_[j])
                for j in range(self.k)
            ]
            preds.append(max(range(self.k), key=lambda j: scores[j]))
        return preds


def make_blobs_and_moons(seed=42):
    rng = random.Random(seed)
    # 2 elliptical blobs + 1 outlier
    blobs = []
    for _ in range(30):
        blobs.append([rng.gauss(0.0, 0.35), rng.gauss(0.0, 0.8)])
    for _ in range(30):
        blobs.append([rng.gauss(3.5, 0.4), rng.gauss(3.5, 0.3)])

    # 2 crescent moons
    moons = []
    for i in range(40):
        t = math.pi * i / 39.0
        moons.append([math.cos(t) + rng.gauss(0, 0.05), math.sin(t) + rng.gauss(0, 0.05)])
    for i in range(40):
        t = math.pi * i / 39.0
        moons.append([1.0 - math.cos(t) + rng.gauss(0, 0.05), 0.5 - math.sin(t) + rng.gauss(0, 0.05)])
    moons.append([4.0, 4.0])  # clear outlier
    return blobs, moons


if __name__ == "__main__":
    blobs, moons = make_blobs_and_moons()

    km = KMeansPlusPlus(k=2, seed=42).fit(blobs)
    print(f"[K-Means++] Blobs inertia: {km.inertia_:.2f} | Centroids: {[[round(v, 2) for v in c] for c in km.centroids]}")

    agg = AgglomerativeClustering(n_clusters=2, linkage="average").fit(blobs)
    print(f"[Agglomerative] Total merges: {len(agg.merge_history_)} | Last merge dist: {agg.merge_history_[-1][2]:.3f}")

    gmm = GMM2D(k=2, seed=42).fit(blobs)
    print(f"[2D GMM-EM] Converged in {len(gmm.log_likelihoods_)} iters | Final LL: {gmm.log_likelihoods_[-1]:.2f}")
    print(f"            Weights: {[round(w, 3) for w in gmm.weights_]}")

    km_moons = KMeansPlusPlus(k=2, seed=42).fit(moons)
    db_moons = DBSCAN(eps=0.35, min_samples=4).fit(moons)
    n_clusters_db = len({l for l in db_moons.labels_ if l >= 0})
    n_noise_db = sum(1 for l in db_moons.labels_ if l == -1)
    print(f"[DBSCAN on Moons+Outlier] Found {n_clusters_db} clusters, {n_noise_db} noise point(s)")
    print(f"  Outlier label in DBSCAN: {db_moons.labels_[-1]} (expected -1)")
    print(f"  Outlier label in KMeans: {km_moons.labels_[-1]} (forced into a cluster!)")
