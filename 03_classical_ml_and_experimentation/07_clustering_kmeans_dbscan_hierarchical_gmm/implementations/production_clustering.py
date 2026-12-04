"""
03.07 - Production Clustering Patterns (Scikit-Learn)
=====================================================
Demonstrates feature scaling before distance clustering, Silhouette Score
selection, and BIC selection for Gaussian Mixture Models.
"""

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def run_production_clustering():
    X_raw, _ = make_moons(n_samples=400, noise=0.07, random_state=42)
    X = StandardScaler().fit_transform(X_raw)

    # 1. K-Means (fails on crescent moons)
    km = KMeans(n_clusters=2, init="k-means++", n_init="auto", random_state=42).fit(X)
    print(f"[K-Means++] Silhouette on Moons: {silhouette_score(X, km.labels_):.3f}")

    # 2. Agglomerative Clustering (single linkage can chain along moons)
    agg = AgglomerativeClustering(n_clusters=2, linkage="single").fit(X)
    print(f"[Agglomerative Single] Silhouette: {silhouette_score(X, agg.labels_):.3f}")

    # 3. DBSCAN (handles arbitrary density shapes + noise)
    db = DBSCAN(eps=0.3, min_samples=5).fit(X)
    n_clusters = len(set(db.labels_) - {-1})
    print(f"[DBSCAN] Clusters found: {n_clusters} | Noise points: {(db.labels_ == -1).sum()}")

    # 4. GMM with BIC model selection
    for k in [2, 4]:
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42).fit(X)
        print(f"[GMM k={k}] BIC: {gmm.bic(X):.1f} | AIC: {gmm.aic(X):.1f}")


if __name__ == "__main__":
    run_production_clustering()
