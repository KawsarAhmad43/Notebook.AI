"""
03.08 - Production Dimensionality Reduction (PCA, LDA, t-SNE, UMAP)
===================================================================
Shows industry-standard pipelines: StandardScaler -> PCA / LDA / t-SNE / UMAP.
"""

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def run_production_dim_reduction():
    X, y = load_digits(return_X_y=True)
    X_scaled = StandardScaler().fit_transform(X)

    # 1. PCA keeping 95% variance
    pca = PCA(n_components=0.95, random_state=42)
    Z_pca = pca.fit_transform(X_scaled)
    print(f"[PCA] 64 dims -> {Z_pca.shape[1]} dims (95% variance retained)")

    # 2. Supervised LDA (at most C - 1 = 9 components)
    lda = LinearDiscriminantAnalysis(n_components=2)
    Z_lda = lda.fit_transform(X_scaled, y)
    print(f"[LDA] Projected shape: {Z_lda.shape}")

    # 3. t-SNE (compress to 50D with PCA first for speed, then 2D t-SNE)
    X_50 = PCA(n_components=50, random_state=42).fit_transform(X_scaled)
    tsne = TSNE(n_components=2, perplexity=30.0, init="pca", learning_rate="auto", random_state=42)
    Z_tsne = tsne.fit_transform(X_50)
    print(f"[t-SNE] Projected shape: {Z_tsne.shape} | Final KL: {tsne.kl_divergence_:.4f}")

    # 4. UMAP (optional if umap-learn is installed)
    try:
        import umap

        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        Z_umap = reducer.fit_transform(X_50)
        print(f"[UMAP] Projected shape: {Z_umap.shape}")
    except ImportError:
        print("[UMAP] umap-learn not installed (pip install umap-learn).")


if __name__ == "__main__":
    run_production_dim_reduction()
