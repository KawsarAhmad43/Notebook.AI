"""
03.08 - Dimensionality Reduction: PCA, Fisher LDA & t-SNE (From Scratch)
========================================================================
Zero-dependency pure Python implementation of:
1. PCA via covariance matrix + Power Iteration with Hotelling deflation
   (mathematically identical to SVD of centered data X_c = U S V^T).
2. FisherLDA (Supervised Linear Discriminant Analysis via S_W^-1 S_B).
3. TSNE (Pairwise Gaussian P with perplexity binary search -> Student-t Q
   -> momentum gradient descent on KL(P || Q)).

Run:
    python implementations/dim_reduction_scratch.py
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mat_vec(M, v):
    return [dot(row, v) for row in M]


def norm2(v):
    return math.sqrt(sum(x * x for x in v))


def normalize(v):
    n = norm2(v)
    return [x / n for x in v] if n > 1e-12 else list(v)


def invert_matrix(M):
    """Gauss-Jordan elimination for small D x D symmetric/square matrices."""
    d = len(M)
    aug = [list(M[i]) + [1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        aug[col] = [val / diag for val in aug[col]]
        for r in range(d):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * d)]
    return [row[d:] for row in aug]


class PCA:
    """
    Principal Component Analysis via Covariance Power Iteration + Deflation.
    For centered data X_c = U S V^T, the eigenvectors of Cov = (X_c^T X_c)/(N-1)
    are the right singular vectors V, and eigenvalues are S^2 / (N-1).
    """

    def __init__(self, n_components=2, n_power_iters=100, seed=42):
        self.n_components = n_components
        self.n_power_iters = n_power_iters
        self.seed = seed
        self.mean_ = []
        self.components_ = []  # shape (n_components, D)
        self.explained_variance_ = []
        self.explained_variance_ratio_ = []

    def fit(self, X):
        n = len(X)
        d = len(X[0])
        self.mean_ = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        Xc = [[X[i][j] - self.mean_[j] for j in range(d)] for i in range(n)]

        # Covariance matrix C = (1 / (N - 1)) * Xc^T Xc
        denom = max(n - 1, 1)
        cov = [[0.0] * d for _ in range(d)]
        for row in Xc:
            for a in range(d):
                for b in range(a, d):
                    cov[a][b] += row[a] * row[b]
        for a in range(d):
            for b in range(a, d):
                cov[a][b] /= denom
                cov[b][a] = cov[a][b]

        total_var = sum(cov[i][i] for i in range(d))
        rng = random.Random(self.seed)

        self.components_ = []
        self.explained_variance_ = []
        C_work = [list(r) for r in cov]

        for _ in range(self.n_components):
            v = normalize([rng.gauss(0.0, 1.0) for _ in range(d)])
            for _ in range(self.n_power_iters):
                v_next = mat_vec(C_work, v)
                # Orthogonalize against already found components for numerical stability
                for prev in self.components_:
                    proj = dot(v_next, prev)
                    v_next = [v_next[j] - proj * prev[j] for j in range(d)]
                v = normalize(v_next)

            Cv = mat_vec(C_work, v)
            eigval = max(dot(v, Cv), 0.0)
            self.components_.append(v)
            self.explained_variance_.append(eigval)

            # Hotelling deflation: C <- C - eigval * (v v^T)
            for a in range(d):
                for b in range(d):
                    C_work[a][b] -= eigval * v[a] * v[b]

        self.explained_variance_ratio_ = [
            ev / total_var if total_var > 0 else 0.0 for ev in self.explained_variance_
        ]
        return self

    def transform(self, X):
        d = len(self.mean_)
        Z = []
        for row in X:
            xc = [row[j] - self.mean_[j] for j in range(d)]
            Z.append([dot(xc, comp) for comp in self.components_])
        return Z

    def inverse_transform(self, Z):
        d = len(self.mean_)
        X_rec = []
        for z in Z:
            row = list(self.mean_)
            for k, comp in enumerate(self.components_):
                for j in range(d):
                    row[j] += z[k] * comp[j]
            X_rec.append(row)
        return X_rec


class FisherLDA:
    """
    Supervised Linear Discriminant Analysis maximizing between-class scatter S_B
    relative to within-class scatter S_W: solves S_W^-1 S_B w = lambda w.
    """

    def __init__(self, n_components=1, reg=1e-4, n_power_iters=100, seed=42):
        self.n_components = n_components
        self.reg = reg
        self.n_power_iters = n_power_iters
        self.seed = seed
        self.scalings_ = []
        self.mean_ = []

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.mean_ = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        classes = sorted(set(y))

        S_W = [[self.reg if i == j else 0.0 for j in range(d)] for i in range(d)]
        S_B = [[0.0] * d for _ in range(d)]

        for c in classes:
            Xc = [X[i] for i in range(n) if y[i] == c]
            nc = len(Xc)
            mu_c = [sum(row[j] for row in Xc) / nc for j in range(d)]

            # Within-class scatter
            for row in Xc:
                diff = [row[j] - mu_c[j] for j in range(d)]
                for a in range(d):
                    for b in range(d):
                        S_W[a][b] += diff[a] * diff[b]

            # Between-class scatter
            mean_diff = [mu_c[j] - self.mean_[j] for j in range(d)]
            for a in range(d):
                for b in range(d):
                    S_B[a][b] += nc * mean_diff[a] * mean_diff[b]

        S_W_inv = invert_matrix(S_W)
        # M = S_W^-1 @ S_B
        M = [[sum(S_W_inv[i][k] * S_B[k][j] for k in range(d)) for j in range(d)] for i in range(d)]

        rng = random.Random(self.seed)
        self.scalings_ = []
        M_work = [list(r) for r in M]
        for _ in range(self.n_components):
            w = normalize([rng.gauss(0.0, 1.0) for _ in range(d)])
            for _ in range(self.n_power_iters):
                w_next = mat_vec(M_work, w)
                for prev in self.scalings_:
                    proj = dot(w_next, prev)
                    w_next = [w_next[j] - proj * prev[j] for j in range(d)]
                w = normalize(w_next)
            Mw = mat_vec(M_work, w)
            eigval = dot(w, Mw)
            self.scalings_.append(w)
            for a in range(d):
                for b in range(d):
                    M_work[a][b] -= eigval * w[a] * w[b]
        return self

    def transform(self, X):
        d = len(self.mean_)
        return [[dot([row[j] - self.mean_[j] for j in range(d)], w) for w in self.scalings_] for row in X]


class TSNE:
    """
    2D t-SNE via gradient descent on KL(P || Q) with momentum.
    High-dim affinities P use Gaussian kernels tuned via perplexity binary search;
    Low-dim affinities Q use Student-t (df=1) to prevent the crowding problem.
    """

    def __init__(self, perplexity=10.0, n_iter=200, lr=50.0, momentum=0.8, seed=42):
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.lr = lr
        self.momentum = momentum
        self.seed = seed
        self.kl_history_ = []

    def _compute_joint_p(self, X):
        n = len(X)
        # Pairwise squared distances
        D = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d2 = sum((a - b) ** 2 for a, b in zip(X[i], X[j]))
                D[i][j] = d2
                D[j][i] = d2

        target_H = math.log(self.perplexity)
        P = [[0.0] * n for _ in range(n)]

        for i in range(n):
            beta_min, beta_max = 1e-6, 1e6
            beta = 1.0
            for _ in range(40):
                row_p = [0.0] * n
                sum_p = 0.0
                for j in range(n):
                    if i != j:
                        val = math.exp(-min(D[i][j] * beta, 700.0))
                        row_p[j] = val
                        sum_p += val
                sum_p = max(sum_p, 1e-12)
                row_p = [v / sum_p for v in row_p]
                H = -sum(p * math.log(p) for p in row_p if p > 1e-12)
                diff = H - target_H
                if abs(diff) < 1e-4:
                    break
                if diff > 0:
                    beta_min = beta
                    beta = beta * 2.0 if beta_max >= 1e5 else 0.5 * (beta + beta_max)
                else:
                    beta_max = beta
                    beta = beta * 0.5 if beta_min <= 1e-5 else 0.5 * (beta + beta_min)
            P[i] = row_p

        # Symmetrize: P_ij = (P_{j|i} + P_{i|j}) / (2N)
        P_sym = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                val = max((P[i][j] + P[j][i]) / (2.0 * n), 1e-12)
                P_sym[i][j] = val
                P_sym[j][i] = val
        return P_sym

    def fit_transform(self, X):
        n = len(X)
        P = self._compute_joint_p(X)
        rng = random.Random(self.seed)
        Y = [[rng.gauss(0.0, 1e-2), rng.gauss(0.0, 1e-2)] for _ in range(n)]
        vel = [[0.0, 0.0] for _ in range(n)]
        self.kl_history_ = []

        for it in range(self.n_iter):
            # Early exaggeration for first 50 iterations
            exag = 4.0 if it < 50 else 1.0

            # Compute low-dim Student-t affinities Q
            num = [[0.0] * n for _ in range(n)]
            sum_num = 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    d2 = (Y[i][0] - Y[j][0]) ** 2 + (Y[i][1] - Y[j][1]) ** 2
                    val = 1.0 / (1.0 + d2)
                    num[i][j] = val
                    num[j][i] = val
                    sum_num += 2.0 * val

            sum_num = max(sum_num, 1e-12)
            Q = [[max(num[i][j] / sum_num, 1e-12) if i != j else 0.0 for j in range(n)] for i in range(n)]

            # Gradient: dKL/dy_i = 4 * sum_j (exag*P_ij - Q_ij) * (y_i - y_j) * (1 + ||y_i - y_j||^2)^-1
            grads = [[0.0, 0.0] for _ in range(n)]
            kl = 0.0
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    p_val = exag * P[i][j]
                    q_val = Q[i][j]
                    kl += P[i][j] * math.log(max(P[i][j], 1e-12) / q_val)
                    mult = 4.0 * (p_val - q_val) * num[i][j]
                    grads[i][0] += mult * (Y[i][0] - Y[j][0])
                    grads[i][1] += mult * (Y[i][1] - Y[j][1])

            self.kl_history_.append(kl)
            for i in range(n):
                vel[i][0] = self.momentum * vel[i][0] - self.lr * grads[i][0]
                vel[i][1] = self.momentum * vel[i][1] - self.lr * grads[i][1]
                Y[i][0] += vel[i][0]
                Y[i][1] += vel[i][1]

            # Re-center embedding
            mean_x = sum(y[0] for y in Y) / n
            mean_y = sum(y[1] for y in Y) / n
            for y in Y:
                y[0] -= mean_x
                y[1] -= mean_y

        return Y


def make_4d_clusters(n_per_class=15, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    centers = [[0, 0, 0, 0], [4, 4, 0.5, -0.5], [-4, 4, -0.5, 0.5]]
    for cls_idx, c in enumerate(centers):
        for _ in range(n_per_class):
            X.append([c[j] + rng.gauss(0.0, 0.5) for j in range(4)])
            y.append(cls_idx)
    return X, y


if __name__ == "__main__":
    X, y = make_4d_clusters(n_per_class=15, seed=42)

    pca = PCA(n_components=2).fit(X)
    Z_pca = pca.transform(X)
    X_rec = pca.inverse_transform(Z_pca)
    rec_mse = sum((X[i][j] - X_rec[i][j]) ** 2 for i in range(len(X)) for j in range(4)) / (len(X) * 4)
    print(f"[PCA 4D->2D] Explained Variance Ratio: {[round(r, 4) for r in pca.explained_variance_ratio_]}")
    print(f"[PCA 4D->2D] Reconstruction MSE: {rec_mse:.4f}")

    lda = FisherLDA(n_components=2).fit(X, y)
    Z_lda = lda.transform(X)
    print(f"[Fisher LDA 4D->2D] Sample projected point: {[round(v, 3) for v in Z_lda[0]]}")

    tsne = TSNE(perplexity=8.0, n_iter=150, lr=40.0, seed=42)
    Z_tsne = tsne.fit_transform(X)
    print(f"[t-SNE 4D->2D] KL Divergence: {tsne.kl_history_[0]:.4f} -> {tsne.kl_history_[-1]:.4f}")
