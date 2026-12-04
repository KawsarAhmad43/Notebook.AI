"""All 6 Timed 45-Minute ML Coding Drills (pure Python, zero dependencies).

Drills:
1. K-Means Clustering
2. Logistic Regression (stable sigmoid + L2)
3. Multi-Head Causal Attention with RoPE
4. LoRA Linear Layer (init, forward, merge)
5. Non-Maximum Suppression (NMS)
6. Hybrid Reciprocal Rank Fusion (RRF)
"""

from collections import defaultdict
import math
import random


# ---------------------------------------------------------------------------
# 1. K-Means Clustering
# ---------------------------------------------------------------------------
def _sq_dist(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans(
    points: list[list[float]], k: int, max_iters: int = 50, tol: float = 1e-5, seed: int = 42
) -> tuple[list[list[float]], list[int]]:
    """Cluster N points of dim D into k centroids."""
    rng = random.Random(seed)
    centroids = [list(p) for p in rng.sample(points, k)]
    assignments = [0] * len(points)
    dim = len(points[0])

    for _ in range(max_iters):
        # E-step: assign each point to nearest centroid
        for i, p in enumerate(points):
            assignments[i] = min(range(k), key=lambda c: _sq_dist(p, centroids[c]))

        # M-step: recompute centroids
        new_centroids = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p, c in zip(points, assignments):
            counts[c] += 1
            for d in range(dim):
                new_centroids[c][d] += p[d]

        max_shift = 0.0
        for c in range(k):
            if counts[c] == 0:
                new_centroids[c] = list(centroids[c])  # Empty cluster guard
            else:
                new_centroids[c] = [v / counts[c] for v in new_centroids[c]]
            max_shift = max(max_shift, math.sqrt(_sq_dist(centroids[c], new_centroids[c])))

        centroids = new_centroids
        if max_shift < tol:
            break

    return centroids, assignments


# ---------------------------------------------------------------------------
# 2. Logistic Regression (Numerically Stable)
# ---------------------------------------------------------------------------
def stable_sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticRegression:
    def __init__(self, dim: int, lr: float = 0.1, l2_reg: float = 1e-4) -> None:
        self.w = [0.0] * dim
        self.b = 0.0
        self.lr = lr
        self.l2_reg = l2_reg

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        return [stable_sigmoid(sum(wi * xi for wi, xi in zip(self.w, row)) + self.b) for row in x]

    def fit(self, x: list[list[float]], y: list[float], epochs: int = 200) -> float:
        n = len(x)
        dim = len(self.w)
        loss = 0.0
        for _ in range(epochs):
            probs = self.predict_proba(x)
            dw = [0.0] * dim
            db = 0.0
            loss = 0.0
            for row, p, yi in zip(x, probs, y):
                p_clip = min(max(p, 1e-12), 1.0 - 1e-12)
                loss -= yi * math.log(p_clip) + (1.0 - yi) * math.log(1.0 - p_clip)
                err = p - yi
                db += err
                for j in range(dim):
                    dw[j] += err * row[j]

            loss = loss / n + 0.5 * self.l2_reg * sum(wi * wi for wi in self.w)
            for j in range(dim):
                self.w[j] -= self.lr * (dw[j] / n + self.l2_reg * self.w[j])
            self.b -= self.lr * (db / n)
        return loss


# ---------------------------------------------------------------------------
# 3. Multi-Head Causal Attention + RoPE
# ---------------------------------------------------------------------------
def _apply_rope(vec: list[float], pos: int, base: float = 10000.0) -> list[float]:
    """Rotate adjacent pairs (2i, 2i+1) by angle pos * base^(-2i / d_head)."""
    d = len(vec)
    out = list(vec)
    for i in range(0, d, 2):
        theta = pos * (base ** (-i / d))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = vec[i], vec[i + 1]
        out[i] = x0 * c - x1 * s
        out[i + 1] = x0 * s + x1 * c
    return out


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def multi_head_causal_attention_rope(
    x: list[list[float]], num_heads: int
) -> list[list[float]]:
    """Compute causal multi-head self-attention with RoPE (identity projections for clarity).

    x shape: [T, d_model]
    """
    seq_len = len(x)
    d_model = len(x[0])
    assert d_model % num_heads == 0
    d_head = d_model // num_heads
    assert d_head % 2 == 0, "RoPE requires even head dimension"

    outputs = [[0.0] * d_model for _ in range(seq_len)]
    scale = 1.0 / math.sqrt(d_head)

    for h in range(num_heads):
        lo, hi = h * d_head, (h + 1) * d_head
        q_heads = [_apply_rope(x[t][lo:hi], t) for t in range(seq_len)]
        k_heads = [_apply_rope(x[t][lo:hi], t) for t in range(seq_len)]
        v_heads = [x[t][lo:hi] for t in range(seq_len)]

        for t in range(seq_len):
            logits = []
            for j in range(seq_len):
                if j > t:
                    logits.append(-1e9)  # Causal mask BEFORE softmax
                else:
                    dot = sum(a * b for a, b in zip(q_heads[t], k_heads[j]))
                    logits.append(dot * scale)
            attn = _softmax(logits)
            for d in range(d_head):
                outputs[t][lo + d] = sum(attn[j] * v_heads[j][d] for j in range(seq_len))
    return outputs


# ---------------------------------------------------------------------------
# 4. LoRA Linear Layer
# ---------------------------------------------------------------------------
class LoRALinear:
    """y = W_0 @ x + (alpha / r) * (B @ (A @ x)) with zero-init B."""

    def __init__(self, w0: list[list[float]], rank: int, alpha: float, seed: int = 42) -> None:
        self.w0 = [list(row) for row in w0]
        self.out_dim = len(w0)
        self.in_dim = len(w0[0])
        self.rank = rank
        self.scale = alpha / rank

        rng = random.Random(seed)
        # A: [rank, in_dim] Gaussian; B: [out_dim, rank] Zeros
        self.a = [[rng.gauss(0.0, 0.02) for _ in range(self.in_dim)] for _ in range(rank)]
        self.b = [[0.0] * rank for _ in range(self.out_dim)]

    def forward(self, x: list[float]) -> list[float]:
        base = [sum(w * xi for w, xi in zip(row, x)) for row in self.w0]
        ax = [sum(a_ij * xi for a_ij, xi in zip(a_row, x)) for a_row in self.a]
        bax = [sum(b_ij * ax_j for b_ij, ax_j in zip(b_row, ax)) for b_row in self.b]
        return [b_i + self.scale * d_i for b_i, d_i in zip(base, bax)]

    def merge_weights(self) -> list[list[float]]:
        """Return W_merged = W_0 + scale * (B @ A) for zero-latency inference."""
        merged = [list(row) for row in self.w0]
        for i in range(self.out_dim):
            for j in range(self.in_dim):
                delta = sum(self.b[i][r] * self.a[r][j] for r in range(self.rank))
                merged[i][j] += self.scale * delta
        return merged


# ---------------------------------------------------------------------------
# 5. Non-Maximum Suppression (NMS)
# ---------------------------------------------------------------------------
def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes: list[list[float]], scores: list[float], iou_thresh: float = 0.5) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [idx for idx in order if compute_iou(boxes[best], boxes[idx]) <= iou_thresh]
    return keep


# ---------------------------------------------------------------------------
# 6. Hybrid Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse multiple ranked doc_id lists using RRF: sum(1 / (k + rank_1based))."""
    scores: dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank_idx, doc_id in enumerate(rlist, start=1):
            scores[doc_id] += 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def main() -> None:
    # 1. K-Means
    pts = [[0.0, 0.0], [0.2, 0.1], [10.0, 10.0], [10.1, 9.9]]
    centroids, assign = kmeans(pts, k=2)
    assert assign[0] == assign[1] and assign[2] == assign[3] and assign[0] != assign[2]

    # 2. Logistic Regression
    lr = LogisticRegression(dim=2, lr=0.5)
    loss = lr.fit([[0.0, 0.0], [0.0, 1.0], [2.0, 2.0], [2.0, 3.0]], [0.0, 0.0, 1.0, 1.0], epochs=150)
    assert loss < 0.2

    # 3. MHA + RoPE
    out = multi_head_causal_attention_rope([[1.0, 0.0, 0.5, 0.5], [0.0, 1.0, 0.5, -0.5]], num_heads=2)
    assert len(out) == 2 and len(out[0]) == 4

    # 4. LoRA
    lora = LoRALinear([[1.0, 0.0], [0.0, 1.0]], rank=1, alpha=2.0)
    assert lora.forward([3.0, 4.0]) == [3.0, 4.0]  # Zero-init B preserves W_0

    # 5. NMS
    kept = nms([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], [0.9, 0.75, 0.8], iou_thresh=0.5)
    assert kept == [0, 2]

    # 6. Hybrid RRF
    fused = reciprocal_rank_fusion([["d1", "d2", "d3"], ["d2", "d4", "d1"]], k=60)
    assert fused[0][0] in {"d1", "d2"}

    print("ALL 6 TIMED CODING DRILLS PASSED SELF-TESTS!")


if __name__ == "__main__":
    main()
