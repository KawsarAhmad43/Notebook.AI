"""
Pure-Python Two-Tower & BPR Recommender + Ranking Metrics (From Scratch)
========================================================================
Demonstrates:
1. L2-normalized User & Item embeddings trained with In-Batch InfoNCE (Two-Tower)
   and Pairwise BPR loss.
2. Exact Recall@K and NDCG@K computation.
3. Why naive click-rate ranking fails under Position Bias, and how Inverse
   Propensity Scoring (IPS) corrects it.

Runs with Python 3.12 standard library only (no numpy/torch required).
"""

import math
import random
from typing import Dict, List, Sequence, Set, Tuple


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float], eps: float = 1e-12) -> List[float]:
    n = l2_norm(v)
    if n < eps:
        return [0.0 for _ in v]
    return [x / n for x in v]


def recall_at_k(ranked_items: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in ranked_items[:k] if item in relevant)
    return hits / len(relevant)


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        # Position is 1-indexed: log2(idx + 2) -> log2(2), log2(3), ...
        total += (2.0**rel - 1.0) / math.log2(idx + 2)
    return total


def ndcg_at_k(ranked_items: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    rels = [1.0 if item in relevant else 0.0 for item in ranked_items[:k]]
    dcg = dcg_at_k(rels, k)
    ideal_rels = [1.0] * min(len(relevant), k)
    idcg = dcg_at_k(ideal_rels, k)
    return dcg / idcg if idcg > 0.0 else 0.0


def bpr_step(
    u: List[float],
    pos: List[float],
    neg: List[float],
    lr: float = 0.05,
    reg: float = 1e-4,
) -> float:
    """
    Bayesian Personalized Ranking (BPR) pairwise update:
        L = -log(sigmoid(dot(u, pos) - dot(u, neg)))
    """
    diff = dot(u, pos) - dot(u, neg)
    # Numerically stable sigmoid(-diff) = 1 / (1 + exp(diff))
    if diff >= 0:
        exp_neg = math.exp(-diff)
        sig_neg_diff = exp_neg / (1.0 + exp_neg)
        loss = math.log1p(exp_neg)
    else:
        exp_pos = math.exp(diff)
        sig_neg_diff = 1.0 / (1.0 + exp_pos)
        loss = -diff + math.log1p(exp_pos)

    # Gradients: dL/du = -sig(-diff) * (pos - neg)
    for d in range(len(u)):
        g_u = -sig_neg_diff * (pos[d] - neg[d]) + reg * u[d]
        g_pos = -sig_neg_diff * u[d] + reg * pos[d]
        g_neg = sig_neg_diff * u[d] + reg * neg[d]
        u[d] -= lr * g_u
        pos[d] -= lr * g_pos
        neg[d] -= lr * g_neg
    return loss


class PurePythonTwoTower:
    """
    Minimal Two-Tower model where User Tower and Item Tower map IDs + side features
    (cluster preference) into a shared D-dimensional unit hypersphere.
    Trained with In-Batch Softmax (InfoNCE) loss.
    """

    def __init__(self, num_users: int, num_items: int, dim: int = 16, seed: int = 42):
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(dim)
        self.dim = dim
        self.user_emb = [
            [rng.uniform(-scale, scale) for _ in range(dim)] for _ in range(num_users)
        ]
        self.item_emb = [
            [rng.uniform(-scale, scale) for _ in range(dim)] for _ in range(num_items)
        ]

    def train_in_batch_step(
        self,
        batch_pairs: List[Tuple[int, int]],
        temperature: float = 0.2,
        lr: float = 0.1,
    ) -> float:
        """
        For a batch of B (user_i, item_i) positive pairs, treat the other B-1 items
        in the batch as negatives (in-batch negatives).
        """
        bsz = len(batch_pairs)
        u_vecs = [normalize(self.user_emb[u]) for u, _ in batch_pairs]
        v_vecs = [normalize(self.item_emb[i]) for _, i in batch_pairs]

        total_loss = 0.0
        # Accumulate gradients on normalized vectors (straight-through approximation
        # for simplicity in pure Python; PyTorch autograd handles exact chain rule).
        u_grads = [[0.0] * self.dim for _ in range(bsz)]
        v_grads = [[0.0] * self.dim for _ in range(bsz)]

        for row in range(bsz):
            logits = [dot(u_vecs[row], v_vecs[col]) / temperature for col in range(bsz)]
            max_logit = max(logits)
            exps = [math.exp(l - max_logit) for l in logits]
            denom = sum(exps)
            probs = [e / denom for e in exps]

            total_loss += -math.log(max(probs[row], 1e-12))

            for col in range(bsz):
                coeff = (probs[col] - (1.0 if col == row else 0.0)) / (temperature * bsz)
                for d in range(self.dim):
                    u_grads[row][d] += coeff * v_vecs[col][d]
                    v_grads[col][d] += coeff * u_vecs[row][d]

        for idx, (u_id, i_id) in enumerate(batch_pairs):
            for d in range(self.dim):
                self.user_emb[u_id][d] -= lr * u_grads[idx][d]
                self.item_emb[i_id][d] -= lr * v_grads[idx][d]

        return total_loss / bsz

    def score_all_items(self, user_id: int) -> List[Tuple[int, float]]:
        u = normalize(self.user_emb[user_id])
        scored = [
            (item_id, dot(u, normalize(vec)))
            for item_id, vec in enumerate(self.item_emb)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


def build_synthetic_recsys_data(
    num_users: int = 40,
    num_items: int = 80,
    num_clusters: int = 4,
    seed: int = 7,
) -> Tuple[List[Tuple[int, int]], Dict[int, Set[int]], Dict[int, Set[int]]]:
    """
    Each user belongs to a latent taste cluster (0..3) and each item belongs to
    a topic cluster. Users interact primarily with items in their cluster.
    Returns (train_pairs, train_seen, test_relevant).
    """
    rng = random.Random(seed)
    user_cluster = {u: u % num_clusters for u in range(num_users)}
    item_cluster = {i: i % num_clusters for i in range(num_items)}

    train_pairs: List[Tuple[int, int]] = []
    train_seen: Dict[int, Set[int]] = {u: set() for u in range(num_users)}
    test_relevant: Dict[int, Set[int]] = {u: set() for u in range(num_users)}

    for u in range(num_users):
        c = user_cluster[u]
        cluster_items = [i for i in range(num_items) if item_cluster[i] == c]
        rng.shuffle(cluster_items)
        # 12 train interactions, 4 held-out test interactions
        for i in cluster_items[:12]:
            train_pairs.append((u, i))
            train_seen[u].add(i)
        for i in cluster_items[12:16]:
            test_relevant[u].add(i)

    return train_pairs, train_seen, test_relevant


def demonstrate_position_bias() -> None:
    """
    Shows how an inferior item placed at Rank 1 gets higher raw CTR than a better
    item placed at Rank 4, and how Inverse Propensity Scoring (IPS) recovers true
    relevance.
    """
    # Examination probabilities (propensities) by rank position 1..4
    propensity = {1: 0.90, 2: 0.60, 3: 0.40, 4: 0.25}

    # True relevance P(click | examined, item)
    true_rel_A = 0.30  # Mediocre item, shown at Rank 1
    true_rel_B = 0.70  # Great item, shown at Rank 4

    observed_ctr_A = propensity[1] * true_rel_A  # 0.27
    observed_ctr_B = propensity[4] * true_rel_B  # 0.175

    ips_A = observed_ctr_A / propensity[1]
    ips_B = observed_ctr_B / propensity[4]

    print("=== Position Bias Demo ===")
    print(f"Item A (Rank 1): observed CTR = {observed_ctr_A:.3f}, IPS = {ips_A:.3f}")
    print(f"Item B (Rank 4): observed CTR = {observed_ctr_B:.3f}, IPS = {ips_B:.3f}")
    print("Naive ranker picks A > B (wrong!). IPS-debiased ranker picks B > A (correct!).\n")


def main() -> None:
    demonstrate_position_bias()

    train_pairs, train_seen, test_relevant = build_synthetic_recsys_data()
    model = PurePythonTwoTower(num_users=40, num_items=80, dim=16, seed=42)

    rng = random.Random(123)
    batch_size = 16
    for epoch in range(1, 26):
        rng.shuffle(train_pairs)
        losses = []
        for start in range(0, len(train_pairs), batch_size):
            batch = train_pairs[start : start + batch_size]
            if len(batch) < 2:
                continue
            losses.append(model.train_in_batch_step(batch, temperature=0.25, lr=0.15))
        if epoch in (1, 10, 25):
            avg_loss = sum(losses) / len(losses)
            recalls, ndcgs = [], []
            for u, rel_set in test_relevant.items():
                ranked = [
                    item_id
                    for item_id, _ in model.score_all_items(u)
                    if item_id not in train_seen[u]
                ]
                recalls.append(recall_at_k(ranked, rel_set, k=10))
                ndcgs.append(ndcg_at_k(ranked, rel_set, k=10))
            print(
                f"Epoch {epoch:02d} | In-Batch Loss: {avg_loss:.4f} | "
                f"Recall@10: {sum(recalls)/len(recalls):.4f} | "
                f"NDCG@10: {sum(ndcgs)/len(ndcgs):.4f}"
            )


if __name__ == "__main__":
    main()
