"""
Pure-Python Graph Neural Networks (GCN, GraphSAGE) & Over-Smoothing Demo
=======================================================================
Demonstrates on a synthetic Payment Fraud Ring graph:
1. Why a Tabular-Only classifier fails when individual node features are noisy.
2. How 2-layer GraphSAGE message passing (self + mean(neighbors)) captures
   fraud-ring topology and beats the tabular baseline.
3. Why stacking too many GNN layers causes Over-Smoothing (node embeddings
   converge toward identical vectors).

Runs with Python 3.12 standard library only.
"""

import math
import random
from typing import Dict, List, Sequence, Tuple


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot(a, b) / (na * nb)


def build_fraud_ring_graph(
    n_nodes: int = 120, seed: int = 42
) -> Tuple[Dict[int, List[int]], List[List[float]], List[int]]:
    """
    Creates a synthetic payment network:
    - Nodes 0..39 are fraudsters (label=1); nodes 40..119 are legitimate (label=0).
    - Local node features (4-dim) are intentionally noisy/weak so a tabular-only
      model cannot separate classes well, EXCEPT fraudsters share devices/IPs
      densely with other fraudsters (plus a subtle ring-seed feature).
    """
    rng = random.Random(seed)
    labels = [1 if i < 40 else 0 for i in range(n_nodes)]
    adj: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}

    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            same_class = labels[u] == labels[v]
            # High intra-class edge probability (fraud rings), low cross-class
            p_edge = 0.18 if same_class else 0.015
            if rng.random() < p_edge:
                adj[u].append(v)
                adj[v].append(u)

    # Weak local features: ~25% of fraudsters have a flagged-device signal,
    # while most look normal on their own.
    feats: List[List[float]] = []
    for i in range(n_nodes):
        f0 = rng.gauss(0.3 if labels[i] == 1 else 0.0, 1.0)
        f1 = rng.gauss(0.0, 1.0)
        f2 = 1.0 if (labels[i] == 1 and rng.random() < 0.25) else 0.0
        f3 = rng.gauss(0.0, 1.0)
        feats.append([f0, f1, f2, f3])

    return adj, feats, labels


def gcn_propagate(
    adj: Dict[int, List[int]], feats: List[List[float]]
) -> List[List[float]]:
    """
    One step of symmetric normalized GCN propagation without weights:
        X' = D^{-1/2} (A + I) D^{-1/2} X
    """
    n = len(feats)
    d = len(feats[0])
    deg = [len(adj[i]) + 1 for i in range(n)]  # +1 for self-loop
    out = [[0.0] * d for _ in range(n)]
    for i in range(n):
        neighbors = adj[i] + [i]
        for j in neighbors:
            coeff = 1.0 / math.sqrt(deg[i] * deg[j])
            for k in range(d):
                out[i][k] += coeff * feats[j][k]
    return out


def graphsage_concat_features(
    adj: Dict[int, List[int]], feats: List[List[float]]
) -> List[List[float]]:
    """
    GraphSAGE mean aggregator: for each node v, concatenate [h_v || mean(h_u for u in N(v))].
    If node v has no neighbors, neighbor mean defaults to zeros.
    """
    n = len(feats)
    d = len(feats[0])
    out: List[List[float]] = []
    for v in range(n):
        neighs = adj[v]
        if not neighs:
            mean_n = [0.0] * d
        else:
            mean_n = [0.0] * d
            for u in neighs:
                for k in range(d):
                    mean_n[k] += feats[u][k]
            inv = 1.0 / len(neighs)
            mean_n = [x * inv for x in mean_n]
        out.append(list(feats[v]) + mean_n)
    return out


def train_logistic(
    X: List[List[float]],
    y: List[int],
    train_idx: List[int],
    epochs: int = 200,
    lr: float = 0.1,
    l2: float = 1e-3,
) -> Tuple[List[float], float]:
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        for i in train_idx:
            p = sigmoid(dot(w, X[i]) + b)
            err = p - y[i]
            for k in range(d):
                w[k] -= lr * (err * X[i][k] + l2 * w[k])
            b -= lr * err
    return w, b


def eval_accuracy(
    X: List[List[float]], y: List[int], idx: List[int], w: List[float], b: float
) -> float:
    correct = 0
    for i in idx:
        pred = 1 if sigmoid(dot(w, X[i]) + b) >= 0.5 else 0
        if pred == y[i]:
            correct += 1
    return correct / len(idx)


def average_pairwise_cosine(feats: List[List[float]], sample_n: int = 40) -> float:
    total = 0.0
    count = 0
    for i in range(sample_n):
        for j in range(i + 1, sample_n):
            total += cosine_sim(feats[i], feats[j])
            count += 1
    return total / count


def main() -> None:
    adj, feats, labels = build_fraud_ring_graph(n_nodes=120, seed=42)
    rng = random.Random(7)
    indices = list(range(len(labels)))
    rng.shuffle(indices)
    train_idx = indices[:72]
    test_idx = indices[72:]

    # 1. Tabular-only baseline (ignores graph edges completely)
    w_tab, b_tab = train_logistic(feats, labels, train_idx)
    acc_tab = eval_accuracy(feats, labels, test_idx, w_tab, b_tab)

    # 2. 2-hop GraphSAGE message-passing features
    hop1 = graphsage_concat_features(adj, feats)
    hop2 = graphsage_concat_features(adj, hop1)
    w_sage, b_sage = train_logistic(hop2, labels, train_idx, epochs=250, lr=0.08)
    acc_sage = eval_accuracy(hop2, labels, test_idx, w_sage, b_sage)

    print("=== Fraud Ring Classification (Test Accuracy) ===")
    print(f"Tabular-Only Baseline : {acc_tab:.3f}")
    print(f"2-Hop GraphSAGE       : {acc_sage:.3f}")

    # 3. Over-smoothing demonstration
    print("\n=== Over-Smoothing Demo (Avg Pairwise Cosine Sim) ===")
    h = feats
    for layer in (0, 1, 2, 10, 30):
        if layer > 0:
            steps = layer - (0 if layer == 1 else (1 if layer == 2 else (2 if layer == 10 else 10)))
            for _ in range(steps):
                h = gcn_propagate(adj, h)
        print(f"After {layer:2d} GCN propagations: avg cosine sim = {average_pairwise_cosine(h):.4f}")


if __name__ == "__main__":
    main()
