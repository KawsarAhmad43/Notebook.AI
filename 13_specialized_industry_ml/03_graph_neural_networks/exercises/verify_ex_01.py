"""Verification suite for Exercise 13.03 (Graph Neural Networks)."""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_gnn_message_passing as ex


def test_gcn_normalized_propagate() -> None:
    # Line graph 0 -- 1 -- 2
    adj = {0: [1], 1: [0, 2], 2: [1]}
    feats = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    out = ex.gcn_normalized_propagate(adj, feats)
    # deg_hat: [2, 3, 2]
    # Node 0: 1/sqrt(2*2)*[1,0] + 1/sqrt(2*3)*[0,1] = [0.5, 1/sqrt(6)]
    assert math.isclose(out[0][0], 0.5, rel_tol=1e-6)
    assert math.isclose(out[0][1], 1.0 / math.sqrt(6.0), rel_tol=1e-6)
    # Node 1: 1/sqrt(6)*[1,0] + 1/3*[0,1]
    assert math.isclose(out[1][0], 1.0 / math.sqrt(6.0), rel_tol=1e-6)
    assert math.isclose(out[1][1], 1.0 / 3.0, rel_tol=1e-6)


def test_graphsage_mean_aggregate() -> None:
    adj = {0: [1, 2], 1: [0], 2: []}
    feats = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    out = ex.graphsage_mean_aggregate(adj, feats)
    # Node 0: self [1, 2] + mean([3,4],[5,6])=[4,5] -> [1, 2, 4, 5]
    assert out[0] == [1.0, 2.0, 4.0, 5.0]
    # Isolated node 2: self [5, 6] + zeros [0, 0] -> [5, 6, 0, 0]
    assert out[2] == [5.0, 6.0, 0.0, 0.0]


def test_gat_attention_weights() -> None:
    h_i = [1.0, 0.0]
    neighbors = [[2.0, 0.0], [-1.0, 0.0]]
    a_self = [1.0, 0.0]
    a_neigh = [1.0, 0.0]
    # e0 = LeakyReLU(1 + 2) = 3.0; e1 = LeakyReLU(1 - 1) = 0.0
    alpha = ex.gat_attention_weights(h_i, neighbors, a_self, a_neigh, negative_slope=0.2)
    assert len(alpha) == 2
    assert math.isclose(sum(alpha), 1.0, rel_tol=1e-6)
    exp0 = math.exp(3.0) / (math.exp(3.0) + 1.0)
    assert math.isclose(alpha[0], exp0, rel_tol=1e-6)
    assert ex.gat_attention_weights(h_i, [], a_self, a_neigh) == []


def test_sample_neighbors() -> None:
    adj = {0: [1, 2, 3, 4, 5], 1: [0]}
    rng = random.Random(42)
    s0 = ex.sample_neighbors(adj, 0, k=3, rng=rng)
    assert len(s0) == 3 and len(set(s0)) == 3
    assert set(s0).issubset(set(adj[0]))
    s1 = ex.sample_neighbors(adj, 1, k=3, rng=rng)
    assert s1 == [0]


def test_measure_oversmoothing() -> None:
    identical = [[1.0, 2.0], [1.0, 2.0], [2.0, 4.0]]
    assert math.isclose(ex.measure_oversmoothing(identical), 1.0, rel_tol=1e-6)
    orthogonal = [[1.0, 0.0], [0.0, 1.0]]
    assert math.isclose(ex.measure_oversmoothing(orthogonal), 0.0, abs_tol=1e-6)


if __name__ == "__main__":
    tests = [
        test_gcn_normalized_propagate,
        test_graphsage_mean_aggregate,
        test_gat_attention_weights,
        test_sample_neighbors,
        test_measure_oversmoothing,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nAll 13.03 verification tests passed!")
