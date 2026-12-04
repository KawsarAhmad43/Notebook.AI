"""
Verification suite for Exercise 03.7.1 (ex_01_clustering.py).
Run:
    python exercises/verify_ex_01.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_clustering as ex


def test_kmeans_pp():
    X = [[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]]
    centroids = ex.kmeans_pp_init(X, k=2, seed=42)
    assert len(centroids) == 2
    # One centroid should be near (0,0) and the other near (10,10)
    xs = sorted(c[0] for c in centroids)
    assert xs[0] < 1.0 and xs[1] > 9.0, f"Expected well-separated centroids, got {centroids}"
    print("[PASS] kmeans_pp_init")


def test_dbscan_moons_and_outlier():
    # Two separated dense clusters + 1 outlier
    X = [[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [0.2, 0.2]] + \
        [[5.0, 5.0], [5.2, 5.0], [5.0, 5.2], [5.2, 5.2]] + \
        [[20.0, 20.0]]
    labels = ex.dbscan_cluster(X, eps=0.35, min_samples=3)
    assert len(labels) == len(X)
    assert labels[-1] == -1, f"Expected outlier label -1, got {labels[-1]}"
    assert len(set(labels[:4])) == 1 and labels[0] >= 0
    assert len(set(labels[4:8])) == 1 and labels[4] >= 0
    assert labels[0] != labels[4]
    print("[PASS] dbscan_cluster")


def test_gmm_e_step():
    X = [[0.0, 0.0], [10.0, 10.0]]
    weights = [0.5, 0.5]
    means = [[0.0, 0.0], [10.0, 10.0]]
    covs = [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]
    resp, ll = ex.gmm_e_step_2d(X, weights, means, covs)
    assert len(resp) == 2 and len(resp[0]) == 2
    assert resp[0][0] > 0.999 and resp[1][1] > 0.999
    assert math.isfinite(ll)
    print(f"[PASS] gmm_e_step_2d (LL={ll:.3f})")


if __name__ == "__main__":
    test_kmeans_pp()
    test_dbscan_moons_and_outlier()
    test_gmm_e_step()
    print("\nAll 03.07 verification checks passed!")
