"""
Exercise 13.03: GNN Message Passing (GCN, GraphSAGE, GAT & Over-Smoothing)
==========================================================================
Complete the 5 TODO functions below using pure Python.
Run `python verify_ex_01.py` from this folder to check your work.
"""

import math
import random
from typing import Dict, List, Sequence


def gcn_normalized_propagate(
    adj: Dict[int, List[int]], node_feats: Sequence[Sequence[float]]
) -> List[List[float]]:
    """
    Perform one step of symmetric normalized GCN propagation (with self-loops):
        X'_i = sum_{j in N(i) U {i}} (1 / sqrt(deg_hat(i) * deg_hat(j))) * X_j
    where deg_hat(u) = len(adj[u]) + 1 (counting self-loop).

    Note: `adj[i]` contains neighbor IDs (without self-loop).
    """
    # TODO: Implement gcn_normalized_propagate
    raise NotImplementedError


def graphsage_mean_aggregate(
    adj: Dict[int, List[int]], node_feats: Sequence[Sequence[float]]
) -> List[List[float]]:
    """
    For each node v, return `[h_v || mean_{u in N(v)} h_u]` (length 2 * D).
    If node v has no neighbors (`adj[v]` is empty), use a zero vector of length D
    for the neighbor mean.
    """
    # TODO: Implement graphsage_mean_aggregate
    raise NotImplementedError


def gat_attention_weights(
    h_i: Sequence[float],
    neighbor_feats: Sequence[Sequence[float]],
    a_self: Sequence[float],
    a_neigh: Sequence[float],
    negative_slope: float = 0.2,
) -> List[float]:
    """
    Compute GAT attention weights alpha_{ij} from node i to each j in `neighbor_feats`:
      1. For each neighbor vector h_j:
           raw = dot(a_self, h_i) + dot(a_neigh, h_j)
           e_{ij} = raw if raw >= 0 else negative_slope * raw   (LeakyReLU)
      2. Apply numerically stable softmax across all neighbors j:
           m = max(e)
           exps = [math.exp(val - m) for val in e]
           alpha = [v / sum(exps) for v in exps]
      3. Return `alpha` (sums to 1.0). Return [] if `neighbor_feats` is empty.
    """
    # TODO: Implement gat_attention_weights
    raise NotImplementedError


def sample_neighbors(
    adj: Dict[int, List[int]], node_id: int, k: int, rng: random.Random
) -> List[int]:
    """
    Inductive GraphSAGE neighbor sampling:
      - If `len(adj[node_id]) <= k`, return a copy of `adj[node_id]`.
      - Otherwise, return `rng.sample(adj[node_id], k)` (k unique neighbors).
    """
    # TODO: Implement sample_neighbors
    raise NotImplementedError


def measure_oversmoothing(node_feats: Sequence[Sequence[float]]) -> float:
    """
    Compute the average pairwise cosine similarity across all pairs (i < j)
    of nodes in `node_feats`.
    Return 0.0 if fewer than 2 nodes exist.
    """
    # TODO: Implement measure_oversmoothing
    raise NotImplementedError
