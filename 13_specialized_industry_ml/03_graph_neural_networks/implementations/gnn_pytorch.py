"""
Production-Pattern PyTorch GNNs: GCN, GraphSAGE (with Neighbor Sampling) & GAT
=============================================================================
Covers:
1. GCNLayer: Symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} X W.
2. GraphSAGELayer: Inductive [h_v || mean(h_u)] projection + mini-batch neighbor
   sampling for billion-edge scalability.
3. GATLayer: Multi-head / single-head attention-weighted neighbor aggregation.
4. Comparison: 2-layer GraphSAGE vs Tabular MLP on a synthetic fraud ring.
"""

from typing import Dict, List
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """Full-batch GCN layer: H' = D^{-1/2} A_hat D^{-1/2} H W."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), adj_norm: (N, N)
        support = self.linear(x)  # (N, out_dim)
        return adj_norm @ support  # (N, out_dim)


class GraphSAGELayer(nn.Module):
    """Inductive GraphSAGE layer: h_v' = W [h_v || mean_{u in S(v)} h_u]."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim, bias=True)

    def forward(self, x: torch.Tensor, adj_row_norm: torch.Tensor) -> torch.Tensor:
        # adj_row_norm: (N, N) row-normalized adjacency (without self-loop)
        neigh_mean = adj_row_norm @ x  # (N, in_dim)
        combined = torch.cat([x, neigh_mean], dim=-1)  # (N, 2 * in_dim)
        return self.linear(combined)


class GATLayer(nn.Module):
    """Graph Attention Network layer (single-head for clarity)."""

    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_self = nn.Parameter(torch.empty(out_dim, 1))
        self.a_neigh = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_uniform_(self.a_self)
        nn.init.xavier_uniform_(self.a_neigh)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x: torch.Tensor, adj_with_self: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), adj_with_self: (N, N) binary mask (1 if edge or self-loop)
        h = self.W(x)  # (N, out_dim)
        # Decompose a^T [h_i || h_j] = (h_i @ a_self) + (h_j @ a_neigh)^T
        e_self = h @ self.a_self  # (N, 1)
        e_neigh = (h @ self.a_neigh).T  # (1, N)
        e = self.leaky_relu(e_self + e_neigh)  # (N, N)

        # Mask non-edges to -inf before softmax
        e = e.masked_fill(adj_with_self == 0, -1e9)
        alpha = F.softmax(e, dim=-1)  # (N, N)
        return alpha @ h  # (N, out_dim)


def sample_neighbors(
    adj_list: Dict[int, List[int]], node_ids: List[int], k: int, seed: int = 0
) -> Dict[int, List[int]]:
    """
    Inductive mini-batch neighbor sampling (GraphSAGE).
    Bounds computation per node to O(k) regardless of max node degree!
    """
    rng = random.Random(seed)
    sampled: Dict[int, List[int]] = {}
    for v in node_ids:
        neighs = adj_list.get(v, [])
        if len(neighs) <= k:
            sampled[v] = list(neighs)
        else:
            sampled[v] = rng.sample(neighs, k)
    return sampled


class GraphSAGEClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int = 2):
        super().__init__()
        self.sage1 = GraphSAGELayer(in_dim, hidden_dim)
        self.sage2 = GraphSAGELayer(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj_row_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.sage1(x, adj_row_norm))
        h = F.dropout(h, p=0.3, training=self.training)
        return self.sage2(h, adj_row_norm)


if __name__ == "__main__":
    torch.manual_seed(42)
    n_nodes, in_dim = 120, 4
    labels = torch.tensor([1 if i < 40 else 0 for i in range(n_nodes)])

    # Build adjacency matrix with strong intra-class fraud rings
    adj = torch.zeros(n_nodes, n_nodes)
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            p = 0.20 if labels[u] == labels[v] else 0.015
            if torch.rand(1).item() < p:
                adj[u, v] = 1.0
                adj[v, u] = 1.0

    # Row-normalize adjacency for GraphSAGE mean aggregation
    deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    adj_row_norm = adj / deg

    # Weak noisy node features
    x = torch.randn(n_nodes, in_dim)
    x[:40, 0] += 0.3

    perm = torch.randperm(n_nodes)
    train_mask = perm[:72]
    test_mask = perm[72:]

    # Tabular MLP baseline
    mlp = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Linear(16, 2))
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=0.02)
    for _ in range(150):
        opt_mlp.zero_grad()
        loss = F.cross_entropy(mlp(x)[train_mask], labels[train_mask])
        loss.backward()
        opt_mlp.step()
    mlp_acc = (mlp(x)[test_mask].argmax(-1) == labels[test_mask]).float().mean().item()

    # 2-layer GraphSAGE
    gnn = GraphSAGEClassifier(in_dim, hidden_dim=16, num_classes=2)
    opt_gnn = torch.optim.Adam(gnn.parameters(), lr=0.02, weight_decay=5e-4)
    for _ in range(150):
        gnn.train()
        opt_gnn.zero_grad()
        logits = gnn(x, adj_row_norm)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        opt_gnn.step()

    gnn.eval()
    with torch.no_grad():
        gnn_acc = (
            (gnn(x, adj_row_norm)[test_mask].argmax(-1) == labels[test_mask])
            .float()
            .mean()
            .item()
        )
    print(f"Tabular MLP Test Acc : {mlp_acc:.3f}")
    print(f"2-Layer GraphSAGE Acc: {gnn_acc:.3f}")
