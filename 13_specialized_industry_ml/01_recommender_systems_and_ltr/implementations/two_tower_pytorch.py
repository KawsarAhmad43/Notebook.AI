"""
Production-Pattern PyTorch Two-Tower Retriever + DLRM Feature Interaction Ranker
================================================================================
Covers:
1. Stage 1 Candidate Generation: UserTower + ItemTower -> L2-normalized (B, D)
   embeddings trained with In-Batch InfoNCE Loss + optional log-Q popularity
   debiasing.
2. Stage 3 Heavy Ranking: DLRM-style pairwise dot-product feature interaction
   layer across dense and sparse embeddings.
3. Evaluation on Recall@10 and NDCG@10.
"""

from typing import Dict, List, Set, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    """Maps user ID + dense user context features to an L2-normalized embedding."""

    def __init__(self, num_users: int, user_feat_dim: int, emb_dim: int = 32):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + user_feat_dim, emb_dim * 2),
            nn.ReLU(),
            nn.Linear(emb_dim * 2, emb_dim),
        )

    def forward(self, user_ids: torch.Tensor, user_feats: torch.Tensor) -> torch.Tensor:
        # user_ids: (B,), user_feats: (B, F_u)
        x = torch.cat([self.user_emb(user_ids), user_feats], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, p=2, dim=-1)  # (B, D)


class ItemTower(nn.Module):
    """Maps item ID + dense item metadata to an L2-normalized embedding."""

    def __init__(self, num_items: int, item_feat_dim: int, emb_dim: int = 32):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + item_feat_dim, emb_dim * 2),
            nn.ReLU(),
            nn.Linear(emb_dim * 2, emb_dim),
        )

    def forward(self, item_ids: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        # item_ids: (B,), item_feats: (B, F_i)
        x = torch.cat([self.item_emb(item_ids), item_feats], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, p=2, dim=-1)  # (B, D)


def in_batch_infonce_loss(
    user_vecs: torch.Tensor,
    item_vecs: torch.Tensor,
    temperature: float = 0.07,
    item_log_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Computes symmetric or user->item InfoNCE loss using in-batch negatives.
    user_vecs: (B, D), item_vecs: (B, D)
    item_log_probs: optional (B,) log P(item) for sampling-bias correction (log-Q).
    """
    logits = (user_vecs @ item_vecs.T) / temperature  # (B, B)
    if item_log_probs is not None:
        # Subtract log P(j) from column j so popular items aren't over-penalized
        logits = logits - item_log_probs.unsqueeze(0)
    labels = torch.arange(user_vecs.size(0), device=user_vecs.device)
    return F.cross_entropy(logits, labels)


class DLRMRanker(nn.Module):
    """
    Stage-3 Heavy Ranker: computes explicit pairwise dot-product interactions
    between dense bottom-MLP output and multiple sparse field embeddings
    (user, item, category, device), then feeds upper-triangular interactions
    into a top MLP to predict P(click / conversion).
    """

    def __init__(self, field_sizes: List[int], dense_dim: int, emb_dim: int = 16):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(sz, emb_dim) for sz in field_sizes]
        )
        self.bottom_mlp = nn.Sequential(
            nn.Linear(dense_dim, emb_dim),
            nn.ReLU(),
        )
        num_fields = len(field_sizes) + 1  # sparse fields + 1 dense representation
        num_interactions = (num_fields * (num_fields - 1)) // 2
        self.top_mlp = nn.Sequential(
            nn.Linear(emb_dim + num_interactions, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, dense_x: torch.Tensor, sparse_x: torch.Tensor) -> torch.Tensor:
        # dense_x: (B, dense_dim), sparse_x: (B, num_sparse_fields)
        dense_repr = self.bottom_mlp(dense_x)  # (B, D)
        sparse_reprs = [
            emb(sparse_x[:, idx]) for idx, emb in enumerate(self.embeddings)
        ]
        # Stack all representations: (B, F, D)
        all_vecs = torch.stack([dense_repr] + sparse_reprs, dim=1)
        # Pairwise dot products: (B, F, F)
        interactions = torch.bmm(all_vecs, all_vecs.transpose(1, 2))
        f = all_vecs.size(1)
        triu_idx = torch.triu_indices(f, f, offset=1, device=dense_x.device)
        flat_inter = interactions[:, triu_idx[0], triu_idx[1]]  # (B, F*(F-1)/2)

        concat = torch.cat([dense_repr, flat_inter], dim=-1)
        return self.top_mlp(concat).squeeze(-1)  # (B,) logits


@torch.no_grad()
def evaluate_retrieval(
    user_tower: UserTower,
    item_tower: ItemTower,
    user_feats: torch.Tensor,
    item_feats: torch.Tensor,
    train_seen: Dict[int, Set[int]],
    test_relevant: Dict[int, Set[int]],
    k: int = 10,
) -> Tuple[float, float]:
    user_tower.eval()
    item_tower.eval()

    num_users = user_feats.size(0)
    num_items = item_feats.size(0)
    u_ids = torch.arange(num_users, device=user_feats.device)
    i_ids = torch.arange(num_items, device=item_feats.device)

    all_u = user_tower(u_ids, user_feats)  # (U, D)
    all_i = item_tower(i_ids, item_feats)  # (I, D)
    scores = all_u @ all_i.T  # (U, I)

    recalls, ndcgs = [], []
    for u, rel_set in test_relevant.items():
        if not rel_set:
            continue
        u_scores = scores[u].clone()
        for seen_i in train_seen.get(u, set()):
            u_scores[seen_i] = -1e9
        topk_items = torch.topk(u_scores, k=k).indices.tolist()

        hits = sum(1 for it in topk_items if it in rel_set)
        recalls.append(hits / len(rel_set))

        dcg = sum(
            (1.0 / math.log2(idx + 2))
            for idx, it in enumerate(topk_items)
            if it in rel_set
        )
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return sum(recalls) / len(recalls), sum(ndcgs) / len(ndcgs)


if __name__ == "__main__":
    torch.manual_seed(42)
    num_users, num_items, clusters = 100, 200, 5
    user_feats = F.one_hot(torch.arange(num_users) % clusters, clusters).float()
    item_feats = F.one_hot(torch.arange(num_items) % clusters, clusters).float()

    u_tower = UserTower(num_users, clusters, emb_dim=32)
    i_tower = ItemTower(num_items, clusters, emb_dim=32)
    opt = torch.optim.Adam(
        list(u_tower.parameters()) + list(i_tower.parameters()), lr=3e-3
    )

    # Synthetic train/test split by cluster
    train_pairs: List[Tuple[int, int]] = []
    train_seen: Dict[int, Set[int]] = {u: set() for u in range(num_users)}
    test_rel: Dict[int, Set[int]] = {u: set() for u in range(num_users)}
    for u in range(num_users):
        c = u % clusters
        matching = [i for i in range(num_items) if i % clusters == c]
        for i in matching[:20]:
            train_pairs.append((u, i))
            train_seen[u].add(i)
        for i in matching[20:25]:
            test_rel[u].add(i)

    for epoch in range(1, 16):
        u_tower.train()
        i_tower.train()
        perm = torch.randperm(len(train_pairs))
        for start in range(0, len(train_pairs), 64):
            idx = perm[start : start + 64]
            if len(idx) < 2:
                continue
            b_u = torch.tensor([train_pairs[j][0] for j in idx])
            b_i = torch.tensor([train_pairs[j][1] for j in idx])
            loss = in_batch_infonce_loss(
                u_tower(b_u, user_feats[b_u]),
                i_tower(b_i, item_feats[b_i]),
                temperature=0.1,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    r10, n10 = evaluate_retrieval(
        u_tower, i_tower, user_feats, item_feats, train_seen, test_rel, k=10
    )
    print(f"PyTorch Two-Tower Eval -> Recall@10: {r10:.4f}, NDCG@10: {n10:.4f}")
