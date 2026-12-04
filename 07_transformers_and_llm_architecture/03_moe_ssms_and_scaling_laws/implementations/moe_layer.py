"""
07.03 — Sparse Top-K Mixture-of-Experts (MoE) FFN with Load-Balancing Loss.

Run directly to see router collapse without aux_loss vs balanced routing with aux_loss:
    python moe_layer.py
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertMLP(nn.Module):
    """Compact SwiGLU-style expert MLP."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SparseMoEFFN(nn.Module):
    """Top-K Sparse MoE layer with Switch/Mixtral load-balancing loss & optional shared expert."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        n_experts: int = 8,
        top_k: int = 2,
        use_shared_expert: bool = False,
    ) -> None:
        super().__init__()
        if top_k > n_experts:
            raise ValueError("top_k cannot exceed n_experts")
        self.n_experts = n_experts
        self.top_k = top_k

        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([ExpertMLP(d_model, hidden_dim) for _ in range(n_experts)])
        self.shared_expert: Optional[ExpertMLP] = (
            ExpertMLP(d_model, hidden_dim) if use_shared_expert else None
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, D)

        Returns:
            output: (B, T, D)
            aux_loss: scalar load-balancing loss (minimum = 1.0 when uniform)
            expert_fracs: (n_experts,) fraction of tokens routed to each expert
        """
        B, T, D = x.shape
        x_flat = x.view(-1, D)  # (N, D) where N = B * T
        N = x_flat.shape[0]

        router_logits = self.gate(x_flat)  # (N, E)
        router_probs = F.softmax(router_logits, dim=-1)  # (N, E)

        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (N, K)
        # Renormalize selected Top-K weights to sum to 1
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # Load-balancing auxiliary loss: E * sum_i (f_i * P_i)
        one_hot = F.one_hot(topk_indices, num_classes=self.n_experts).float()  # (N, K, E)
        tokens_per_expert = one_hot.sum(dim=(0, 1))  # (E,)
        f_i = tokens_per_expert / (N * self.top_k)  # fraction of routed slots per expert
        P_i = router_probs.mean(dim=0)  # mean router probability per expert
        aux_loss = self.n_experts * torch.sum(f_i * P_i)

        # Dispatch tokens to each expert
        out_flat = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            # Mask of shape (N, K) where token n selected expert_idx at slot k
            mask = topk_indices == expert_idx
            if not mask.any():
                continue
            token_ids, slot_ids = torch.where(mask)
            expert_out = expert(x_flat[token_ids])
            weights = topk_weights[token_ids, slot_ids].unsqueeze(-1)
            out_flat.index_add_(0, token_ids, expert_out * weights)

        if self.shared_expert is not None:
            out_flat = out_flat + self.shared_expert(x_flat)

        return out_flat.view(B, T, D), aux_loss, f_i.detach()


def _train_toy(aux_weight: float, steps: int = 120) -> torch.Tensor:
    torch.manual_seed(7)
    moe = SparseMoEFFN(d_model=32, hidden_dim=64, n_experts=4, top_k=2)
    # Bias initial gate weights heavily toward Expert 0 to simulate early imbalance
    with torch.no_grad():
        moe.gate.weight[0] += 2.5

    opt = torch.optim.AdamW(moe.parameters(), lr=3e-2)
    target_proj = torch.randn(32, 32) * 0.2

    last_fracs = torch.zeros(4)
    for _ in range(steps):
        x = torch.randn(16, 8, 32)
        target = x @ target_proj
        out, aux_loss, fracs = moe(x)
        loss = F.mse_loss(out, target) + aux_weight * aux_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_fracs = fracs
    return last_fracs


if __name__ == "__main__":
    collapsed = _train_toy(aux_weight=0.0)
    balanced = _train_toy(aux_weight=0.1)
    print("Expert utilization WITHOUT aux_loss:", [round(float(v), 3) for v in collapsed])
    print("Expert utilization WITH    aux_loss:", [round(float(v), 3) for v in balanced])
