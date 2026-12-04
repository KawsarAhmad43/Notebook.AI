"""
Exercise 07.3.1 — Implement Sparse Top-2 MoE Routing & Load-Balancing Loss.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_load_balancing_loss(
    router_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    n_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Switch/Mixtral auxiliary load-balancing loss:
        L_aux = E * sum_i (f_i * P_i)

    Args:
        router_probs: Softmax probabilities of shape (N, E).
        topk_indices: Selected expert indices of shape (N, K).
        n_experts: Total number of experts E.

    Returns:
        aux_loss: Scalar tensor.
        f_i: Tensor of shape (E,) giving the fraction of routed slots per expert.

    Hints:
        1. Convert topk_indices to one-hot of shape (N, K, E) using F.one_hot(...).float().
        2. Sum over dims (0, 1) and divide by (N * K) to get f_i.
        3. Compute P_i = router_probs.mean(dim=0).
        4. Return (n_experts * torch.sum(f_i * P_i), f_i.detach()).
    """
    # TODO: Implement load-balancing loss
    raise NotImplementedError("Implement compute_load_balancing_loss")


class ToyMoELayer(nn.Module):
    """Sparse Top-K MoE layer."""

    def __init__(self, d_model: int, hidden_dim: int, n_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, hidden_dim, bias=False),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, d_model, bias=False),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (output, aux_loss, expert_fractions).

        Hints:
            1. Flatten x to (N, D) where N = B * T.
            2. Compute router_probs = F.softmax(self.gate(x_flat), dim=-1).
            3. Select topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1).
            4. Renormalize topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9).
            5. Call compute_load_balancing_loss(router_probs, topk_indices, self.n_experts).
            6. Dispatch tokens to each expert and accumulate weighted outputs into out_flat.
        """
        # TODO: Implement ToyMoELayer.forward
        raise NotImplementedError("Implement ToyMoELayer.forward")
