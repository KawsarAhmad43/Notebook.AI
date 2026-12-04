"""
Verification suite for Exercise 07.3.1 (ex_01_moe_balancing.py).

Run:
    python verify_ex_01.py
"""

import torch
import torch.nn.functional as F

from ex_01_moe_balancing import ToyMoELayer, compute_load_balancing_loss


def test_load_balancing_loss_bounds() -> None:
    # Uniform routing -> aux_loss == 1.0
    N, E = 8, 4
    uniform_probs = torch.full((N, E), 1.0 / E)
    uniform_idx = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]])
    loss_u, fracs_u = compute_load_balancing_loss(uniform_probs, uniform_idx, E)
    assert torch.allclose(loss_u, torch.tensor(1.0), atol=1e-5), f"Expected 1.0, got {loss_u}"
    assert torch.allclose(fracs_u, torch.full((E,), 0.25), atol=1e-5)

    # Collapsed routing onto Expert 0 -> aux_loss == E (for top-1)
    collapsed_probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N)
    collapsed_idx = torch.zeros((N, 1), dtype=torch.long)
    loss_c, _ = compute_load_balancing_loss(collapsed_probs, collapsed_idx, E)
    assert torch.allclose(loss_c, torch.tensor(float(E)), atol=1e-5), f"Expected {E}, got {loss_c}"
    print("[PASS] test_load_balancing_loss_bounds")


def test_moe_balanced_training() -> None:
    torch.manual_seed(123)
    moe = ToyMoELayer(d_model=32, hidden_dim=64, n_experts=4, top_k=2)
    with torch.no_grad():
        moe.gate.weight[0] += 2.0  # Intentional imbalance at init

    opt = torch.optim.AdamW(moe.parameters(), lr=3e-2)
    proj = torch.randn(32, 32) * 0.2

    last_fracs = None
    for _ in range(150):
        x = torch.randn(16, 8, 32)
        target = x @ proj
        out, aux_loss, fracs = moe(x)
        assert out.shape == x.shape, f"Unexpected shape {out.shape}"
        loss = F.mse_loss(out, target) + 0.1 * aux_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_fracs = fracs

    min_frac = float(last_fracs.min())
    max_frac = float(last_fracs.max())
    assert min_frac > 0.10, f"Expert under-utilized! fracs={last_fracs.tolist()}"
    assert max_frac < 0.45, f"Router collapsed! fracs={last_fracs.tolist()}"
    print(f"[PASS] test_moe_balanced_training (fracs={[round(float(v), 3) for v in last_fracs]})")


if __name__ == "__main__":
    test_load_balancing_loss_bounds()
    test_moe_balanced_training()
    print("All Exercise 07.3.1 tests passed!")
