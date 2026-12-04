"""
Broken Network Clinic (PyTorch Reference):
Demonstrates 5 classic PyTorch bugs and their exact fixes:
1. Double-softmax (passing F.softmax(logits) into nn.CrossEntropyLoss).
2. Missing optimizer.zero_grad().
3. BatchNorm in train() mode on batch_size=1 during inference.
4. Exploding gradients without clip_grad_norm_.
5. Bad N(0, 1) initialization on deep networks vs Kaiming init.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def run_clinic() -> None:
    if not HAS_TORCH:
        print("PyTorch not installed; read the 5 clinic patterns below or run norms_from_scratch.py.")
        return

    torch.manual_seed(0)

    # Bug 1: CrossEntropyLoss expects RAW logits, not softmax probabilities
    logits = torch.tensor([[2.0, 0.5, -1.0]])
    target = torch.tensor([0])
    bad_loss = F.cross_entropy(F.softmax(logits, dim=-1), target)
    good_loss = F.cross_entropy(logits, target)
    print(f"Bug 1 (Double Softmax): bad_loss={bad_loss.item():.4f} vs good_loss={good_loss.item():.4f}")

    # Bug 2: Missing zero_grad() accumulates gradients across steps
    w = torch.tensor([1.0], requires_grad=True)
    for _ in range(3):
        (w * 2.0).backward()
    print(f"Bug 2 (No zero_grad): w.grad after 3 steps={w.grad.item():.1f} (expected 2.0, got 6.0!)")

    # Bug 3: BatchNorm in train() mode with B=1 raises ValueError
    bn = nn.BatchNorm1d(4)
    try:
        bn(torch.randn(1, 4))
    except ValueError as e:
        print(f"Bug 3 (BN train B=1): Caught expected error -> {e}")
    bn.eval()
    _ = bn(torch.randn(1, 4))
    print("Bug 3 Fixed: bn.eval() works cleanly on B=1")

    # Bug 4: Exploding gradient clipping
    g_tensor = torch.tensor([100.0, 100.0], requires_grad=True)
    (g_tensor.sum() * 10.0).backward()
    norm_before = torch.nn.utils.clip_grad_norm_([g_tensor], max_norm=1.0)
    print(f"Bug 4 (Grad Clip): norm_before={norm_before:.2f}, norm_after={g_tensor.grad.norm():.2f}")

    # Bug 5: Deep N(0, 1) init explodes vs Kaiming
    layers = nn.Sequential(*[nn.Sequential(nn.Linear(64, 64, bias=False), nn.ReLU()) for _ in range(20)])
    for m in layers.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 1.0)
    print(f"Bug 5 (N(0,1) 20L): out std = {layers(torch.randn(4, 64)).std().item():.3e}")
    for m in layers.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    print(f"Bug 5 Fixed (Kaiming 20L): out std = {layers(torch.randn(4, 64)).std().item():.4f}")


if __name__ == "__main__":
    run_clinic()
