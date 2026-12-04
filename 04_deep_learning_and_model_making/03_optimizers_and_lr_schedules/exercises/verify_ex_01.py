"""
Automated verification tests for Exercise 04.3.1 (ex_01_adamw_from_scratch.py).
Verifies exact 50-step parameter trajectory against reference AdamW (and torch.optim.AdamW if installed).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_adamw_from_scratch import StudentAdamW, student_cosine_warmup_lr


def _reference_adamw_50_steps() -> list[float]:
    params = [2.5, -1.5, 0.8]
    m = [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]
    lr, b1, b2, eps, wd = 0.05, 0.9, 0.999, 1e-8, 0.1
    for t in range(1, 51):
        grads = [2.0 * (params[0] - 1.0), 4.0 * params[1], 0.5 * (params[2] + 2.0)]
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        for i in range(3):
            params[i] -= lr * wd * params[i]
            m[i] = b1 * m[i] + (1.0 - b1) * grads[i]
            v[i] = b2 * v[i] + (1.0 - b2) * (grads[i] ** 2)
            mh = m[i] / bc1
            vh = v[i] / bc2
            params[i] -= lr * mh / (math.sqrt(vh) + eps)
    return params


def test_adamw_50_steps() -> None:
    params = [2.5, -1.5, 0.8]
    opt = StudentAdamW(num_params=3, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    for _ in range(50):
        grads = [2.0 * (params[0] - 1.0), 4.0 * params[1], 0.5 * (params[2] + 2.0)]
        opt.step(params, grads)

    ref = _reference_adamw_50_steps()
    max_diff = max(abs(a - b) for a, b in zip(params, ref))
    assert max_diff < 1e-10, f"50-step AdamW mismatch: max_diff={max_diff}"
    print(f"[PASS] StudentAdamW matches reference over 50 steps (max_diff={max_diff:.2e})")

    try:
        import torch

        t_param = torch.tensor([2.5, -1.5, 0.8], dtype=torch.float64, requires_grad=True)
        t_opt = torch.optim.AdamW([t_param], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
        for _ in range(50):
            t_opt.zero_grad()
            loss = (t_param[0] - 1.0) ** 2 + 2.0 * (t_param[1] ** 2) + 0.25 * ((t_param[2] + 2.0) ** 2)
            loss.backward()
            t_opt.step()
        torch_diff = max(abs(params[i] - t_param[i].item()) for i in range(3))
        assert torch_diff < 1e-9, f"Mismatch vs torch.optim.AdamW: {torch_diff}"
        print(f"[PASS] Matches torch.optim.AdamW to {torch_diff:.2e}!")
    except ImportError:
        print("[INFO] PyTorch not installed; skipped optional torch.optim.AdamW cross-check.")


def test_cosine_warmup() -> None:
    lr0 = student_cosine_warmup_lr(step=0, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr9 = student_cosine_warmup_lr(step=9, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_mid = student_cosine_warmup_lr(step=55, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_end = student_cosine_warmup_lr(step=100, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    assert abs(lr0 - 1e-4) < 1e-9
    assert abs(lr9 - 1e-3) < 1e-9
    assert abs(lr_mid - 5.5e-4) < 1e-9
    assert abs(lr_end - 1e-4) < 1e-9
    print("[PASS] Cosine warmup schedule verified!")


if __name__ == "__main__":
    test_adamw_50_steps()
    test_cosine_warmup()
