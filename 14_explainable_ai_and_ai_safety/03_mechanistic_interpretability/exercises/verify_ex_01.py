"""Verification tests for Ex 14.3.1 (pure Python)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_logit_lens_and_sae as ex  # noqa: E402


def test_logit_lens_sae_and_patching() -> None:
    # 1. Logit Lens test
    states = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]
    w_u = [[1.0, -1.0], [0.0, 0.0]]
    probs = ex.logit_lens_probs(states, w_u)
    assert len(probs) == 3
    assert math.isclose(probs[0][0], 0.5, abs_tol=1e-6)
    assert probs[2][0] > probs[1][0] > probs[0][0] > 0.5

    # 2. SAE forward & loss + decoder normalization
    w_enc = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    b_enc = [0.0, 0.0, 0.0]
    w_dec = [[3.0, 0.0, -4.0], [0.0, 5.0, 0.0]]
    b_dec = [0.0, 0.0]
    ex.normalize_decoder_columns(w_dec)
    for j in range(3):
        col_norm = math.sqrt(sum(w_dec[i][j] ** 2 for i in range(2)))
        assert math.isclose(col_norm, 1.0, abs_tol=1e-6), f"Col {j} norm={col_norm}"

    x_hat, f, loss = ex.sae_forward_and_loss(
        [1.5, 0.0], w_enc, b_enc, w_dec, b_dec, l1_coef=0.1
    )
    assert math.isclose(f[0], 1.5, abs_tol=1e-6)
    assert math.isclose(f[2], 0.0, abs_tol=1e-6)  # ReLU clipped
    assert math.isclose(x_hat[0], 1.5, abs_tol=1e-6)
    assert math.isclose(loss, 0.15, abs_tol=1e-6)

    # 3. Activation Patching: layer 1 is the sole causal gate
    layers = [
        lambda h: [h[0] * 0.5, h[1]],
        lambda h: [2.0 if h[0] > 0.0 else -2.0, h[1]],
        lambda h: [h[0] * 1.0, h[1]],
    ]
    rec = ex.causal_patch_effect(
        layers,
        x_clean=[1.0, 0.0],
        x_corrupt=[-1.0, 0.0],
        unembed_fn=lambda v: [v[0], -v[0]],
        target_idx=0,
        foil_idx=1,
    )
    assert math.isclose(rec[1], 1.0, abs_tol=1e-6), f"Layer 1 should recover 1.0, got {rec}"
    assert abs(rec[0]) < 1e-6, f"Layer 0 patched before gate should recover 0.0, got {rec[0]}"


if __name__ == "__main__":
    test_logit_lens_sae_and_patching()
    print("ALL 14.03 VERIFICATION TESTS PASSED!")
