"""Ex 14.3.1: Logit Lens, Sparse Autoencoder, and Activation Patching.

Complete the 4 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import Callable, List, Sequence, Tuple


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def logit_lens_probs(
    residual_states: Sequence[Sequence[float]],
    unembed_matrix: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Project each layer's residual vector [d_model] through W_U [d_model, V] -> softmax."""
    # TODO:
    # For each layer vector h in residual_states:
    #   1. Compute logits[v] = sum_i h[i] * unembed_matrix[i][v] for v in range(V).
    #   2. Apply _softmax(logits) and append to output list.
    raise NotImplementedError


def sae_forward_and_loss(
    x: Sequence[float],
    w_enc: Sequence[Sequence[float]],
    b_enc: Sequence[float],
    w_dec: Sequence[Sequence[float]],
    b_dec: Sequence[float],
    l1_coef: float,
) -> Tuple[List[float], List[float], float]:
    """Compute SAE reconstruction x_hat, sparse latents f, and L2 + L1 loss.

    Shapes:
      x: [d_model]
      w_enc: [d_dict][d_model], b_enc: [d_dict]
      w_dec: [d_model][d_dict], b_dec: [d_model]
    """
    # TODO:
    # 1. x_centered[i] = x[i] - b_dec[i]
    # 2. f[j] = max(0.0, b_enc[j] + sum_i w_enc[j][i] * x_centered[i])
    # 3. x_hat[i] = b_dec[i] + sum_j w_dec[i][j] * f[j]
    # 4. loss = sum_i (x_hat[i] - x[i])**2 + l1_coef * sum_j abs(f[j])
    # 5. Return (x_hat, f, loss)
    raise NotImplementedError


def normalize_decoder_columns(w_dec: List[List[float]]) -> None:
    """In-place unit L2 normalization of each column j of w_dec [d_model][d_dict]."""
    # TODO:
    # For each column j in range(len(w_dec[0])):
    #   compute norm = sqrt(sum_i w_dec[i][j]**2)
    #   if norm > 1e-12: divide each w_dec[i][j] by norm
    raise NotImplementedError


def causal_patch_effect(
    layer_fns: Sequence[Callable[[Sequence[float]], List[float]]],
    x_clean: Sequence[float],
    x_corrupt: Sequence[float],
    unembed_fn: Callable[[Sequence[float]], List[float]],
    target_idx: int,
    foil_idx: int,
) -> List[float]:
    """Return normalized logit-difference recovery when patching each layer from clean."""
    # TODO:
    # 1. Run x_clean through layer_fns, caching clean_states[l] after each layer l.
    #    Compute clean_diff = logits[target_idx] - logits[foil_idx].
    # 2. Run x_corrupt through layer_fns to get corrupt_diff.
    # 3. For each patch_layer in range(len(layer_fns)):
    #    Run x_corrupt, but at idx == patch_layer replace h with clean_states[idx][:].
    #    Compute patched_diff and recovery = (patched_diff - corrupt_diff) / (clean_diff - corrupt_diff).
    raise NotImplementedError
