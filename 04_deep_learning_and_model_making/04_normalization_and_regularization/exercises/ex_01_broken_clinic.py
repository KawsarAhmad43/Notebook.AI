"""
Exercise 04.4.1 — Normalization & Broken Network Clinic

Your task:
1. Implement `student_layernorm` and `student_rmsnorm` in pure Python.
2. Fix the 5 deliberately broken functions below:
   - `bug1_cross_entropy_from_logits`: currently applies softmax before log-loss!
   - `bug2_train_step_zero_grad`: currently forgets to zero gradients between steps!
   - `bug3_batchnorm_eval_mode`: currently uses batch stats instead of running stats at eval!
   - `bug4_clip_gradients`: currently returns unclipped exploding gradients!
   - `bug5_kaiming_init_std`: currently returns 1.0 instead of Kaiming ReLU std!

Run verification with:
    python 04_deep_learning_and_model_making/04_normalization_and_regularization/exercises/verify_ex_01.py
"""

from __future__ import annotations
import math
from typing import List


def student_layernorm(row: List[float], gamma: List[float], beta: List[float], eps: float = 1e-5) -> List[float]:
    # TODO 1: Normalize `row` across its features using mean and variance, then scale by gamma and shift by beta.
    raise NotImplementedError("Complete TODO 1 in student_layernorm")


def student_rmsnorm(row: List[float], gamma: List[float], eps: float = 1e-6) -> List[float]:
    # TODO 2: Normalize `row` by sqrt(mean(x^2) + eps) and scale by gamma (NO mean subtraction).
    raise NotImplementedError("Complete TODO 2 in student_rmsnorm")


def bug1_cross_entropy_from_logits(logits: List[float], target_idx: int) -> float:
    """BUG 1: Currently converts logits -> probs with softmax, then treats probs as logits!"""
    # BROKEN CODE (fix this!):
    max_l = max(logits)
    exps = [math.exp(v - max_l) for v in logits]
    probs = [e / sum(exps) for e in exps]
    # Passing `probs` into another log-softmax is the classic double-softmax bug!
    m2 = max(probs)
    exps2 = [math.exp(p - m2) for p in probs]
    probs2 = [e / sum(exps2) for e in exps2]
    return -math.log(probs2[target_idx])


def bug2_accumulate_grads_correctly(grad_steps: List[float]) -> float:
    """BUG 2: Simulates 3 steps of gradient computation without zero_grad()."""
    # BROKEN CODE (fix so each step starts with grad = 0.0 and returns ONLY the final step's grad):
    grad = 0.0
    for g in grad_steps:
        grad += g  # Missing zero_grad()!
    return grad


def bug3_batchnorm_infer_single(
    x: List[float], running_mean: List[float], running_var: List[float], eps: float = 1e-5
) -> List[float]:
    """BUG 3: Currently computes batch stats on a single sample (batch_size=1), zeroing it out!"""
    # BROKEN CODE (fix to use running_mean and running_var instead of x itself!):
    batch_mean = x  # At B=1, sample == mean!
    batch_var = [0.0 for _ in x]
    return [(xi - m) / math.sqrt(v + eps) for xi, m, v in zip(x, batch_mean, batch_var)]


def bug4_clip_gradients(grads: List[float], max_norm: float = 1.0) -> List[float]:
    """BUG 4: Returns exploding gradients untouched instead of global L2 norm clipping."""
    # BROKEN CODE (fix to scale grads by max_norm / total_norm when total_norm > max_norm):
    return list(grads)


def bug5_kaiming_init_std(fan_in: int) -> float:
    """BUG 5: Returns 1.0 (which explodes deep ReLU nets) instead of Kaiming ReLU std."""
    # BROKEN CODE (fix to return sqrt(2.0 / fan_in)):
    return 1.0
