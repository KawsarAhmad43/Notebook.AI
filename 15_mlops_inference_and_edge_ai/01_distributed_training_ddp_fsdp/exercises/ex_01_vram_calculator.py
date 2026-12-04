"""
Exercise 15.1.1 — Build an Exact Distributed VRAM & Parallelism Calculator.

Instructions:
Complete the 4 functions below (marked with TODO). Do NOT change function signatures.
Run `python verify_ex_01.py` in this folder to test your implementation.
"""

from typing import Literal

Strategy = Literal["ddp", "zero1", "zero2", "zero3"]
BYTES_PER_GB = 1024 ** 3


def estimate_static_vram_gb(
    params_billions: float,
    strategy: Strategy,
    dp_size: int,
    tp_size: int = 1,
    pp_size: int = 1,
) -> dict[str, float]:
    """
    Compute per-GPU static VRAM (in GB, using 1024**3 bytes/GB) for mixed-precision
    BF16 + FP32 AdamW training (16 bytes/param total: 2B weights + 2B grads + 12B optimizer).

    Returns a dict with keys:
      'weights_gb', 'grads_gb', 'optimizer_gb', 'total_static_gb'

    Hints:
    1. Total parameters = params_billions * 1e9.
    2. Tensor + Pipeline parallelism split the model first:
       local_params = total_params / (tp_size * pp_size)
    3. Across `dp_size` GPUs:
       - 'ddp'  : nothing sharded (w_div=1, g_div=1, opt_div=1)
       - 'zero1': optimizer sharded (w_div=1, g_div=1, opt_div=dp_size)
       - 'zero2': optimizer + grads sharded (w_div=1, g_div=dp_size, opt_div=dp_size)
       - 'zero3': all sharded (w_div=dp_size, g_div=dp_size, opt_div=dp_size)
    """
    # TODO: Implement exact per-GPU static VRAM calculation
    raise NotImplementedError("Complete estimate_static_vram_gb")


def estimate_dp_comm_gb(
    params_billions: float,
    strategy: Strategy,
    dp_size: int,
    tp_size: int = 1,
    pp_size: int = 1,
) -> float:
    """
    Compute per-GPU Data-Parallel communication volume per step (in GB, 1024**3)
    for BF16 (2 bytes/param).

    Hints:
    - If dp_size <= 1, communication is 0.0.
    - local_model_bytes = (params_billions * 1e9 / (tp_size * pp_size)) * 2
    - DDP / ZeRO-1 / ZeRO-2: Ring-AllReduce or ReduceScatter+AllGather = 2 * (dp-1)/dp * local_model_bytes
    - ZeRO-3: Fwd AllGather + Bwd AllGather + ReduceScatter = 3 * (dp-1)/dp * local_model_bytes
    """
    # TODO: Implement DP communication volume
    raise NotImplementedError("Complete estimate_dp_comm_gb")


def pipeline_bubble_fraction(pp_size: int, num_micro_batches: int) -> float:
    """
    Compute the 1F1B pipeline bubble (idle time) fraction.

    Hint:
    - If pp_size <= 1, bubble is 0.0.
    - Otherwise: (pp_size - 1) / (num_micro_batches + pp_size - 1)
    """
    # TODO: Implement pipeline bubble fraction
    raise NotImplementedError("Complete pipeline_bubble_fraction")


def recommend_strategy(
    params_billions: float,
    num_gpus: int,
    gpu_vram_gb: float = 80.0,
    activation_gb: float = 12.0,
) -> Strategy:
    """
    Return the lowest-communication strategy ('ddp', 'zero1', 'zero2', 'zero3')
    that fits (total_static_gb + activation_gb <= gpu_vram_gb) using pure DP (tp=1, pp=1).
    If even 'zero3' does not fit, return 'zero3'.

    Hint:
    Check strategies in order: ['ddp', 'zero1', 'zero2', 'zero3'].
    """
    # TODO: Pick the minimal-communication strategy that fits in VRAM
    raise NotImplementedError("Complete recommend_strategy")
