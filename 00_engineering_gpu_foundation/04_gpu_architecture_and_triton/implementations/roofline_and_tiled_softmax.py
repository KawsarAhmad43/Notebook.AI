"""From-scratch GPU Roofline calculator + Tiled Online Softmax simulator.

Part 1 (Roofline Model):
  Computes Arithmetic Intensity I = FLOPs / Bytes_HBM and Achievable Performance
  = min(Peak_FLOPs, I * BW_HBM) for common ML kernels on H100 / A100 GPUs.

Part 2 (Tiled Online Softmax):
  Simulates how SRAM-tiled kernels (like Triton / FlashAttention) compute exact
  Softmax over a long row of length D in chunks of `block_size` without ever
  materializing multiple HBM passes:
    - Maintains running max `m` and running exp-sum `l` across tiles.
    - Rescales `l` by `exp(m_old - m_new)` when a new tile has a larger max.
    - Achieves bit-accurate parity with standard 3-pass Softmax.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_tflops_fp16: float
    hbm_bw_tb_s: float

    @property
    def ridge_point(self) -> float:
        """FLOPs/Byte threshold where kernel transitions from memory-bound to compute-bound."""
        return (self.peak_tflops_fp16 * 1e12) / (self.hbm_bw_tb_s * 1e12)


H100_SXM = GPUSpec("NVIDIA H100 SXM (FP16 Tensor Core)", peak_tflops_fp16=989.0, hbm_bw_tb_s=3.35)
A100_SXM = GPUSpec("NVIDIA A100 SXM (FP16 Tensor Core)", peak_tflops_fp16=312.0, hbm_bw_tb_s=2.04)


def roofline_analysis(name: str, flops: float, bytes_hbm: float, gpu: GPUSpec) -> dict[str, float | str]:
    intensity = flops / bytes_hbm
    achieved_tflops = min(gpu.peak_tflops_fp16, (intensity * gpu.hbm_bw_tb_s))
    bound = "compute-bound" if intensity >= gpu.ridge_point else "memory-bound"
    return {
        "kernel": name,
        "intensity_flops_per_byte": intensity,
        "ridge_point": gpu.ridge_point,
        "achieved_tflops": achieved_tflops,
        "utilization_pct": 100.0 * achieved_tflops / gpu.peak_tflops_fp16,
        "regime": bound,
    }


def naive_softmax_row(row: list[float]) -> list[float]:
    """Standard 3-pass safe softmax (simulates 3 HBM passes if unfused)."""
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def tiled_online_softmax_row(row: list[float], block_size: int = 4) -> list[float]:
    """2-pass tiled online softmax (simulates SRAM blocking over a long row).

    Pass 1 (streaming tiles): update running (m, l) in SRAM without storing all exps.
    Pass 2 (streaming tiles): write normalized outputs exp(x - m) / l.
    """
    n = len(row)
    m = -math.inf
    l = 0.0

    # Tile pass 1: online max and sum-of-exps
    for start in range(0, n, block_size):
        tile = row[start : start + block_size]
        tile_m = max(tile)
        new_m = max(m, tile_m)
        # Rescale previous accumulator to the new max
        l = l * math.exp(m - new_m) + sum(math.exp(x - new_m) for x in tile)
        m = new_m

    # Tile pass 2: normalize and write output
    out = [0.0] * n
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        for idx in range(start, end):
            out[idx] = math.exp(row[idx] - m) / l
    return out


def demo() -> None:
    print(f"=== Roofline Analysis on {H100_SXM.name} (Ridge Point = {H100_SXM.ridge_point:.1f} FLOPs/Byte) ===")
    # 1. FP16 Matmul: M=N=K=4096 -> 2*M*N*K FLOPs, (M*K + K*N + M*N)*2 bytes
    m = n = k = 4096
    mm_flops = 2.0 * m * n * k
    mm_bytes = (m * k + k * n + m * n) * 2.0
    print("Matmul 4096x4096:", roofline_analysis("Matmul_4096", mm_flops, mm_bytes, H100_SXM))

    # 2. Elementwise ReLU on 16M FP16 elements: 1 FLOP/elem, 2 bytes read + 2 bytes write = 4 bytes/elem
    elems = 16_000_000
    relu_flops = 1.0 * elems
    relu_bytes = 4.0 * elems
    print("Elementwise ReLU:", roofline_analysis("ReLU_16M", relu_flops, relu_bytes, H100_SXM))

    # 3. Tiled online softmax parity check
    logits = [1000.0, 1001.5, 998.0, -500.0, 1002.0, 999.0, 1000.25, 1001.0, 995.0]
    ref = naive_softmax_row(logits)
    tiled = tiled_online_softmax_row(logits, block_size=3)
    max_err = max(abs(a - b) for a, b in zip(ref, tiled))
    print(f"\nTiled Online Softmax max error vs reference: {max_err:.2e}")
    assert max_err < 1e-12


if __name__ == "__main__":
    demo()
