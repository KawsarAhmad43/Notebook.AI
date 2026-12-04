"""Verification suite for Exercises 00.4.1 & 00.4.2."""

import math

from ex_01_roofline_and_fused_softmax import (
    matmul_and_relu_intensity,
    roofline_metrics,
    tiled_online_softmax,
)


def _reference_softmax(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def main() -> None:
    # 1. Arithmetic intensity for 4096x4096x4096 FP16 matmul vs ReLU
    mm_i, relu_i = matmul_and_relu_intensity(4096, 4096, 4096, bytes_per_elem=2)
    # Matmul: 2 * 4096^3 / (3 * 4096^2 * 2) = 4096 / 3 ≈ 1365.33 FLOPs/Byte
    assert abs(mm_i - (4096.0 / 3.0)) < 1e-6, f"Expected ~1365.33 FLOPs/Byte, got {mm_i}"
    # ReLU: 1 / (2 * 2) = 0.25 FLOPs/Byte
    assert abs(relu_i - 0.25) < 1e-9, f"Expected 0.25 FLOPs/Byte, got {relu_i}"

    # 2. Roofline classification on H100 (989 TFLOP/s, 3.35 TB/s -> ridge ~295.2)
    mm_flops = 2.0 * 4096**3
    mm_bytes = 3.0 * (4096**2) * 2.0
    i_mm, perf_mm, reg_mm = roofline_metrics(mm_flops, mm_bytes, peak_tflops=989.0, hbm_bw_tb_s=3.35)
    assert reg_mm == "compute-bound", f"Matmul 4096 should be compute-bound, got {reg_mm}"
    assert abs(perf_mm - 989.0) < 1e-6

    relu_flops = float(4096 * 4096)
    relu_bytes = float(4096 * 4096 * 4)
    i_rl, perf_rl, reg_rl = roofline_metrics(relu_flops, relu_bytes, peak_tflops=989.0, hbm_bw_tb_s=3.35)
    assert reg_rl == "memory-bound", f"ReLU should be memory-bound, got {reg_rl}"
    assert abs(perf_rl - (0.25 * 3.35)) < 1e-6, f"Expected 0.8375 TFLOP/s, got {perf_rl}"

    # 3. Tiled online softmax numerical parity across block sizes and extreme logits
    test_rows = [
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [1000.0, 1001.5, -1000.0, 1002.0, 999.0, 1000.25, 998.5],
        [-50.0, -51.0, -49.5, -60.0],
    ]
    for row in test_rows:
        ref = _reference_softmax(row)
        for bs in (1, 2, 3, 4, 16):
            got = tiled_online_softmax(row, block_size=bs)
            assert len(got) == len(row)
            assert abs(sum(got) - 1.0) < 1e-12, f"Probabilities must sum to 1, got {sum(got)}"
            max_err = max(abs(a - b) for a, b in zip(ref, got))
            assert max_err < 1e-12, f"Parity failed for block_size={bs}: max_err={max_err}"

    print("ALL CHECKS PASSED for Exercises 00.4.1 & 00.4.2!")


if __name__ == "__main__":
    main()
