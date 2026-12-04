"""Verification script for Exercise 16.1.1 (Scale Math & GPU Fleet Sizing)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_scale_math as ex


def run_tests() -> None:
    # 1. Peak QPS
    peak = ex.compute_peak_qps(86_400_000, peak_multiplier=3.0)
    assert abs(peak - 3000.0) < 1e-6, f"Expected 3000.0, got {peak}"

    # 2. HNSW RAM
    ram_gb = ex.compute_hnsw_ram_gb(
        num_vectors=10_000_000,
        dim=768,
        bytes_per_dim=2,
        hnsw_overhead=1.35,
        metadata_bytes_per_vec=64,
        replication_factor=2,
    )
    expected_bytes = (10_000_000 * 768 * 2 * 1.35 + 10_000_000 * 64) * 2
    expected_gb = expected_bytes / (1024 ** 3)
    assert abs(ram_gb - expected_gb) < 1e-4, f"Expected {expected_gb:.4f}, got {ram_gb:.4f}"

    # 3. KV-Cache VRAM (Llama-3-8B GQA: 32 layers, 8 kv_heads, 128 head_dim)
    kv_gb = ex.compute_kv_cache_gb(
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        seq_len=4096,
        batch_size=64,
        bytes_per_elem=2,
    )
    expected_kv = (2 * 32 * 8 * 128 * 2 * 4096 * 64) / (1024 ** 3)
    assert abs(kv_gb - expected_kv) < 1e-4, f"Expected {expected_kv:.4f}, got {kv_gb:.4f}"

    # 4. GPU Fleet Sizing (500 req/s, 0.08s/req, 0.70 util -> ceil(40 / 0.7) = 58)
    gpus = ex.compute_gpus_needed(peak_qps=500.0, t_req_gpu_s=0.08, target_util=0.70)
    assert gpus == 58, f"Expected 58 GPUs, got {gpus}"

    try:
        ex.compute_gpus_needed(100.0, 0.05, target_util=0.0)
        raise AssertionError("Expected ValueError for target_util=0.0")
    except ValueError:
        pass

    print("ALL 16.01 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
