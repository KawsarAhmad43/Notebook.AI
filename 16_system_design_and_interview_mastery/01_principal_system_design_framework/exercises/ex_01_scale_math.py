"""Exercise 16.1.1 — Back-of-the-Envelope Scale Math & GPU Fleet Sizing.

Complete the 4 functions below. Run `verify_ex_01.py` to test your answers.
"""

import math


def compute_peak_qps(daily_requests: int, peak_multiplier: float = 3.0) -> float:
    """Compute peak QPS from daily request count.

    Hint:
    1. Seconds in a day = 86_400.
    2. avg_qps = daily_requests / 86_400
    3. return avg_qps * peak_multiplier
    """
    # TODO: Implement peak QPS calculation
    raise NotImplementedError("Implement compute_peak_qps")


def compute_hnsw_ram_gb(
    num_vectors: int,
    dim: int,
    bytes_per_dim: int = 2,
    hnsw_overhead: float = 1.35,
    metadata_bytes_per_vec: int = 64,
    replication_factor: int = 2,
) -> float:
    """Compute total cluster RAM in GiB (1024**3) including HNSW graph + metadata + replicas.

    Hint:
    1. raw_bytes = num_vectors * dim * bytes_per_dim
    2. single_replica_bytes = raw_bytes * hnsw_overhead + num_vectors * metadata_bytes_per_vec
    3. total_bytes = single_replica_bytes * replication_factor
    4. return total_bytes / (1024 ** 3)
    """
    # TODO: Implement HNSW cluster RAM calculation
    raise NotImplementedError("Implement compute_hnsw_ram_gb")


def compute_kv_cache_gb(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    bytes_per_elem: int = 2,
) -> float:
    """Compute KV-cache VRAM in GiB (1024**3) for a concurrent batch.

    Hint:
    1. Remember factor of 2 for K and V tensors!
    2. kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    3. total_bytes = kv_bytes_per_token * seq_len * batch_size
    4. return total_bytes / (1024 ** 3)
    """
    # TODO: Implement KV-cache VRAM calculation
    raise NotImplementedError("Implement compute_kv_cache_gb")


def compute_gpus_needed(peak_qps: float, t_req_gpu_s: float, target_util: float = 0.70) -> int:
    """Compute required GPU count using GPUs_needed = ceil((QPS * T_req_gpu_s) / target_util).

    Hint:
    1. Validate 0 < target_util <= 1.0 (raise ValueError if invalid).
    2. Use math.ceil((peak_qps * t_req_gpu_s) / target_util).
    """
    # TODO: Implement GPU fleet sizing formula
    raise NotImplementedError("Implement compute_gpus_needed")


if __name__ == "__main__":
    print("Edit the TODOs above, then run verify_ex_01.py to check your work.")
