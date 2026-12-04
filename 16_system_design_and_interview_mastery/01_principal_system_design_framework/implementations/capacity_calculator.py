"""Capacity and GPU-fleet sizing calculator for ML system design.

Covers:
1. Peak QPS estimation from daily traffic.
2. Vector search RAM & shard sizing (HNSW + replication).
3. LLM VRAM sizing (Weights + GQA KV-Cache + Overhead) and GPU fleet count.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class VectorSearchSpec:
    num_vectors: int
    dim: int
    bytes_per_dim: int = 2          # 2 = FP16, 4 = FP32, 1 = INT8
    hnsw_overhead_factor: float = 1.35
    metadata_bytes_per_vec: int = 64
    replication_factor: int = 2
    ram_per_node_gb: float = 64.0
    peak_qps: float = 10_000.0
    qps_per_node: float = 1_500.0   # Single-node HNSW throughput at target P99


@dataclass(frozen=True)
class VectorSearchReport:
    raw_vectors_gb: float
    total_index_gb: float
    cluster_ram_with_replicas_gb: float
    nodes_for_ram: int
    nodes_for_qps: int
    final_nodes: int


@dataclass(frozen=True)
class LLMServingSpec:
    params_billions: float
    bytes_per_param: int = 2        # 2 = FP16/BF16, 1 = FP8/INT8
    num_layers: int = 32
    num_kv_heads: int = 8           # GQA heads (e.g., Llama-3-8B has 8 KV heads)
    head_dim: int = 128
    seq_len: int = 4096
    max_batch_size: int = 64
    gpu_vram_gb: float = 80.0       # e.g., H100 80GB
    activation_overhead_gb: float = 4.0
    peak_qps: float = 500.0
    t_req_gpu_s: float = 0.08       # Effective GPU-seconds per request under batching
    target_util: float = 0.70


@dataclass(frozen=True)
class LLMFleetReport:
    weights_gb: float
    kv_per_token_kb: float
    kv_cache_batch_gb: float
    vram_per_replica_gb: float
    gpus_per_replica: int
    gpus_for_throughput: int
    total_gpus_needed: int


def estimate_qps(daily_requests: int, peak_multiplier: float = 3.0) -> tuple[float, float]:
    """Return (avg_qps, peak_qps) from daily request volume."""
    if daily_requests < 0 or peak_multiplier < 1.0:
        raise ValueError("daily_requests must be >= 0 and peak_multiplier >= 1.0")
    avg_qps = daily_requests / 86_400.0
    peak_qps = avg_qps * peak_multiplier
    return avg_qps, peak_qps


def size_vector_search(spec: VectorSearchSpec) -> VectorSearchReport:
    """Compute RAM, replication, and node count for a vector search cluster."""
    gb = 1024 ** 3
    raw_bytes = spec.num_vectors * spec.dim * spec.bytes_per_dim
    index_bytes = raw_bytes * spec.hnsw_overhead_factor
    meta_bytes = spec.num_vectors * spec.metadata_bytes_per_vec

    raw_gb = raw_bytes / gb
    total_index_gb = (index_bytes + meta_bytes) / gb
    cluster_ram_gb = total_index_gb * spec.replication_factor

    nodes_for_ram = math.ceil(cluster_ram_gb / spec.ram_per_node_gb)
    nodes_for_qps = math.ceil(spec.peak_qps / spec.qps_per_node)
    # Must satisfy both memory capacity and QPS throughput
    final_nodes = max(nodes_for_ram, nodes_for_qps)

    return VectorSearchReport(
        raw_vectors_gb=round(raw_gb, 2),
        total_index_gb=round(total_index_gb, 2),
        cluster_ram_with_replicas_gb=round(cluster_ram_gb, 2),
        nodes_for_ram=nodes_for_ram,
        nodes_for_qps=nodes_for_qps,
        final_nodes=final_nodes,
    )


def size_llm_fleet(spec: LLMServingSpec) -> LLMFleetReport:
    """Compute VRAM per replica and total GPU fleet size for an LLM gateway."""
    if not (0.0 < spec.target_util <= 1.0):
        raise ValueError("target_util must be in (0, 1]")

    gb = 1024 ** 3
    weights_gb = (spec.params_billions * 1e9 * spec.bytes_per_param) / gb

    # KV-cache stores K and V (factor 2) per layer, per KV head, per head_dim
    kv_bytes_per_token = (
        2 * spec.num_layers * spec.num_kv_heads * spec.head_dim * spec.bytes_per_param
    )
    kv_per_token_kb = kv_bytes_per_token / 1024.0
    kv_cache_batch_gb = (kv_bytes_per_token * spec.seq_len * spec.max_batch_size) / gb

    vram_per_replica_gb = weights_gb + kv_cache_batch_gb + spec.activation_overhead_gb
    gpus_per_replica = math.ceil(vram_per_replica_gb / spec.gpu_vram_gb)

    # Core capacity formula: GPUs_needed = ceil((QPS * T_req_gpu_s) / target_util)
    gpus_for_throughput = math.ceil((spec.peak_qps * spec.t_req_gpu_s) / spec.target_util)

    # Round up to a whole multiple of gpus_per_replica
    replicas_needed = math.ceil(gpus_for_throughput / gpus_per_replica)
    total_gpus_needed = replicas_needed * gpus_per_replica

    return LLMFleetReport(
        weights_gb=round(weights_gb, 2),
        kv_per_token_kb=round(kv_per_token_kb, 2),
        kv_cache_batch_gb=round(kv_cache_batch_gb, 2),
        vram_per_replica_gb=round(vram_per_replica_gb, 2),
        gpus_per_replica=gpus_per_replica,
        gpus_for_throughput=gpus_for_throughput,
        total_gpus_needed=total_gpus_needed,
    )


def main() -> None:
    print("=== Scenario 1: 10,000 Peak QPS Vector Search (100M x 768d FP16) ===")
    vec_spec = VectorSearchSpec(num_vectors=100_000_000, dim=768, peak_qps=10_000.0)
    vec_report = size_vector_search(vec_spec)
    print(vec_report)

    print("\n=== Scenario 2: 500 Peak req/s 8B LLM Gateway (H100 80GB) ===")
    llm_spec = LLMServingSpec(params_billions=8.0, peak_qps=500.0, t_req_gpu_s=0.08)
    llm_report = size_llm_fleet(llm_spec)
    print(llm_report)


if __name__ == "__main__":
    main()
