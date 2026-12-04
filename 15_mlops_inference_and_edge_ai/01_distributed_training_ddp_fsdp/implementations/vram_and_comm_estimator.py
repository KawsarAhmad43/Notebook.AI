"""
Distributed Training VRAM, Communication & Pipeline Bubble Estimator (Pure Python).

Models exact static per-GPU memory (weights, gradients, optimizer states) for:
- DDP
- ZeRO-1 (sharded optimizer)
- ZeRO-2 (sharded optimizer + gradients)
- ZeRO-3 / FSDP (sharded optimizer + gradients + weights)
- 3D Parallelism (DP x TP x PP)

Also models Ring-AllReduce time over NVLink vs InfiniBand vs Ethernet.
"""

from dataclasses import dataclass
from typing import Literal

Strategy = Literal["ddp", "zero1", "zero2", "zero3"]

BYTES_PER_GB = 1024 ** 3


@dataclass
class ClusterSpec:
    num_gpus: int
    gpu_vram_gb: float = 80.0
    intra_node_bw_gbps: float = 900.0   # NVLink 4.0 unidirectional ~450, bidir ~900 GB/s
    inter_node_bw_gbps: float = 50.0    # 400 Gbps InfiniBand = 50 GB/s


@dataclass
class TrainingConfig:
    params_billions: float
    strategy: Strategy = "zero3"
    dp_size: int = 8
    tp_size: int = 1
    pp_size: int = 1
    micro_batches: int = 16
    precision_bytes: int = 2            # 2 for BF16/FP16, 4 for FP32
    use_adamw: bool = True
    activation_gb_per_gpu: float = 8.0  # Approximate activation + workspace overhead


@dataclass
class MemoryAndCommReport:
    weights_gb: float
    grads_gb: float
    optimizer_gb: float
    activations_gb: float
    total_vram_gb: float
    fits_in_vram: bool
    comm_volume_gb_per_step: float
    pipeline_bubble_fraction: float


def estimate_memory_and_comm(cfg: TrainingConfig, cluster: ClusterSpec) -> MemoryAndCommReport:
    """Compute exact per-GPU static VRAM, comm volume, and pipeline bubble."""
    if cfg.dp_size * cfg.tp_size * cfg.pp_size != cluster.num_gpus:
        raise ValueError(
            f"dp*tp*pp ({cfg.dp_size}*{cfg.tp_size}*{cfg.pp_size}) "
            f"must equal cluster.num_gpus ({cluster.num_gpus})"
        )

    total_params = cfg.params_billions * 1e9
    # Model parallelism (TP * PP) splits the base model parameters before DP/ZeRO
    local_params = total_params / (cfg.tp_size * cfg.pp_size)

    # Bytes per parameter in mixed-precision AdamW:
    # BF16 weights (2B) + BF16 grads (2B) + FP32 master (4B) + m (4B) + v (4B) = 16B
    w_bytes = cfg.precision_bytes
    g_bytes = cfg.precision_bytes
    opt_bytes = (12 if cfg.precision_bytes == 2 else 8) if cfg.use_adamw else 0

    dp = cfg.dp_size
    if cfg.strategy == "ddp":
        w_shard, g_shard, opt_shard = 1, 1, 1
        comm_factor = 2.0 * (dp - 1) / dp if dp > 1 else 0.0
    elif cfg.strategy == "zero1":
        w_shard, g_shard, opt_shard = 1, 1, dp
        comm_factor = 2.0 * (dp - 1) / dp if dp > 1 else 0.0
    elif cfg.strategy == "zero2":
        w_shard, g_shard, opt_shard = 1, dp, dp
        comm_factor = 2.0 * (dp - 1) / dp if dp > 1 else 0.0
    elif cfg.strategy == "zero3":
        w_shard, g_shard, opt_shard = dp, dp, dp
        # Fwd AllGather (1x) + Bwd AllGather (1x) + ReduceScatter Grads (1x) = 3x
        comm_factor = 3.0 * (dp - 1) / dp if dp > 1 else 0.0
    else:
        raise ValueError(f"Unknown strategy: {cfg.strategy}")

    weights_gb = (local_params * w_bytes / w_shard) / BYTES_PER_GB
    grads_gb = (local_params * g_bytes / g_shard) / BYTES_PER_GB
    optimizer_gb = (local_params * opt_bytes / opt_shard) / BYTES_PER_GB
    total_vram_gb = weights_gb + grads_gb + optimizer_gb + cfg.activation_gb_per_gpu

    # DP communication volume per GPU per step (on local_params in precision_bytes)
    model_bytes_local = local_params * cfg.precision_bytes
    comm_volume_gb = (comm_factor * model_bytes_local) / BYTES_PER_GB

    # 1F1B Pipeline bubble fraction: (PP - 1) / (m + PP - 1)
    pp = cfg.pp_size
    m = cfg.micro_batches
    bubble = (pp - 1) / (m + pp - 1) if pp > 1 else 0.0

    return MemoryAndCommReport(
        weights_gb=round(weights_gb, 2),
        grads_gb=round(grads_gb, 2),
        optimizer_gb=round(optimizer_gb, 2),
        activations_gb=round(cfg.activation_gb_per_gpu, 2),
        total_vram_gb=round(total_vram_gb, 2),
        fits_in_vram=total_vram_gb <= cluster.gpu_vram_gb,
        comm_volume_gb_per_step=round(comm_volume_gb, 2),
        pipeline_bubble_fraction=round(bubble, 4),
    )


def simulate_ring_allreduce_ms(
    tensor_bytes: float,
    num_gpus: int,
    bandwidth_gbps: float,
    latency_us_per_hop: float = 5.0,
) -> float:
    """
    Estimate Ring-AllReduce time in milliseconds.
    Ring-AllReduce sends 2 * (N - 1) / N * tensor_bytes across 2 * (N - 1) hops.
    """
    if num_gpus <= 1:
        return 0.0
    bytes_transferred = 2.0 * (num_gpus - 1) / num_gpus * tensor_bytes
    bw_bytes_per_sec = bandwidth_gbps * 1e9
    transfer_ms = (bytes_transferred / bw_bytes_per_sec) * 1000.0
    hop_ms = (2 * (num_gpus - 1) * latency_us_per_hop) / 1000.0
    return round(transfer_ms + hop_ms, 3)


def main() -> None:
    print("=== Distributed Training VRAM & Comm Comparison (80 GB H100s) ===\n")
    scenarios = [
        ("7B DDP (8 GPUs)", ClusterSpec(8), TrainingConfig(7.0, "ddp", dp_size=8)),
        ("7B ZeRO-1 (8 GPUs)", ClusterSpec(8), TrainingConfig(7.0, "zero1", dp_size=8)),
        ("7B ZeRO-2 (8 GPUs)", ClusterSpec(8), TrainingConfig(7.0, "zero2", dp_size=8)),
        ("7B ZeRO-3 (8 GPUs)", ClusterSpec(8), TrainingConfig(7.0, "zero3", dp_size=8)),
        ("70B DDP (64 GPUs)", ClusterSpec(64), TrainingConfig(70.0, "ddp", dp_size=64)),
        ("70B ZeRO-2 (64 GPUs)", ClusterSpec(64), TrainingConfig(70.0, "zero2", dp_size=64)),
        ("70B ZeRO-3 (64 GPUs)", ClusterSpec(64), TrainingConfig(70.0, "zero3", dp_size=64)),
        (
            "70B 3D: TP=8, PP=4, DP=2 (ZeRO-1, 64 GPUs)",
            ClusterSpec(64),
            TrainingConfig(70.0, "zero1", dp_size=2, tp_size=8, pp_size=4, micro_batches=32),
        ),
    ]

    header = f"{'Scenario':<42} {'W(GB)':>6} {'G(GB)':>6} {'Opt(GB)':>8} {'Tot(GB)':>8} {'Fits?':>6} {'Comm(GB)':>9} {'Bubble':>7}"
    print(header)
    print("-" * len(header))
    for name, cluster, cfg in scenarios:
        r = estimate_memory_and_comm(cfg, cluster)
        fits_str = "YES" if r.fits_in_vram else "OOM"
        print(
            f"{name:<42} {r.weights_gb:>6.1f} {r.grads_gb:>6.1f} {r.optimizer_gb:>8.1f} "
            f"{r.total_vram_gb:>8.1f} {fits_str:>6} {r.comm_volume_gb_per_step:>9.1f} "
            f"{r.pipeline_bubble_fraction * 100:>6.1f}%"
        )

    print("\n=== Ring-AllReduce Latency for 14 GB (7B BF16 Grads) across 8 GPUs ===")
    grads_bytes = 7e9 * 2
    for link_name, bw in [("NVLink (900 GB/s)", 900.0), ("InfiniBand (50 GB/s)", 50.0), ("100GbE (12.5 GB/s)", 12.5)]:
        ms = simulate_ring_allreduce_ms(grads_bytes, num_gpus=8, bandwidth_gbps=bw)
        print(f"  {link_name:<22}: {ms:>8.2f} ms")


if __name__ == "__main__":
    main()
