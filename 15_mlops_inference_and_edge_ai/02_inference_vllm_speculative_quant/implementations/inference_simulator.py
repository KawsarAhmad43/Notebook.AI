"""
LLM Inference Systems Simulator (Pure Python).

Includes:
1. Roofline TTFT (Prefill) & TPOT (Decode) estimator.
2. PagedAttention virtual-to-physical KV-cache block allocator + prefix sharing.
3. Speculative Decoding rejection-sampling simulator (lossless verification).
4. Group-wise Affine INT8 / INT4 Quantization error & VRAM benchmark.
"""

import math
import random
from dataclasses import dataclass, field


@dataclass
class GPUSpec:
    name: str
    tflops_fp16: float
    hbm_bw_tbps: float
    vram_gb: float


H100_SXM = GPUSpec("H100 SXM", tflops_fp16=989.0, hbm_bw_tbps=3.35, vram_gb=80.0)
A100_80G = GPUSpec("A100 80GB", tflops_fp16=312.0, hbm_bw_tbps=2.0, vram_gb=80.0)


def roofline_ttft_tpot(
    params_billions: float,
    weight_bytes: float,
    prompt_len: int,
    batch_size: int,
    gpu: GPUSpec = H100_SXM,
) -> dict[str, float]:
    """
    Estimate Prefill TTFT (ms) and Decode TPOT (ms) using the Roofline model.
    FLOPs per token ~ 2 * P.
    """
    total_params = params_billions * 1e9
    total_weight_bytes = total_params * weight_bytes
    peak_flops = gpu.tflops_fp16 * 1e12
    peak_bw = gpu.hbm_bw_tbps * 1e12

    # Prefill: processes batch_size * prompt_len tokens in parallel
    prefill_tokens = batch_size * prompt_len
    prefill_flops = 2.0 * total_params * prefill_tokens
    prefill_time_s = max(prefill_flops / peak_flops, total_weight_bytes / peak_bw)

    # Decode: 1 token per request in the batch
    decode_flops = 2.0 * total_params * batch_size
    decode_ai = decode_flops / total_weight_bytes
    ridge_point = peak_flops / peak_bw
    decode_time_s = max(decode_flops / peak_flops, total_weight_bytes / peak_bw)

    return {
        "ttft_ms": round(prefill_time_s * 1000.0, 2),
        "tpot_ms": round(decode_time_s * 1000.0, 2),
        "decode_tok_per_s": round(batch_size / decode_time_s, 1),
        "decode_arithmetic_intensity": round(decode_ai, 2),
        "ridge_point": round(ridge_point, 1),
        "decode_bound": "bandwidth" if decode_ai < ridge_point else "compute",
    }


@dataclass
class PagedKVCache:
    """Simulates vLLM-style PagedAttention block table & Copy-on-Write prefix sharing."""
    num_physical_blocks: int
    block_size: int = 16
    free_blocks: list[int] = field(init=False)
    ref_counts: dict[int, int] = field(init=False)
    block_tables: dict[str, list[int]] = field(default_factory=dict)
    seq_lengths: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.free_blocks = list(range(self.num_physical_blocks - 1, -1, -1))
        self.ref_counts = {i: 0 for i in range(self.num_physical_blocks)}

    def _alloc_block(self) -> int:
        if not self.free_blocks:
            raise MemoryError("KV-Cache OOM: no free physical blocks remaining.")
        blk = self.free_blocks.pop()
        self.ref_counts[blk] = 1
        return blk

    def allocate_sequence(self, seq_id: str, num_tokens: int) -> None:
        num_blocks = math.ceil(num_tokens / self.block_size)
        if num_blocks > len(self.free_blocks):
            raise MemoryError("KV-Cache OOM during sequence allocation.")
        self.block_tables[seq_id] = [self._alloc_block() for _ in range(num_blocks)]
        self.seq_lengths[seq_id] = num_tokens

    def share_prefix(self, src_seq_id: str, new_seq_id: str, prefix_tokens: int) -> None:
        """Share full prefix blocks via reference counting (Copy-on-Write)."""
        full_blocks = prefix_tokens // self.block_size
        shared = self.block_tables[src_seq_id][:full_blocks]
        for blk in shared:
            self.ref_counts[blk] += 1
        self.block_tables[new_seq_id] = list(shared)
        self.seq_lengths[new_seq_id] = full_blocks * self.block_size
        rem = prefix_tokens - self.seq_lengths[new_seq_id]
        for _ in range(rem):
            self.append_token(new_seq_id)

    def append_token(self, seq_id: str) -> None:
        cur_len = self.seq_lengths[seq_id]
        if cur_len % self.block_size == 0:
            self.block_tables[seq_id].append(self._alloc_block())
        else:
            # Copy-on-Write if the last block is shared
            last_blk = self.block_tables[seq_id][-1]
            if self.ref_counts[last_blk] > 1:
                self.ref_counts[last_blk] -= 1
                self.block_tables[seq_id][-1] = self._alloc_block()
        self.seq_lengths[seq_id] += 1

    def free_sequence(self, seq_id: str) -> None:
        for blk in self.block_tables.pop(seq_id, []):
            self.ref_counts[blk] -= 1
            if self.ref_counts[blk] == 0:
                self.free_blocks.append(blk)
        self.seq_lengths.pop(seq_id, None)

    def utilization_stats(self) -> dict[str, float]:
        used_blocks = self.num_physical_blocks - len(self.free_blocks)
        total_logical_tokens = sum(self.seq_lengths.values())
        physical_capacity_used = used_blocks * self.block_size
        wasted_tokens = sum(
            (len(blks) * self.block_size) - self.seq_lengths[sid]
            for sid, blks in self.block_tables.items()
        )
        return {
            "used_blocks": used_blocks,
            "free_blocks": len(self.free_blocks),
            "logical_tokens": total_logical_tokens,
            "physical_slots_used": physical_capacity_used,
            "internal_frag_tokens": wasted_tokens,
        }


def _sample_categorical(probs: list[float], rng: random.Random) -> int:
    r = rng.random()
    cum = 0.0
    for idx, p in enumerate(probs):
        cum += p
        if r <= cum:
            return idx
    return len(probs) - 1


def simulate_speculative_decoding(
    vocab_size: int = 8,
    gamma: int = 4,
    cost_ratio_c: float = 0.05,
    trials: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Simulate Speculative Decoding with rejection sampling and verify that
    the accepted distribution matches the target distribution.
    """
    rng = random.Random(seed)
    # Construct a target distribution p and a reasonably aligned draft distribution q
    raw_p = [math.exp(-0.5 * i) for i in range(vocab_size)]
    p = [x / sum(raw_p) for x in raw_p]
    raw_q = [x * (0.85 + 0.3 * rng.random()) for x in p]
    q = [x / sum(raw_q) for x in raw_q]

    accepted_counts = []
    first_token_hist = [0] * vocab_size

    for _ in range(trials):
        accepted = 0
        for step in range(gamma):
            draft_tok = _sample_categorical(q, rng)
            u = rng.random()
            if u < min(1.0, p[draft_tok] / q[draft_tok]):
                accepted += 1
                if step == 0:
                    first_token_hist[draft_tok] += 1
            else:
                # Residual resampling: norm(max(0, p - q))
                res = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
                s = sum(res)
                res_probs = [r / s for r in res] if s > 0 else p
                tok = _sample_categorical(res_probs, rng)
                if step == 0:
                    first_token_hist[tok] += 1
                break
        else:
            # All gamma accepted -> sample bonus token from p
            _ = _sample_categorical(p, rng)
        accepted_counts.append(accepted)

    avg_accepted = sum(accepted_counts) / len(accepted_counts)
    theoretical_speedup = (1.0 + avg_accepted) / (1.0 + cost_ratio_c * gamma)
    empirical_p0 = [c / trials for c in first_token_hist]
    tv_distance = 0.5 * sum(abs(a - b) for a, b in zip(empirical_p0, p))

    return {
        "avg_accepted": round(avg_accepted, 3),
        "expected_tokens_per_target_pass": round(1.0 + avg_accepted, 3),
        "speedup": round(theoretical_speedup, 2),
        "tv_distance_from_target": round(tv_distance, 4),
    }


def quantize_group_affine(weights: list[float], bits: int = 4, group_size: int = 32) -> tuple[list[float], float]:
    """Quantize and dequantize weights using affine group quantization; return (dequant, mse)."""
    qmax = (1 << bits) - 1
    dequant = []
    for i in range(0, len(weights), group_size):
        grp = weights[i : i + group_size]
        w_min, w_max = min(grp), max(grp)
        scale = (w_max - w_min) / qmax if w_max > w_min else 1e-8
        zp = round(-w_min / scale)
        for w in grp:
            q = max(0, min(qmax, round(w / scale) + zp))
            dequant.append(scale * (q - zp))
    mse = sum((a - b) ** 2 for a, b in zip(weights, dequant)) / len(weights)
    return dequant, mse


def main() -> None:
    print("=== 1. Roofline: 70B Model on H100 SXM (80 GB, 3.35 TB/s, 989 TFLOPs) ===")
    for label, w_bytes, bs in [
        ("70B FP16 (batch=1)", 2.0, 1),
        ("70B W4A16 (batch=1)", 0.5, 1),
        ("70B FP16 (batch=64)", 2.0, 64),
        ("70B FP8  (batch=64)", 1.0, 64),
    ]:
        r = roofline_ttft_tpot(70.0, w_bytes, prompt_len=512, batch_size=bs, gpu=H100_SXM)
        print(
            f"  {label:<22} | TTFT={r['ttft_ms']:>7.1f} ms | TPOT={r['tpot_ms']:>6.2f} ms "
            f"| {r['decode_tok_per_s']:>6.1f} tok/s | Bound={r['decode_bound']}"
        )

    print("\n=== 2. PagedAttention + Prefix Sharing Simulation ===")
    cache = PagedKVCache(num_physical_blocks=64, block_size=16)
    cache.allocate_sequence("req_0", 40)   # 3 blocks (32 shared + 8 tail)
    cache.share_prefix("req_0", "req_1", 32)  # Shares 2 full blocks
    cache.append_token("req_1")
    print("  Stats:", cache.utilization_stats())

    print("\n=== 3. Speculative Decoding (gamma=4, c=0.05) ===")
    print(" ", simulate_speculative_decoding(gamma=4, cost_ratio_c=0.05))

    print("\n=== 4. Group Affine Quantization Error (1024 Gaussian weights) ===")
    rng = random.Random(7)
    w = [rng.gauss(0.0, 0.02) for _ in range(1024)]
    for bits in (8, 4):
        _, mse = quantize_group_affine(w, bits=bits, group_size=32)
        print(f"  INT{bits} (group=32): MSE={mse:.2e}")


if __name__ == "__main__":
    main()
