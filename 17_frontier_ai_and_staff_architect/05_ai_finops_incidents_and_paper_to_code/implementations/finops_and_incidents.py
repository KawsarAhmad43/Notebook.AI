"""AI FinOps Unit-Economics Calculator & Production Incident Forensics Simulator.

Pure Python stdlib (zero external dependencies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def cost_per_1m_tokens(gpu_hourly_usd: float, throughput_tok_s: float) -> float:
    return (gpu_hourly_usd / 3600.0) * (1_000_000.0 / throughput_tok_s)


def blended_cascade_cost(
    small_cost_1m: float,
    large_cost_1m: float,
    small_share: float,
    cache_hit_rate: float = 0.0,
) -> float:
    """Blended cost per 1M tokens with semantic cache + small-to-large cascade."""
    miss_share = 1.0 - cache_hit_rate
    return miss_share * (small_share * small_cost_1m + (1.0 - small_share) * large_cost_1m)


@dataclass
class VectorIndexGuard:
    index_model_version: str

    def assert_compatible(self, query_model_version: str) -> None:
        if query_model_version != self.index_model_version:
            raise RuntimeError(
                f"INCIDENT PREVENTED: Embedding mismatch! Index='{self.index_model_version}' "
                f"vs Query='{query_model_version}'. Re-index required."
            )


def check_feature_nan_storm(batch: list[list[float]], max_nan_ratio: float = 0.02) -> float:
    total = sum(len(row) for row in batch)
    nans = sum(1 for row in batch for v in row if math.isnan(v))
    ratio = nans / max(1, total)
    if ratio > max_nan_ratio:
        raise ValueError(f"CIRCUIT BREAKER: NaN ratio {ratio:.2%} exceeds limit {max_nan_ratio:.2%}")
    return ratio


class AgentBudgetGuard:
    def __init__(self, max_tokens: int, max_identical_calls: int = 2):
        self.max_tokens = max_tokens
        self.max_identical_calls = max_identical_calls
        self.used_tokens = 0
        self.call_counts: dict[str, int] = {}

    def record_step(self, tool_sig: str, step_tokens: int) -> None:
        self.used_tokens += step_tokens
        self.call_counts[tool_sig] = self.call_counts.get(tool_sig, 0) + 1
        if self.used_tokens > self.max_tokens:
            raise RuntimeError(f"BUDGET HALT: used {self.used_tokens} > max {self.max_tokens} tokens")
        if self.call_counts[tool_sig] > self.max_identical_calls:
            raise RuntimeError(f"LOOP HALT: tool '{tool_sig}' repeated > {self.max_identical_calls} times")


if __name__ == "__main__":
    self_hosted = cost_per_1m_tokens(gpu_hourly_usd=3.00, throughput_tok_s=1500.0)
    blended = blended_cascade_cost(small_cost_1m=0.15, large_cost_1m=3.00, small_share=0.80, cache_hit_rate=0.25)
    print(f"Self-hosted H100 ($3/hr @ 1500 tok/s): ${self_hosted:.3f} / 1M tokens")
    print(f"Cascade (80% small, 25% cache hit):     ${blended:.3f} / 1M tokens (vs $3.000 frontier)")

    # Test 3 incident guards
    guard = VectorIndexGuard("text-embed-v1")
    try:
        guard.assert_compatible("text-embed-v2")
    except RuntimeError as e:
        print("Caught Incident 1:", e)

    try:
        check_feature_nan_storm([[1.0, float("nan")], [float("nan"), 2.0]], max_nan_ratio=0.05)
    except ValueError as e:
        print("Caught Incident 2:", e)

    ab = AgentBudgetGuard(max_tokens=5000, max_identical_calls=2)
    try:
        for _ in range(3):
            ab.record_step("search('error 429')", 800)
    except RuntimeError as e:
        print("Caught Incident 3:", e)
