"""
Production Serving, Caching, Cascade Routing & Drift Ops Engine (Pure Python).

Includes:
1. LatencyTracker (P50, P95, P99 percentiles).
2. SemanticCache (cosine similarity lookup).
3. CascadeRouter (Small-to-Large model routing with cost accounting).
4. Data Drift Detectors: PSI (Population Stability Index) & Two-Sample KS Statistic.
"""

import math
import random
from dataclasses import dataclass, field


class LatencyTracker:
    def __init__(self) -> None:
        self.samples_ms: list[float] = []

    def record(self, latency_ms: float) -> None:
        self.samples_ms.append(latency_ms)

    def percentile(self, p: float) -> float:
        if not self.samples_ms:
            return 0.0
        s = sorted(self.samples_ms)
        idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
        return round(s[idx], 2)

    def summary(self) -> dict[str, float]:
        return {
            "count": len(self.samples_ms),
            "p50_ms": self.percentile(50),
            "p95_ms": self.percentile(95),
            "p99_ms": self.percentile(99),
        }


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class SemanticCache:
    similarity_threshold: float = 0.92
    entries: list[tuple[list[float], str]] = field(default_factory=list)
    hits: int = 0
    misses: int = 0

    def lookup(self, query_emb: list[float]) -> str | None:
        best_sim = -1.0
        best_resp = None
        for emb, resp in self.entries:
            sim = cosine_similarity(query_emb, emb)
            if sim > best_sim:
                best_sim = sim
                best_resp = resp
        if best_sim >= self.similarity_threshold:
            self.hits += 1
            return best_resp
        self.misses += 1
        return None

    def insert(self, query_emb: list[float], response: str) -> None:
        self.entries.append((query_emb, response))


@dataclass
class CascadeRouter:
    confidence_threshold: float = 0.85
    small_cost: float = 1.0
    large_cost: float = 10.0
    small_calls: int = 0
    large_calls: int = 0

    def route(self, small_confidence: float) -> str:
        """Route to 'small' if confident; otherwise escalate to 'large' (after paying small)."""
        self.small_calls += 1
        if small_confidence >= self.confidence_threshold:
            return "small"
        self.large_calls += 1
        return "large"

    def cost_savings_vs_all_large(self) -> float:
        total_requests = self.small_calls
        if total_requests == 0:
            return 0.0
        actual_cost = self.small_calls * self.small_cost + self.large_calls * self.large_cost
        baseline_cost = total_requests * self.large_cost
        return round((baseline_cost - actual_cost) / baseline_cost, 4)


def compute_psi(expected: list[float], actual: list[float], num_bins: int = 10, eps: float = 1e-4) -> float:
    """
    Compute Population Stability Index (PSI) using quantile bins from `expected`.
    PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
    """
    s_exp = sorted(expected)
    n_exp = len(s_exp)
    edges = [s_exp[min(n_exp - 1, int(i * n_exp / num_bins))] for i in range(num_bins)]
    edges[0] = float("-inf")
    edges.append(float("inf"))

    def bin_probs(data: list[float]) -> list[float]:
        counts = [0] * num_bins
        for v in data:
            for b in range(num_bins):
                if edges[b] <= v < edges[b + 1]:
                    counts[b] += 1
                    break
        total = len(data)
        return [max(c / total, eps) for c in counts]

    p_exp = bin_probs(expected)
    p_act = bin_probs(actual)
    psi = sum((a - e) * math.log(a / e) for e, a in zip(p_exp, p_act))
    return round(psi, 4)


def ks_statistic(sample_a: list[float], sample_b: list[float]) -> float:
    """Compute the two-sample Kolmogorov-Smirnov statistic D = max |F_a(x) - F_b(x)|."""
    sa = sorted(sample_a)
    sb = sorted(sample_b)
    na, nb = len(sa), len(sb)
    ia = ib = 0
    max_d = 0.0
    while ia < na and ib < nb:
        if sa[ia] <= sb[ib]:
            ia += 1
        else:
            ib += 1
        max_d = max(max_d, abs(ia / na - ib / nb))
    return round(max_d, 4)


def main() -> None:
    print("=== 1. Latency Percentiles (Mean vs P99) ===")
    tracker = LatencyTracker()
    for i in range(99):
        tracker.record(30.0 + (i % 10))
    tracker.record(2400.0)
    print(" ", tracker.summary())

    print("\n=== 2. Semantic Cache & Cascade Routing ===")
    cache = SemanticCache(similarity_threshold=0.92)
    cache.insert([1.0, 0.0, 0.0], "Cached password reset instructions.")
    print("  Cache hit :", cache.lookup([0.99, 0.1, 0.0]))
    print("  Cache miss:", cache.lookup([0.0, 1.0, 0.0]))

    router = CascadeRouter(confidence_threshold=0.85)
    rng = random.Random(42)
    for _ in range(100):
        router.route(rng.uniform(0.5, 1.0))
    print(f"  Cascade cost savings vs 100% 70B: {router.cost_savings_vs_all_large() * 100:.1f}%")

    print("\n=== 3. Data Drift (PSI & KS-Test) ===")
    baseline = [rng.gauss(0.0, 1.0) for _ in range(1000)]
    stable = [rng.gauss(0.0, 1.0) for _ in range(1000)]
    shifted = [rng.gauss(1.2, 1.3) for _ in range(1000)]
    print(f"  Stable  -> PSI={compute_psi(baseline, stable):.4f}, KS={ks_statistic(baseline, stable):.4f}")
    print(f"  Shifted -> PSI={compute_psi(baseline, shifted):.4f}, KS={ks_statistic(baseline, shifted):.4f}")


if __name__ == "__main__":
    main()
