"""Monte Carlo SLA, Fallback, and Cost Simulator for the 10 Production Blueprints."""

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class StageSpec:
    name: str
    p50_ms: float
    p99_ms: float
    timeout_ms: float | None = None
    fallback_ms: float | None = None


@dataclass(frozen=True)
class BlueprintSpec:
    name: str
    sla_p99_ms: float
    cost_per_1m_req_usd: float
    stages: tuple[StageSpec, ...]


TEN_BLUEPRINTS: tuple[BlueprintSpec, ...] = (
    BlueprintSpec(
        name="1. Real-Time Payment Fraud",
        sla_p99_ms=50.0,
        cost_per_1m_req_usd=18.0,
        stages=(
            StageSpec("Redis Feature Fetch", 4.0, 9.0),
            StageSpec("Inductive GNN", 14.0, 38.0, timeout_ms=22.0, fallback_ms=2.0),
            StageSpec("LightGBM Ensemble", 6.0, 12.0),
            StageSpec("Policy Guardrails", 1.5, 3.0),
        ),
    ),
    BlueprintSpec(
        name="2. Feed RecSys",
        sla_p99_ms=100.0,
        cost_per_1m_req_usd=45.0,
        stages=(
            StageSpec("Two-Tower ANN", 12.0, 24.0),
            StageSpec("Light Ranker", 10.0, 20.0),
            StageSpec("DLRM Heavy Ranker", 22.0, 58.0, timeout_ms=35.0, fallback_ms=4.0),
            StageSpec("Diversity Re-ranker", 5.0, 10.0),
        ),
    ),
    BlueprintSpec(
        name="3. Search & Ads CTR",
        sla_p99_ms=80.0,
        cost_per_1m_req_usd=35.0,
        stages=(
            StageSpec("Query Understanding", 3.0, 6.0),
            StageSpec("Hybrid BM25+Dense", 12.0, 22.0),
            StageSpec("DeepFM CTR + Calib", 18.0, 55.0, timeout_ms=32.0, fallback_ms=5.0),
            StageSpec("GSP Auction", 3.0, 6.0),
        ),
    ),
    BlueprintSpec(
        name="4. Enterprise Agentic RAG",
        sla_p99_ms=2500.0,
        cost_per_1m_req_usd=1200.0,
        stages=(
            StageSpec("ACL + Hybrid RRF", 45.0, 95.0),
            StageSpec("Cross-Encoder Rerank", 80.0, 180.0),
            StageSpec("LLM Synthesis", 1100.0, 2600.0, timeout_ms=1900.0, fallback_ms=40.0),
            StageSpec("PII/Ground Guardrail", 50.0, 110.0),
        ),
    ),
    BlueprintSpec(
        name="5. High-Throughput LLM Gateway",
        sla_p99_ms=400.0,  # TTFT SLA
        cost_per_1m_req_usd=450.0,
        stages=(
            StageSpec("Semantic Cache", 6.0, 14.0),
            StageSpec("Complexity Router", 5.0, 12.0),
            StageSpec("vLLM TTFT", 160.0, 420.0, timeout_ms=300.0, fallback_ms=65.0),
        ),
    ),
    BlueprintSpec(
        name="6. Diffusion Platform",
        sla_p99_ms=4000.0,
        cost_per_1m_req_usd=3500.0,
        stages=(
            StageSpec("Prompt Safety", 10.0, 20.0),
            StageSpec("LoRA Hot-Swap + DiT", 2100.0, 4200.0, timeout_ms=3400.0, fallback_ms=300.0),
            StageSpec("VAE + NSFW Check", 180.0, 320.0),
        ),
    ),
    BlueprintSpec(
        name="7. Full-Duplex Voice Agent",
        sla_p99_ms=500.0,  # TTFA SLA
        cost_per_1m_req_usd=900.0,
        stages=(
            StageSpec("Streaming VAD", 8.0, 15.0),
            StageSpec("Streaming ASR", 90.0, 150.0),
            StageSpec("Streaming LLM TTFT", 140.0, 320.0, timeout_ms=220.0, fallback_ms=30.0),
            StageSpec("Streaming TTS", 80.0, 130.0),
        ),
    ),
    BlueprintSpec(
        name="8. Edge Perception (30 FPS)",
        sla_p99_ms=33.0,
        cost_per_1m_req_usd=0.0,  # On-device edge compute
        stages=(
            StageSpec("Sensor Sync", 1.5, 3.0),
            StageSpec("TensorRT INT8", 12.0, 24.0, timeout_ms=20.0, fallback_ms=4.0),
            StageSpec("ByteTrack + Safety", 3.5, 6.0),
        ),
    ),
    BlueprintSpec(
        name="9. Dynamic Pricing Engine",
        sla_p99_ms=100.0,
        cost_per_1m_req_usd=22.0,
        stages=(
            StageSpec("Context Fetch", 6.0, 14.0),
            StageSpec("Causal Uplift + TS", 18.0, 75.0, timeout_ms=45.0, fallback_ms=3.0),
            StageSpec("Price Guardrails", 2.0, 4.0),
        ),
    ),
    BlueprintSpec(
        name="10. Autonomous Coding Agent",
        sla_p99_ms=60000.0,
        cost_per_1m_req_usd=25000.0,
        stages=(
            StageSpec("Repo Graph Lookup", 400.0, 1200.0),
            StageSpec("Planner + Patch LLM", 12000.0, 42000.0, timeout_ms=35000.0, fallback_ms=500.0),
            StageSpec("Sandbox Pytest", 8000.0, 22000.0),
        ),
    ),
)


def _sample_lognormal(p50: float, p99: float, rng: random.Random) -> float:
    """Sample latency from a log-normal distribution calibrated to (p50, p99)."""
    mu = math.log(max(p50, 1e-6))
    # z_0.99 ≈ 2.3263
    sigma = max((math.log(max(p99, p50 + 1e-6)) - mu) / 2.3263, 0.01)
    return math.exp(rng.gauss(mu, sigma))


def simulate_blueprint(
    bp: BlueprintSpec, n_requests: int = 2000, use_fallbacks: bool = True, seed: int = 42
) -> dict[str, float | bool]:
    rng = random.Random(seed)
    latencies: list[float] = []
    fallback_count = 0

    for _ in range(n_requests):
        total = 0.0
        for stage in bp.stages:
            lat = _sample_lognormal(stage.p50_ms, stage.p99_ms, rng)
            if use_fallbacks and stage.timeout_ms is not None and lat > stage.timeout_ms:
                lat = stage.timeout_ms + (stage.fallback_ms or 0.0)
                fallback_count += 1
            total += lat
        latencies.append(total)

    latencies.sort()
    p50 = latencies[int(0.50 * n_requests)]
    p99 = latencies[int(0.99 * n_requests)]
    return {
        "p50_ms": round(p50, 2),
        "p99_ms": round(p99, 2),
        "sla_ok": p99 <= bp.sla_p99_ms,
        "fallback_rate_pct": round(100.0 * fallback_count / n_requests, 2),
    }


def main() -> None:
    print(f"{'Blueprint':<34} {'SLA':>8} {'No-FB P99':>11} {'FB P99':>10} {'FB%':>7} {'Pass?':>6}")
    print("-" * 82)
    for bp in TEN_BLUEPRINTS:
        no_fb = simulate_blueprint(bp, use_fallbacks=False)
        with_fb = simulate_blueprint(bp, use_fallbacks=True)
        status = "PASS" if with_fb["sla_ok"] else "FAIL"
        print(
            f"{bp.name:<34} {bp.sla_p99_ms:>7.0f}m "
            f"{no_fb['p99_ms']:>9.1f}m {with_fb['p99_ms']:>9.1f}m "
            f"{with_fb['fallback_rate_pct']:>6.2f}% {status:>6}"
        )


if __name__ == "__main__":
    main()
