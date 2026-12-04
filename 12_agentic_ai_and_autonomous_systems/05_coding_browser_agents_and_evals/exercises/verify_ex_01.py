"""Verification suite for Exercise 12.5.1."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_passk_benchmark import EvalScenario, TrialOutcome, compute_pass_metrics, run_benchmark


def test_compute_pass_metrics() -> None:
    data = {
        "S1": [TrialOutcome("S1", True, 100, False), TrialOutcome("S1", True, 100, False), TrialOutcome("S1", True, 100, False)],
        "S2": [TrialOutcome("S2", True, 200, True), TrialOutcome("S2", False, 200, True), TrialOutcome("S2", False, 200, False)],
        "S3": [TrialOutcome("S3", False, 300, False), TrialOutcome("S3", False, 300, False), TrialOutcome("S3", False, 300, False)],
    }
    m = compute_pass_metrics(data, k=3)
    # Pass@3: S1 and S2 succeeded at least once -> 2/3
    assert abs(m["pass_at_k"] - (2 / 3)) < 1e-6, f"Expected 2/3, got {m['pass_at_k']}"
    # Pass^3: only S1 succeeded all 3 times -> 1/3
    assert abs(m["pass_pow_k"] - (1 / 3)) < 1e-6, f"Expected 1/3, got {m['pass_pow_k']}"
    # completion_rate: 4 / 9
    assert abs(m["completion_rate"] - (4 / 9)) < 1e-6
    # avg_tokens: (300 + 600 + 900) / 9 = 200.0
    assert abs(m["avg_tokens"] - 200.0) < 1e-6
    print("[PASS] compute_pass_metrics")


def test_run_benchmark_15_scenarios() -> None:
    scenarios = [EvalScenario(f"S{i:02d}", base_prob=0.9, base_tokens=1000) for i in range(1, 16)]

    def mock_agent(sc: EvalScenario, inject_fault: bool, rng: random.Random) -> TrialOutcome:
        tokens = sc.base_tokens + (400 if inject_fault else 0)
        p = sc.base_prob * (0.85 if inject_fault else 1.0)
        return TrialOutcome(sc.scenario_id, rng.random() < p, tokens, inject_fault)

    res = run_benchmark(scenarios, mock_agent, k=3, fault_prob=0.2, seed=123)
    assert 0.0 <= res["pass_pow_k"] <= res["pass_at_k"] <= 1.0
    assert res["avg_tokens"] > 1000.0
    print(f"[PASS] run_benchmark (15 scenarios, Pass@3={res['pass_at_k']:.2f}, Pass^3={res['pass_pow_k']:.2f})")


if __name__ == "__main__":
    test_compute_pass_metrics()
    test_run_benchmark_15_scenarios()
    print("\nAll Exercise 12.5.1 checks passed!")
