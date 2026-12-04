"""Verification script for Exercise 16.2.1 (SLA Budget & Fallback Router)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_blueprint_router as ex


def run_tests() -> None:
    # 1. SLA Budget check
    total, ok = ex.evaluate_sla_budget({"redis": 8.0, "gnn": 38.0, "lgbm": 12.0}, 50.0)
    assert abs(total - 58.0) < 1e-6 and ok is False, f"Expected (58.0, False), got {(total, ok)}"

    total2, ok2 = ex.evaluate_sla_budget({"redis": 8.0, "gnn": 22.0, "lgbm": 12.0}, 50.0)
    assert abs(total2 - 42.0) < 1e-6 and ok2 is True, f"Expected (42.0, True), got {(total2, ok2)}"

    # 2. Single stage fallback
    lat1, fb1 = ex.execute_stage_with_fallback(15.0, timeout_ms=22.0, fallback_latency_ms=2.0)
    assert abs(lat1 - 15.0) < 1e-6 and fb1 is False

    lat2, fb2 = ex.execute_stage_with_fallback(38.0, timeout_ms=22.0, fallback_latency_ms=2.0)
    assert abs(lat2 - 24.0) < 1e-6 and fb2 is True

    # 3. End-to-end P99 simulation with tail spikes
    rng = random.Random(7)
    samples = []
    for i in range(200):
        # 5% of requests have a massive GNN spike (60ms)
        gnn = 60.0 if i % 20 == 0 else rng.uniform(8.0, 18.0)
        samples.append({"redis": 5.0, "gnn": gnn, "lgbm": 8.0})

    p99, fb_rate = ex.simulate_p99_with_fallback(
        samples,
        timeouts_ms={"gnn": 22.0},
        fallbacks_ms={"gnn": 2.0},
    )
    assert p99 <= 40.0, f"Expected P99 <= 40ms with fallback, got {p99}"
    assert abs(fb_rate - 0.05) < 1e-6, f"Expected 0.05 fallback rate, got {fb_rate}"

    print("ALL 16.02 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
