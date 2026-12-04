"""Exercise 16.2.1 — SLA Budget & Circuit-Breaker Fallback Router.

Complete the 3 functions below and run `verify_ex_01.py` to test your work.
"""


def evaluate_sla_budget(stage_p99_ms: dict[str, float], sla_p99_ms: float) -> tuple[float, bool]:
    """Return (total_p99_ms, meets_sla) for a sequential pipeline.

    Hint:
    1. Sum all stage latencies in `stage_p99_ms.values()`.
    2. Check `total <= sla_p99_ms`.
    """
    # TODO: Implement SLA budget evaluation
    raise NotImplementedError("Implement evaluate_sla_budget")


def execute_stage_with_fallback(
    observed_latency_ms: float,
    timeout_ms: float,
    fallback_latency_ms: float,
) -> tuple[float, bool]:
    """Simulate a single stage with a hard circuit-breaker timeout.

    Returns (effective_latency_ms, used_fallback).

    Hint:
    - If `observed_latency_ms <= timeout_ms`: return (observed_latency_ms, False)
    - Else: the caller waited `timeout_ms` before timing out and running fallback,
      so return (timeout_ms + fallback_latency_ms, True).
    """
    # TODO: Implement timeout + fallback logic
    raise NotImplementedError("Implement execute_stage_with_fallback")


def simulate_p99_with_fallback(
    stage_samples: list[dict[str, float]],
    timeouts_ms: dict[str, float],
    fallbacks_ms: dict[str, float],
) -> tuple[float, float]:
    """Given a list of per-request stage latencies, apply timeouts/fallbacks and
    return (p99_latency_ms, fallback_trigger_rate).

    Hint:
    1. For each request dict in `stage_samples`, sum the effective latency of each stage.
       If stage_name is in `timeouts_ms`, call `execute_stage_with_fallback`.
    2. Count how many requests triggered at least one fallback.
    3. Sort total latencies and pick index `int(0.99 * len(totals))` (clamped to `len(totals) - 1`).
    4. Return (p99_latency_ms, fallback_requests / len(stage_samples)).
    """
    # TODO: Implement end-to-end P99 simulation with fallbacks
    raise NotImplementedError("Implement simulate_p99_with_fallback")


if __name__ == "__main__":
    print("Edit the TODOs above, then run verify_ex_01.py to check your work.")
