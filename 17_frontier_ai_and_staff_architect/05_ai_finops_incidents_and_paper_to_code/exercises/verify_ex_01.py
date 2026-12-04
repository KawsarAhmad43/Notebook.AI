"""Verification suite for Exercise 17.05."""

from ex_01_finops_and_incidents import compute_cascade_cost_1m, compute_cost_per_1m, detect_incidents


def main():
    c = compute_cost_per_1m(3.60, 1000.0)
    assert abs(c - 1.0) < 1e-9, f"Expected $1.00/1M, got {c}"

    b = compute_cascade_cost_1m(0.20, 4.00, small_share=0.80, cache_hit_rate=0.50)
    # 0.50 * (0.80*0.20 + 0.20*4.00) = 0.50 * (0.16 + 0.80) = 0.48
    assert abs(b - 0.48) < 1e-9, f"Expected 0.48, got {b}"

    inc = detect_incidents("v1", "v2", [1.0, float("nan")], tokens_used=6000, token_budget=5000)
    assert inc == ["BUDGET_EXCEEDED", "EMBEDDING_MISMATCH", "FEATURE_NAN"]
    assert detect_incidents("v1", "v1", [1.0, 2.0], tokens_used=100, token_budget=5000) == []

    print("ALL CHECKS PASSED for Exercise 17.05!")


if __name__ == "__main__":
    main()
