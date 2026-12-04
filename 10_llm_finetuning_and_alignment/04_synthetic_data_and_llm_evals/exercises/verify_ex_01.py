"""
Verification Suite for Exercise 10.4.1: Automated Eval Harness & Position-Swap Bias
Run: python exercises/verify_ex_01.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exercises.ex_01_eval_harness import evaluate_model_pair, verdict_to_score  # noqa: E402


def test_verdict_mapping() -> None:
    assert verdict_to_score("A") == 1.0
    assert verdict_to_score("b") == 0.0
    assert verdict_to_score(" tie ") == 0.5
    print("[PASS] test_verdict_mapping")


def test_position_bias_neutralized() -> None:
    samples = [
        {"prompt": "p1", "finetuned": "resp1", "base": "resp2"},
        {"prompt": "p2", "finetuned": "resp3", "base": "resp4"},
    ]
    # Broken judge that ALWAYS prefers slot A!
    slot_a_biased_judge = lambda _p, _a, _b: "A"
    metrics = evaluate_model_pair(samples, slot_a_biased_judge)

    assert abs(metrics["finetuned_win_rate"] - 0.5) < 1e-6, (
        f"Expected 0.50 debiased win rate under pure slot-A bias, got {metrics['finetuned_win_rate']}"
    )
    assert abs(metrics["consistency_rate"] - 0.0) < 1e-6, (
        f"Expected 0.0 consistency under pure slot-A bias, got {metrics['consistency_rate']}"
    )
    print("[PASS] test_position_bias_neutralized")


def test_schema_and_consistent_judge() -> None:
    samples = [
        {
            "prompt": "Extract user",
            "finetuned": '{"name": "Alice", "age": 30}',
            "base": 'Sure! {"name": "Alice", "age": "30"}',
        },
        {
            "prompt": "Extract item",
            "finetuned": '{"name": "Book", "age": 5}',
            "base": '{"name": "Book", "age": 5}',
        },
    ]

    def content_judge(_p: str, slot_a: str, slot_b: str) -> str:
        # Prefers valid clean JSON without conversational wrapper
        a_clean = slot_a.strip().startswith("{")
        b_clean = slot_b.strip().startswith("{")
        if a_clean and not b_clean:
            return "A"
        if b_clean and not a_clean:
            return "B"
        return "TIE"

    schema = {"name": str, "age": int}
    metrics = evaluate_model_pair(samples, content_judge, required_json_schema=schema)

    assert abs(metrics["finetuned_win_rate"] - 0.75) < 1e-6, (
        f"Expected 0.75 win rate (1 win + 1 tie), got {metrics['finetuned_win_rate']}"
    )
    assert abs(metrics["consistency_rate"] - 1.0) < 1e-6
    assert abs(metrics["finetuned_schema_pass_rate"] - 1.0) < 1e-6
    assert abs(metrics["base_schema_pass_rate"] - 0.5) < 1e-6
    print("[PASS] test_schema_and_consistent_judge")


if __name__ == "__main__":
    test_verdict_mapping()
    test_position_bias_neutralized()
    test_schema_and_consistent_judge()
    print("\nAll 10.04 verification checks passed!")
