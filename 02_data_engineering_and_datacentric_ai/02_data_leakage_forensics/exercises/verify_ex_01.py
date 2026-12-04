"""Verification script for Exercise 02.2.1."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ex_01_leakage_audit import clean_and_split


def test_leak_free_split() -> None:
    rows = [
        # Train users (1, 2) before split_ts=50
        {"user_id": 1, "ts": 10, "amount": 100.0, "refund_issued": 1, "user_all_time_fraud_sum": 2, "is_fraud": 1},
        {"user_id": 1, "ts": 20, "amount": 200.0, "refund_issued": 0, "user_all_time_fraud_sum": 2, "is_fraud": 0},
        {"user_id": 2, "ts": 30, "amount": 300.0, "refund_issued": 1, "user_all_time_fraud_sum": 1, "is_fraud": 1},
        # User 1 after split_ts=50 -> must be excluded from test (group invariant) and train (time invariant)
        {"user_id": 1, "ts": 60, "amount": 999.0, "refund_issued": 1, "user_all_time_fraud_sum": 2, "is_fraud": 1},
        # Test user (3) before and after split_ts=50
        {"user_id": 3, "ts": 40, "amount": 50.0, "refund_issued": 0, "user_all_time_fraud_sum": 1, "is_fraud": 0},
        {"user_id": 3, "ts": 70, "amount": 500.0, "refund_issued": 1, "user_all_time_fraud_sum": 1, "is_fraud": 1},
    ]

    out = clean_and_split(rows, split_ts=50, test_user_ids={3})

    # 1. Group disjointness
    assert out["train_users"].isdisjoint(out["test_users"]), "Group leak: train and test share user_ids!"
    assert out["train_users"] == {1, 2}
    assert out["test_users"] == {3}

    # 2. Train-only scaling: train amounts are [100, 200, 300] -> mean=200, std=sqrt(20000/3)
    expected_mean = 200.0
    expected_std = math.sqrt(((100 - 200) ** 2 + 0 + (300 - 200) ** 2) / 3)
    assert abs(out["train_mean"] - expected_mean) < 1e-6, f"Preprocessing leak! Expected mean {expected_mean}, got {out['train_mean']}"
    assert abs(out["train_std"] - expected_std) < 1e-6, f"Preprocessing leak! Expected std {expected_std}, got {out['train_std']}"

    # 3. Feature count (only 2 clean features, no proxy/temporal leak columns)
    assert len(out["X_train"]) == 3
    assert len(out["X_test"]) == 1
    assert len(out["X_train"][0]) == 2, "Expected exactly 2 features: [scaled_amount, past_tx_count]"

    # 4. Causal past_tx_count for user 3 at ts=70 should be 1 (since user 3 had 1 prior tx at ts=40)
    assert out["X_test"][0][1] == 1.0, f"Expected past_tx_count=1.0 for user 3 at ts=70, got {out['X_test'][0][1]}"
    assert out["y_test"] == [1]

    print("PASS: All 02.02 leakage forensics checks passed!")


if __name__ == "__main__":
    test_leak_free_split()
