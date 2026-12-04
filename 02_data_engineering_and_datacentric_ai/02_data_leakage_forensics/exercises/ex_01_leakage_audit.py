"""Exercise 02.2.1: Leakage Forensics & Clean Feature/Split Builder.

Scenario:
    A colleague's fraud dataset has 4 hidden leaks:
    1. Proxy column: 'refund_issued' (only known post-outcome).
    2. Temporal leak: 'user_all_time_fraud_sum' (peeks at future rows).
    3. Group leak: same 'user_id' appears in both train and test.
    4. Preprocessing leak: scaler fitted on all rows instead of train only.

Your task:
    Implement `clean_and_split(...)` to eliminate all 4 leaks and return
    leak-free train/test feature matrices and labels.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import Any


PROXY_COLUMNS = {"refund_issued", "chargeback_code"}
TEMPORAL_LEAK_COLUMNS = {"user_all_time_fraud_sum"}


def clean_and_split(
    rows: list[dict[str, Any]],
    split_ts: int,
    test_user_ids: set[int],
) -> dict[str, Any]:
    """Fix all 4 leaks and return clean train/test splits.

    TODO:
        1. Causal Feature Engineering:
           For each user, sort their rows by `ts` ascending and compute
           `past_tx_count` = number of transactions for that user with `ts < current_ts`
           (i.e. 0 for the user's first transaction, 1 for the second, etc.).
        2. Group + Temporal Split:
           - `train_rows`: rows where `r["ts"] < split_ts` AND `r["user_id"] not in test_user_ids`.
           - `test_rows`: rows where `r["ts"] >= split_ts` AND `r["user_id"] in test_user_ids`.
           (This guarantees zero temporal overlap AND zero shared user_ids.)
        3. Drop Proxy & Temporal Leak Columns:
           Only use features `["amount", "past_tx_count"]`.
        4. Train-Only Scaling (Z-score):
           Compute `mean` and `std` of `amount` ONLY from `train_rows`.
           (If `std == 0`, use `1.0`.)
           Transform both `train_rows` and `test_rows` using train's `(mean, std)`.

        Return a dict with:
            - "X_train": list[list[float]]  (each row: [scaled_amount, past_tx_count])
            - "y_train": list[int]
            - "X_test": list[list[float]]
            - "y_test": list[int]
            - "train_mean": float
            - "train_std": float
            - "train_users": set[int]
            - "test_users": set[int]

    Hint:
        Group rows by `user_id` first to compute `past_tx_count` in O(N log N).
    """
    raise NotImplementedError("Complete TODO in clean_and_split")
