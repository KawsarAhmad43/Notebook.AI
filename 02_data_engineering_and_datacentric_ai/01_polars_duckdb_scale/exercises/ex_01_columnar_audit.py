"""Exercise 02.1.1: Memory-Bounded Columnar Query & Audit.

Goal:
    Implement projection pushdown, predicate pushdown (row-group pruning),
    and a data-quality audit over a multi-row-group columnar dataset.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

from array import array
import math
from typing import Any


class RowGroup:
    """Columnar partition with precomputed min/max stats for 'amount'."""

    def __init__(self, tx_ids: list[int], countries: list[str], amounts: list[float], is_fraud: list[int]) -> None:
        self.num_rows = len(tx_ids)
        self.columns: dict[str, Any] = {
            "tx_id": array("q", tx_ids),
            "country": countries,  # list of strings
            "amount": array("d", amounts),
            "is_fraud": array("b", is_fraud),
        }
        valid = [a for a in amounts if not math.isnan(a)]
        self.min_amount = min(valid) if valid else float("inf")
        self.max_amount = max(valid) if valid else float("-inf")


def scan_with_pushdown(
    row_groups: list[RowGroup],
    projected_cols: list[str],
    country_eq: str,
    min_amount: float,
) -> tuple[dict[str, list[Any]], int]:
    """Scan row groups using predicate + projection pushdown.

    TODO 1:
        - Skip any RowGroup whose `rg.max_amount < min_amount` (predicate pushdown).
        - Count how many RowGroups were actually scanned (`scanned_count`).
        - For each scanned RowGroup, only read `projected_cols` plus the filter
          columns (`country`, `amount`) — do NOT copy unused columns.
        - Keep rows where `country == country_eq` and `amount >= min_amount`
          (ignore NaN amounts).
        - Return `(results_dict, scanned_count)`.

    Hint:
        Initialize `out = {c: [] for c in projected_cols}`.
        Inside the row-group loop, check `if rg.max_amount < min_amount: continue`.
    """
    raise NotImplementedError("Complete TODO 1 in scan_with_pushdown")


def audit_quality(row_groups: list[RowGroup]) -> dict[str, Any]:
    """Audit total rows, duplicate tx_ids, null amounts, and fraud rate.

    TODO 2:
        Iterate through all `row_groups` and return a dict with exact keys:
        - "total_rows": int
        - "duplicate_tx_ids": int (number of extra occurrences beyond the first)
        - "null_amounts": int (count of NaN in amount)
        - "fraud_rate": float (sum(is_fraud) / total_rows, or 0.0 if empty)

    Hint:
        Use a `seen: set[int] = set()` for `tx_id` and `math.isnan(amt)` for nulls.
    """
    raise NotImplementedError("Complete TODO 2 in audit_quality")
