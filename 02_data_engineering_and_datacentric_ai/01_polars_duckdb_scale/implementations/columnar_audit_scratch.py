"""From-scratch columnar storage engine & data auditor (pure Python).

Demonstrates:
1. Row-oriented (list[dict]) vs Columnar (array.array) memory footprint.
2. Projection pushdown (reading only requested columns).
3. Predicate pushdown (skipping RowGroups via min/max metadata).
4. Systematic ML data auditing: duplicate IDs, null counts, and tail quantiles.
"""

from __future__ import annotations

from array import array
import math
import random
import tracemalloc
from typing import Any


class ColumnarRowGroup:
    """A horizontal partition (row group) stored in columnar typed buffers."""

    def __init__(self, tx_ids: list[int], amounts: list[float], is_fraud: list[int]) -> None:
        self.num_rows = len(tx_ids)
        # Contiguous typed C-arrays (similar to Arrow buffers without Python object overhead)
        self.columns: dict[str, array] = {
            "tx_id": array("q", tx_ids),
            "amount": array("d", amounts),
            "is_fraud": array("b", is_fraud),
        }
        # Precomputed Parquet-style footer statistics for predicate pushdown
        # Ignore NaN when computing min/max bounds
        valid_amounts = [a for a in amounts if not math.isnan(a)]
        self.stats: dict[str, tuple[float, float]] = {
            "amount": (min(valid_amounts), max(valid_amounts)) if valid_amounts else (float("inf"), float("-inf")),
        }


class ColumnarTable:
    """Multi-row-group columnar table supporting projection & predicate pushdown."""

    def __init__(self, row_groups: list[ColumnarRowGroup]) -> None:
        self.row_groups = row_groups

    def query_high_value(
        self,
        projected_cols: list[str],
        min_amount: float,
    ) -> tuple[dict[str, list[Any]], int, int]:
        """Scan table using projection + predicate pushdown.

        Returns:
            (result_columns, row_groups_scanned, row_groups_skipped)
        """
        result: dict[str, list[Any]] = {col: [] for col in projected_cols}
        rg_scanned = 0
        rg_skipped = 0

        for rg in self.row_groups:
            _, rg_max_amount = rg.stats["amount"]
            # Predicate pushdown: skip entire row group if max(amount) < min_amount
            if rg_max_amount < min_amount:
                rg_skipped += 1
                continue

            rg_scanned += 1
            amounts = rg.columns["amount"]
            # Projection pushdown: only touch columns requested by the caller
            proj_buffers = {col: rg.columns[col] for col in projected_cols}

            for i in range(rg.num_rows):
                amt = amounts[i]
                if not math.isnan(amt) and amt >= min_amount:
                    for col in projected_cols:
                        result[col].append(proj_buffers[col][i])

        return result, rg_scanned, rg_skipped


def audit_columnar_table(table: ColumnarTable) -> dict[str, Any]:
    """Run a systematic ML data audit: duplicates, nulls, skew, and label rate."""
    seen_ids: set[int] = set()
    duplicate_ids = 0
    null_amounts = 0
    valid_amounts: list[float] = []
    total_rows = 0
    fraud_count = 0

    for rg in table.row_groups:
        total_rows += rg.num_rows
        tx_ids = rg.columns["tx_id"]
        amounts = rg.columns["amount"]
        frauds = rg.columns["is_fraud"]

        for i in range(rg.num_rows):
            tid = tx_ids[i]
            if tid in seen_ids:
                duplicate_ids += 1
            else:
                seen_ids.add(tid)

            amt = amounts[i]
            if math.isnan(amt):
                null_amounts += 1
            else:
                valid_amounts.append(amt)

            fraud_count += frauds[i]

    valid_amounts.sort()
    n = len(valid_amounts)
    p50 = valid_amounts[int(0.50 * (n - 1))] if n else 0.0
    p95 = valid_amounts[int(0.95 * (n - 1))] if n else 0.0
    p99 = valid_amounts[int(0.99 * (n - 1))] if n else 0.0

    return {
        "total_rows": total_rows,
        "duplicate_tx_ids": duplicate_ids,
        "null_amounts": null_amounts,
        "fraud_rate": fraud_count / total_rows if total_rows else 0.0,
        "amount_p50": round(p50, 2),
        "amount_p95": round(p95, 2),
        "amount_p99": round(p99, 2),
        "amount_max": round(valid_amounts[-1], 2) if n else 0.0,
    }


def benchmark_row_vs_columnar(num_rows: int = 100_000, rg_size: int = 10_000) -> None:
    """Compare memory footprint of list[dict] vs ColumnarTable."""
    rng = random.Random(42)

    # 1. Measure Row-Oriented list[dict]
    tracemalloc.start()
    row_store = [
        {
            "tx_id": i if i % 500 != 0 else 1,  # inject ~0.2% duplicate IDs
            "amount": float("nan") if i % 200 == 0 else round(rng.expovariate(1 / 40.0), 2),
            "is_fraud": 1 if rng.random() < 0.015 else 0,
        }
        for i in range(num_rows)
    ]
    row_current, row_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del row_store

    # 2. Measure ColumnarTable (with one high-value row group at the end)
    tracemalloc.start()
    row_groups: list[ColumnarRowGroup] = []
    for start in range(0, num_rows, rg_size):
        end = min(start + rg_size, num_rows)
        is_last_rg = end == num_rows
        tx_ids = [i if i % 500 != 0 else 1 for i in range(start, end)]
        amounts = [
            float("nan")
            if i % 200 == 0
            else (1500.0 + rng.random() * 500.0 if is_last_rg and i % 10 == 0 else round(rng.uniform(1.0, 120.0), 2))
            for i in range(start, end)
        ]
        frauds = [1 if rng.random() < 0.015 else 0 for _ in range(start, end)]
        row_groups.append(ColumnarRowGroup(tx_ids, amounts, frauds))

    table = ColumnarTable(row_groups)
    col_current, col_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Rows: {num_rows:,}")
    print(f"Row-oriented (list[dict]) peak RAM : {row_peak / (1024 * 1024):.2f} MB")
    print(f"Columnar (array buffers)  peak RAM : {col_peak / (1024 * 1024):.2f} MB")

    # Query with predicate pushdown
    res, scanned, skipped = table.query_high_value(["tx_id", "amount"], min_amount=1000.0)
    print(f"Query (amount >= 1000): matched={len(res['tx_id'])}, RG scanned={scanned}, RG skipped={skipped}")

    # Systematic audit
    report = audit_columnar_table(table)
    print("Audit Report:", report)


if __name__ == "__main__":
    benchmark_row_vs_columnar()
