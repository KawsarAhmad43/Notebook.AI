"""Verification script for Exercise 02.1.1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ex_01_columnar_audit import RowGroup, audit_quality, scan_with_pushdown


def test_pushdown_and_audit() -> None:
    rg1 = RowGroup(
        tx_ids=[1, 2, 3],
        countries=["US", "UK", "US"],
        amounts=[10.0, 20.0, 50.0],
        is_fraud=[0, 0, 0],
    )
    rg2 = RowGroup(
        tx_ids=[4, 2, 5],  # tx_id=2 is a duplicate!
        countries=["US", "US", "DE"],
        amounts=[250.0, float("nan"), 500.0],
        is_fraud=[1, 0, 0],
    )
    rg3 = RowGroup(
        tx_ids=[6, 7],
        countries=["US", "US"],
        amounts=[80.0, 95.0],
        is_fraud=[0, 1],
    )
    rgs = [rg1, rg2, rg3]

    # Only rg2 has max_amount >= 100.0, so rg1 and rg3 MUST be skipped!
    res, scanned = scan_with_pushdown(
        rgs,
        projected_cols=["tx_id", "amount"],
        country_eq="US",
        min_amount=100.0,
    )
    assert scanned == 1, f"Expected 1 row group scanned (predicate pushdown), got {scanned}"
    assert set(res.keys()) == {"tx_id", "amount"}, f"Unexpected projected columns: {res.keys()}"
    assert res["tx_id"] == [4], f"Expected tx_id [4], got {res['tx_id']}"
    assert res["amount"] == [250.0], f"Expected amount [250.0], got {res['amount']}"

    audit = audit_quality(rgs)
    assert audit["total_rows"] == 8, f"Expected 8 total_rows, got {audit['total_rows']}"
    assert audit["duplicate_tx_ids"] == 1, f"Expected 1 duplicate, got {audit['duplicate_tx_ids']}"
    assert audit["null_amounts"] == 1, f"Expected 1 null_amount, got {audit['null_amounts']}"
    assert abs(audit["fraud_rate"] - 0.25) < 1e-9, f"Expected fraud_rate 0.25, got {audit['fraud_rate']}"

    print("PASS: All 02.01 columnar pushdown and audit checks passed!")


if __name__ == "__main__":
    test_pushdown_and_audit()
