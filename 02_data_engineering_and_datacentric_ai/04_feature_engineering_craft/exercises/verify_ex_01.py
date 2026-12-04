"""Verification script for Exercise 02.4.1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ex_01_oof_target_encoding import oof_smoothed_target_encode, point_in_time_asof


def test_oof_and_asof() -> None:
    # 6 rows across 2 folds:
    # Fold 0: ("A", 1), ("B", 0), ("RARE", 1)
    # Fold 1: ("A", 0), ("B", 0), ("A", 1)
    train_cats = ["A", "B", "RARE", "A", "B", "A"]
    train_y = [1, 0, 1, 0, 0, 1]
    fold_ids = [0, 0, 0, 1, 1, 1]
    test_cats = ["A", "RARE", "UNSEEN"]

    tr_enc, te_enc = oof_smoothed_target_encode(train_cats, train_y, test_cats, fold_ids, smoothing=10.0)

    # Row 2 ("RARE", y=1, fold=0): in fold 1, "RARE" appears 0 times!
    # Fold 1 prior = (0 + 0 + 1) / 3 = 1/3.
    # So RARE's OOF encoding MUST be 1/3 (not 1.0!), proving zero self-leakage!
    assert abs(tr_enc[2] - (1.0 / 3.0)) < 1e-6, f"Self-leakage detected for RARE! Expected 0.3333, got {tr_enc[2]}"

    # Test encoding for UNSEEN: global prior = 3/6 = 0.5
    assert abs(te_enc[2] - 0.5) < 1e-6, f"Expected global prior 0.5 for UNSEEN, got {te_enc[2]}"

    # Test encoding for A: n=3, sum_y=2, prior=0.5, m=10 -> (2 + 5) / 13 = 7/13
    assert abs(te_enc[0] - (7.0 / 13.0)) < 1e-6, f"Expected 7/13 for A, got {te_enc[0]}"

    # ASOF join check
    events = [(1, 105), (1, 90), (1, 100), (2, 50)]
    snapshots = [(1, 100, 0.2), (1, 106, 0.9), (1, 95, 0.1)]
    joined = point_in_time_asof(events, snapshots)
    assert joined == [0.2, None, 0.2, None], f"ASOF mismatch: got {joined}"

    print("PASS: All 02.04 OOF Target Encoding and ASOF Join checks passed!")


if __name__ == "__main__":
    test_oof_and_asof()
