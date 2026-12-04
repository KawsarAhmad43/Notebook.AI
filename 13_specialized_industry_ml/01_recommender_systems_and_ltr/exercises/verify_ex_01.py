"""Verification suite for Exercise 13.01 (Two-Tower Retrieval & LTR)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_two_tower_ltr as ex


def test_l2_normalize() -> None:
    out = ex.l2_normalize([3.0, 4.0])
    assert len(out) == 2
    assert math.isclose(out[0], 0.6, rel_tol=1e-6)
    assert math.isclose(out[1], 0.8, rel_tol=1e-6)
    zeros = ex.l2_normalize([0.0, 0.0, 0.0])
    assert zeros == [0.0, 0.0, 0.0]


def test_dcg_and_ndcg() -> None:
    dcg = ex.dcg_at_k([1.0, 0.0, 1.0], k=3)
    assert math.isclose(dcg, 1.5, rel_tol=1e-6), f"Expected 1.5, got {dcg}"

    # Ideal ranking -> 1.0
    assert math.isclose(ex.ndcg_at_k([10, 20, 30], {10, 20}, k=3), 1.0, rel_tol=1e-6)
    # Empty relevant -> 0.0
    assert ex.ndcg_at_k([10, 20], set(), k=2) == 0.0
    # Imperfect ranking: relevant at pos 1 and pos 3 (0-indexed: 0 and 2)
    # DCG = 1 + 0.5 = 1.5; IDCG = 1 + 1/log2(3) = 1.63092975
    n = ex.ndcg_at_k([10, 99, 20], {10, 20}, k=3)
    expected = 1.5 / (1.0 + 1.0 / math.log2(3))
    assert math.isclose(n, expected, rel_tol=1e-6), f"Expected {expected}, got {n}"


def test_bpr_pair_loss() -> None:
    # Equal scores -> log(2)
    l_eq = ex.bpr_pair_loss([1.0, 0.0], [1.0, 0.0], [1.0, 0.0])
    assert math.isclose(l_eq, math.log(2.0), rel_tol=1e-6)
    # Positive much higher than negative -> near 0
    l_good = ex.bpr_pair_loss([1.0, 0.0], [10.0, 0.0], [-10.0, 0.0])
    assert l_good < 1e-6
    # Extreme negative diff must not overflow
    l_bad = ex.bpr_pair_loss([1.0, 0.0], [-1000.0, 0.0], [1000.0, 0.0])
    assert math.isclose(l_bad, 2000.0, rel_tol=1e-6)


def test_in_batch_softmax_loss() -> None:
    users = [[1.0, 0.0], [0.0, 1.0]]
    items = [[1.0, 0.0], [0.0, 1.0]]
    loss_aligned = ex.in_batch_softmax_loss(users, items, temperature=0.1)
    # Logits per row: [10.0, 0.0] -> -log(exp(10)/(exp(10)+1)) = log(1 + exp(-10))
    expected = math.log1p(math.exp(-10.0))
    assert math.isclose(loss_aligned, expected, rel_tol=1e-6)

    # Swapped items should have high loss (~10.0)
    loss_swapped = ex.in_batch_softmax_loss(users, [[0.0, 1.0], [1.0, 0.0]], temperature=0.1)
    assert loss_swapped > 9.9


def test_retrieve_top_k() -> None:
    u = [1.0, 0.0]
    items = [
        [0.0, 1.0],   # 0: cos=0
        [2.0, 0.0],   # 1: cos=1.0
        [1.0, 1.0],   # 2: cos=0.7071
        [-1.0, 0.0],  # 3: cos=-1.0
    ]
    top2 = ex.retrieve_top_k(u, items, k=2, exclude_ids={1})
    assert len(top2) == 2
    assert top2[0][0] == 2 and math.isclose(top2[0][1], 1.0 / math.sqrt(2.0), rel_tol=1e-6)
    assert top2[1][0] == 0 and math.isclose(top2[1][1], 0.0, abs_tol=1e-6)


if __name__ == "__main__":
    tests = [
        test_l2_normalize,
        test_dcg_and_ndcg,
        test_bpr_pair_loss,
        test_in_batch_softmax_loss,
        test_retrieve_top_k,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nAll 13.01 verification tests passed!")
