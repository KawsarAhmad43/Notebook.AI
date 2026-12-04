"""Verification suite for Exercise 17.01."""

from ex_01_automl_darts import build_oof_predictions, darts_mixed_op, softmax


def main():
    probs = softmax([1000.0, 1001.0, 999.0])
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[1] > probs[0] > probs[2]

    ops = [lambda v: v, lambda v: v * v, lambda v: 2.0 * v]
    out = darts_mixed_op(3.0, [0.0, 10.0, 0.0], ops)
    assert abs(out - 9.0) < 1e-3, f"Expected ~9.0 when op 1 dominates, got {out}"

    # Verify strict OOF: each val prediction equals mean of train indices (never includes val_idx!)
    def dummy_fn(train_idx, val_idx):
        assert not (set(train_idx) & set(val_idx)), "Train and val folds must be disjoint!"
        mean_tr = sum(train_idx) / len(train_idx)
        return [mean_tr for _ in val_idx]

    oof = build_oof_predictions(10, 5, dummy_fn)
    assert len(oof) == 10
    # Fold 0 is [0,1], train is [2..9] -> mean = 44/8 = 5.5
    assert abs(oof[0] - 5.5) < 1e-9 and abs(oof[1] - 5.5) < 1e-9

    print("ALL CHECKS PASSED for Exercise 17.01!")


if __name__ == "__main__":
    main()
