"""Verification suite for Exercise 17.04."""

from ex_01_ewc_fedavg_dpsgd import dp_sgd_clipped_sum, ewc_penalty_grad, fedavg_aggregate


def main():
    g_ewc = ewc_penalty_grad([2.0, 0.5], [1.0, 0.5], [4.0, 10.0], lam=3.0)
    assert abs(g_ewc[0] - 12.0) < 1e-9 and abs(g_ewc[1] - 0.0) < 1e-9

    avg = fedavg_aggregate([[1.0, 2.0], [3.0, 6.0]], [10, 30])
    assert abs(avg[0] - 2.5) < 1e-9 and abs(avg[1] - 5.0) < 1e-9

    # Sample 0 has norm 5.0 -> clipped to 1.0 -> [0.6, 0.8]
    # Sample 1 has norm 0.5 -> untouched -> [0.3, 0.4]
    csum = dp_sgd_clipped_sum([[3.0, 4.0], [0.3, 0.4]], max_norm=1.0)
    assert abs(csum[0] - 0.9) < 1e-9 and abs(csum[1] - 1.2) < 1e-9

    print("ALL CHECKS PASSED for Exercise 17.04!")


if __name__ == "__main__":
    main()
