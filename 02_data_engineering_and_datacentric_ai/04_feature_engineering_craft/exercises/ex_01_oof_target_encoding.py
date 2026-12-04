"""Exercise 02.4.1: OOF Smoothed Target Encoding & Point-in-Time ASOF Join.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Any


def oof_smoothed_target_encode(
    train_cats: list[Any],
    train_y: list[int],
    test_cats: list[Any],
    fold_ids: list[int],
    smoothing: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Compute OOF smoothed target encodings for train and full-train encodings for test.

    TODO 1:
        - For each row `i` in `train_cats`:
            - Compute `oof_sum_y` and `oof_count` for `train_cats[i]` using ONLY
              rows `j` where `fold_ids[j] != fold_ids[i]`.
            - Compute `oof_prior` = mean of `train_y[j]` over all rows `j` where
              `fold_ids[j] != fold_ids[i]`.
            - Encode row `i` as:
              `(oof_sum_y + smoothing * oof_prior) / (oof_count + smoothing)`
        - For `test_cats`:
            - Use ALL `train_cats` / `train_y` and `global_prior = sum(train_y) / len(train_y)`.
            - Unseen categories in `test_cats` naturally get `global_prior` (`0 + m*prior / m`).
        - Return `(train_encoded, test_encoded)`.

    Hint:
        Precompute per-category `(sum_y, count)` globally and per-fold so each row
        lookup is O(1) via subtraction!
    """
    raise NotImplementedError("Complete TODO 1 in oof_smoothed_target_encode")


def point_in_time_asof(
    events: list[tuple[int, int]],
    snapshots: list[tuple[int, int, float]],
) -> list[float | None]:
    """Perform a backward point-in-time ASOF join.

    Args:
        events: list of `(user_id, event_ts)`
        snapshots: list of `(user_id, snapshot_ts, score)`

    TODO 2:
        For each `(uid, ev_ts)` in `events`, return the `score` of the latest
        snapshot for `uid` with `snapshot_ts <= ev_ts`, or `None` if no such
        snapshot exists.

    Hint:
        Group snapshots by `uid`, sort each user's snapshots by `snapshot_ts`,
        and use `bisect_right(ts_list, ev_ts) - 1`.
    """
    raise NotImplementedError("Complete TODO 2 in point_in_time_asof")
