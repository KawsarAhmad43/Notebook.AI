"""From-scratch OOF Smoothed Target Encoder, Point-in-Time ASOF Join & Cyclical Encoding.

Zero external dependencies (pure Python).
"""

from __future__ import annotations

from bisect import bisect_right
import math
import random
from typing import Any


class OOFSmoothedTargetEncoder:
    """Out-of-Fold Empirical-Bayes Smoothed Target Encoder."""

    def __init__(self, n_splits: int = 5, smoothing: float = 10.0, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.seed = seed
        self.global_mean: float = 0.0
        self.full_stats: dict[Any, tuple[float, int]] = {}

    def _encode_val(self, cat: Any, stats: dict[Any, tuple[float, int]], prior: float) -> float:
        sum_y, count = stats.get(cat, (0.0, 0))
        return (sum_y + self.smoothing * prior) / (count + self.smoothing)

    def fit_transform_oof(self, categories: list[Any], y: list[int]) -> list[float]:
        """Compute leak-free OOF encodings for train rows and store full stats for test."""
        n = len(categories)
        if n == 0:
            return []

        self.global_mean = sum(y) / n
        # Deterministic fold assignment
        indices = list(range(n))
        random.Random(self.seed).shuffle(indices)
        fold_of = [0] * n
        for pos, idx in enumerate(indices):
            fold_of[idx] = pos % self.n_splits

        # Build full stats first, then subtract each fold's contribution for OOF
        self.full_stats = {}
        fold_stats: list[dict[Any, tuple[float, int]]] = [{} for _ in range(self.n_splits)]
        fold_totals: list[tuple[float, int]] = [(0.0, 0)] * self.n_splits

        for idx, (cat, label) in enumerate(zip(categories, y)):
            f = fold_of[idx]
            sy, cnt = self.full_stats.get(cat, (0.0, 0))
            self.full_stats[cat] = (sy + label, cnt + 1)

            fsy, fcnt = fold_stats[f].get(cat, (0.0, 0))
            fold_stats[f][cat] = (fsy + label, fcnt + 1)

            tsy, tcnt = fold_totals[f]
            fold_totals[f] = (tsy + label, tcnt + 1)

        total_y = float(sum(y))
        encoded = [0.0] * n

        for idx, cat in enumerate(categories):
            f = fold_of[idx]
            full_sy, full_cnt = self.full_stats[cat]
            f_sy, f_cnt = fold_stats[f].get(cat, (0.0, 0))
            # Out-of-fold category stats (strictly excludes fold f)
            oof_sy = full_sy - f_sy
            oof_cnt = full_cnt - f_cnt

            # Out-of-fold global prior
            f_tot_y, f_tot_cnt = fold_totals[f]
            oof_prior = (total_y - f_tot_y) / max(1, n - f_tot_cnt)
            encoded[idx] = (oof_sy + self.smoothing * oof_prior) / (oof_cnt + self.smoothing)

        return encoded

    def transform(self, categories: list[Any]) -> list[float]:
        """Encode unseen/test rows using full training stats."""
        return [self._encode_val(c, self.full_stats, self.global_mean) for c in categories]


def asof_join_backward(
    events: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
    key: str = "user_id",
    ts_col: str = "ts",
    value_col: str = "risk_score",
) -> list[float | None]:
    """Point-in-time backward ASOF join: latest snapshot with snapshot.ts <= event.ts."""
    by_key_ts: dict[Any, list[int]] = {}
    by_key_vals: dict[Any, list[float]] = {}

    for s in sorted(snapshots, key=lambda r: r[ts_col]):
        k = s[key]
        by_key_ts.setdefault(k, []).append(s[ts_col])
        by_key_vals.setdefault(k, []).append(s[value_col])

    joined: list[float | None] = []
    for ev in events:
        k = ev[key]
        ts_list = by_key_ts.get(k)
        if not ts_list:
            joined.append(None)
            continue
        # bisect_right returns insertion index after any equal timestamps
        pos = bisect_right(ts_list, ev[ts_col]) - 1
        joined.append(by_key_vals[k][pos] if pos >= 0 else None)
    return joined


def cyclical_encode(value: float, period: float) -> tuple[float, float]:
    """Encode periodic value (e.g., hour 0..23) onto the unit circle."""
    angle = 2.0 * math.pi * (value / period)
    return math.sin(angle), math.cos(angle)


def main() -> None:
    # 1. OOF Target Encoding demo
    merchants = ["M_big"] * 20 + ["M_rare_fraud"] + ["M_safe"] * 19
    labels = [1, 0, 0, 0, 1] * 4 + [1] + [0] * 19
    enc = OOFSmoothedTargetEncoder(n_splits=5, smoothing=10.0)
    oof_vals = enc.fit_transform_oof(merchants, labels)
    print(f"Global prior: {enc.global_mean:.3f}")
    print(f"Rare fraud merchant OOF encoding (no self-leak!): {oof_vals[20]:.4f}")
    print(f"Test encoding for ['M_big', 'M_rare_fraud', 'M_unseen']: {[round(x, 4) for x in enc.transform(['M_big', 'M_rare_fraud', 'M_unseen'])]}")

    # 2. Point-in-time ASOF Join demo
    events = [{"user_id": 1, "ts": 105}, {"user_id": 1, "ts": 90}]
    snapshots = [
        {"user_id": 1, "ts": 100, "risk_score": 0.12},
        {"user_id": 1, "ts": 106, "risk_score": 0.95},  # future relative to ts=105!
    ]
    print("ASOF backward join:", asof_join_backward(events, snapshots))

    # 3. Cyclical encoding: 23:00 and 00:00 should be close
    s23, c23 = cyclical_encode(23, 24)
    s0, c0 = cyclical_encode(0, 24)
    dist = math.hypot(s23 - s0, c23 - c0)
    print(f"Unit-circle distance between hour=23 and hour=0: {dist:.4f}")


if __name__ == "__main__":
    main()
