"""Production-standard sklearn OOF Target Encoder + Polars join_asof example.

Requires:
    pip install numpy polars scikit-learn

Usage:
    python production_feature_craft.py
"""

from __future__ import annotations

try:
    import numpy as np
    import polars as pl
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.model_selection import StratifiedKFold
except ImportError as exc:
    raise SystemExit(
        "Missing optional production dependencies. Install them with:\n"
        "  pip install numpy polars scikit-learn\n"
        f"Original error: {exc}"
    ) from exc


class SklearnOOFTargetEncoder(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible Out-of-Fold Smoothed Target Encoder."""

    def __init__(self, n_splits: int = 5, smoothing: float = 10.0, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnOOFTargetEncoder":
        X_1d = np.asarray(X).ravel()
        y_1d = np.asarray(y, dtype=np.float64).ravel()
        self.global_mean_ = float(y_1d.mean())
        self.mapping_: dict[object, float] = {}
        for cat in np.unique(X_1d):
            mask = X_1d == cat
            cnt = int(mask.sum())
            mean_c = float(y_1d[mask].mean())
            self.mapping_[cat] = (cnt * mean_c + self.smoothing * self.global_mean_) / (cnt + self.smoothing)
        return self

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None, **fit_params) -> np.ndarray:
        if y is None:
            raise ValueError("Target y is required for fit_transform.")
        X_1d = np.asarray(X).ravel()
        y_1d = np.asarray(y, dtype=np.float64).ravel()
        self.fit(X_1d, y_1d)

        oof = np.empty(len(X_1d), dtype=np.float64)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr_idx, va_idx in skf.split(X_1d, y_1d):
            tr_x, tr_y = X_1d[tr_idx], y_1d[tr_idx]
            prior = float(tr_y.mean())
            fold_map: dict[object, float] = {}
            for cat in np.unique(tr_x):
                mask = tr_x == cat
                cnt = int(mask.sum())
                fold_map[cat] = (cnt * float(tr_y[mask].mean()) + self.smoothing * prior) / (cnt + self.smoothing)
            oof[va_idx] = [fold_map.get(c, prior) for c in X_1d[va_idx]]
        return oof.reshape(-1, 1)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_1d = np.asarray(X).ravel()
        return np.array([self.mapping_.get(c, self.global_mean_) for c in X_1d], dtype=np.float64).reshape(-1, 1)


def demo_polars_asof() -> None:
    """Point-in-time backward join in Polars."""
    txns = pl.DataFrame({"user_id": [1, 1], "ts": [105, 90], "amount": [50.0, 20.0]}).sort("ts")
    snaps = pl.DataFrame({"user_id": [1, 1], "ts": [100, 106], "risk_score": [0.12, 0.95]}).sort("ts")
    joined = txns.join_asof(snaps, on="ts", by="user_id", strategy="backward")
    print("Polars join_asof(strategy='backward'):")
    print(joined)


if __name__ == "__main__":
    cats = np.array(["M1"] * 40 + ["M_rare"] + ["M2"] * 39)
    y = np.array([1, 0, 0, 0] * 10 + [1] + [0] * 39)
    enc = SklearnOOFTargetEncoder(n_splits=5, smoothing=10.0)
    oof = enc.fit_transform(cats, y)
    print("Rare category OOF value:", round(float(oof[40, 0]), 4))
    demo_polars_asof()
