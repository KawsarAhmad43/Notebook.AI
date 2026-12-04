"""Production-standard Imbalanced CV Pipeline with RobustScaler, MissingIndicator & Cost Tuning.

Requires:
    pip install numpy scikit-learn

Usage:
    python imbalanced_cv_pipeline.py
"""

from __future__ import annotations

try:
    import numpy as np
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
except ImportError as exc:
    raise SystemExit(
        "Missing optional production dependencies. Install them with:\n"
        "  pip install numpy scikit-learn\n"
        f"Original error: {exc}"
    ) from exc


def main() -> None:
    rng = np.random.default_rng(42)
    n = 20_000
    y = (rng.random(n) < 0.005).astype(int)  # 1:200 imbalance

    # Feature 0: heavy-tailed + MNAR missingness; Feature 1: normal signal
    x0 = rng.lognormal(mean=3.5 + 1.1 * y, sigma=1.0, size=n)
    x0[rng.random(n) < (0.40 * y + 0.02)] = np.nan
    x1 = rng.normal(loc=0.0 + 1.2 * y, scale=1.0, size=n)
    X = np.column_stack([x0, x1])

    # Calibrated pipeline preserves true probabilities for Bayes thresholding
    base_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )
    calibrated = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=3)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(n)
    for tr_idx, va_idx in skf.split(X, y):
        calibrated.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = calibrated.predict_proba(X[va_idx])[:, 1]

    pr_auc = average_precision_score(y, oof_probs)
    c_fp, c_fn = 5.0, 200.0
    p_star = c_fp / (c_fp + c_fn)

    cost_naive = np.sum(((oof_probs >= 0.50) & (y == 0)) * c_fp + ((oof_probs < 0.50) & (y == 1)) * c_fn)
    cost_opt = np.sum(((oof_probs >= p_star) & (y == 0)) * c_fp + ((oof_probs < p_star) & (y == 1)) * c_fn)

    print(f"OOF PR-AUC: {pr_auc:.4f}")
    print(f"Naive 0.50 threshold cost : ${cost_naive:,.0f}")
    print(f"Bayes p*={p_star:.4f} cost   : ${cost_opt:,.0f}")


if __name__ == "__main__":
    main()
