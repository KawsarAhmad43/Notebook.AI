"""Production-standard leak-free sklearn ColumnTransformer + GroupKFold pipeline.

Requires:
    pip install numpy pandas scikit-learn

Usage:
    python leak_free_sklearn_pipeline.py
"""

from __future__ import annotations

try:
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ImportError as exc:
    raise SystemExit(
        "Missing optional production dependencies. Install them with:\n"
        "  pip install numpy pandas scikit-learn\n"
        f"Original error: {exc}"
    ) from exc


def build_leak_free_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Wrap all data-dependent preprocessing inside a Pipeline so CV never leaks."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",  # automatically drops proxy/ID columns not explicitly listed
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )


def main() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    df = pd.DataFrame(
        {
            "user_id": rng.integers(0, 200, size=n),
            "amount": rng.lognormal(mean=3.5, sigma=1.0, size=n),
            "past_tx_count": rng.integers(0, 50, size=n).astype(float),
            "country": rng.choice(["US", "UK", "DE", "CA"], size=n),
            # Proxy column intentionally excluded from numeric_cols
            "refund_issued": rng.integers(0, 2, size=n),
        }
    )
    # Inject 5% missingness
    df.loc[rng.random(n) < 0.05, "amount"] = np.nan
    y = ((df["amount"].fillna(30.0) > 80.0) & (rng.random(n) < 0.4)).astype(int)

    pipe = build_leak_free_pipeline(
        numeric_cols=["amount", "past_tx_count"],
        categorical_cols=["country"],
    )

    # GroupKFold guarantees zero user_id overlap between train and val folds
    gkf = GroupKFold(n_splits=5)
    aucs = cross_val_score(
        pipe,
        df,
        y,
        cv=gkf.split(df, y, groups=df["user_id"]),
        scoring="roc_auc",
    )
    print(f"Leak-free GroupKFold ROC-AUC: {aucs.mean():.4f} +/- {aucs.std():.4f}")


if __name__ == "__main__":
    main()
