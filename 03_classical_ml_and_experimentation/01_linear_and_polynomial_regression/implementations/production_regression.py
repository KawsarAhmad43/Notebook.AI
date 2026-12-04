"""
03.01 - Production Linear, Polynomial, Ridge, Lasso & ElasticNet with scikit-learn.
Demonstrates Pipeline usage so StandardScaler never leaks validation data.
"""

import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import ElasticNet, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def main():
    X, y = make_regression(
        n_samples=300,
        n_features=12,
        n_informative=4,
        noise=8.0,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    models = {
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Poly(deg=2)+Ridge": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 20)),
        ),
        "LassoCV": make_pipeline(
            StandardScaler(),
            LassoCV(cv=5, random_state=42),
        ),
        "ElasticNet": make_pipeline(
            StandardScaler(),
            ElasticNet(alpha=0.5, l1_ratio=0.7, random_state=42),
        ),
    }

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name:18s} | Test MSE: {mse:8.2f} | R2: {r2:.4f}")

    # Inspect sparsity of LassoCV
    lasso_step = models["LassoCV"].named_steps["lassocv"]
    n_zero = int(np.sum(np.abs(lasso_step.coef_) < 1e-6))
    print(f"\nLassoCV zeroed out {n_zero}/{X.shape[1]} features (chosen alpha={lasso_step.alpha_:.4f}).")


if __name__ == "__main__":
    main()
