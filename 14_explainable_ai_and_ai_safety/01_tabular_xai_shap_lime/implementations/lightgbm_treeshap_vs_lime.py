"""Production Tabular XAI: LightGBM + TreeSHAP + LIME + Permutation Trap.

Requires: numpy, scikit-learn, lightgbm, shap, lime.
Run:
    python lightgbm_treeshap_vs_lime.py
"""

from __future__ import annotations

import sys


def main() -> None:
    try:
        import lightgbm as lgb
        import lime.lime_tabular
        import numpy as np
        import shap
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        print(
            f"Optional production dependency missing ({exc}).\n"
            "Install with: pip install numpy scikit-learn lightgbm shap lime\n"
            "For zero-dependency execution, run exact_shapley_and_pdp.py instead."
        )
        sys.exit(0)

    rng = np.random.default_rng(42)
    n = 2000
    annual_income = rng.normal(75_000, 20_000, size=n)
    # 0.999 correlated twin
    monthly_income = annual_income / 12.0 + rng.normal(0, 50, size=n)
    debt_ratio = rng.uniform(0.05, 0.75, size=n)
    noise = rng.normal(0, 1, size=n)

    logit = 0.00005 * annual_income - 4.0 * debt_ratio - 1.5
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0, 1, size=n) < prob).astype(int)

    X = np.column_stack([annual_income, monthly_income, debt_ratio, noise])
    feature_names = ["annual_income", "monthly_income", "debt_ratio", "noise"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = lgb.LGBMClassifier(
        n_estimators=120, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1
    )
    model.fit(X_train, y_train)

    print("=== 1. Default Split Impurity Importance (arbitrary split) ===")
    for name, imp in zip(feature_names, model.feature_importances_):
        print(f"  {name:16s}: {imp}")

    perm = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42)
    print("\n=== 2. Permutation Importance (drops under collinearity) ===")
    for name, imp in zip(feature_names, perm.importances_mean):
        print(f"  {name:16s}: {imp:.4f}")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val[:200])
    # Binary LightGBM may return list [class0, class1] or 2D array depending on version
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    print("\n=== 3. TreeSHAP Mean |phi_i| ===")
    for name, val in zip(feature_names, mean_abs_shap):
        print(f"  {name:16s}: {val:.4f}")

    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        X_train, feature_names=feature_names, class_names=["reject", "approve"], mode="classification"
    )
    local_lime = lime_exp.explain_instance(X_val[0], model.predict_proba, num_features=4)
    print("\n=== 4. Local Explanation for X_val[0]: TreeSHAP vs LIME ===")
    print("  TreeSHAP:", {n: round(float(v), 4) for n, v in zip(feature_names, sv[0])})
    print("  LIME    :", local_lime.as_list())


if __name__ == "__main__":
    main()
