"""
03.06 - Production Gradient Boosting Patterns (Scikit-Learn / XGBoost / LightGBM)
=================================================================================
Demonstrates industry-standard GBDT training with early stopping, L2/leaf
regularization, and histogram-based tree building.
"""

from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def run_production_gbdt():
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=10, n_redundant=4, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 1. Scikit-Learn HistGradientBoostingClassifier (LightGBM-inspired, built-in)
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    probs = hgb.predict_proba(X_val)[:, 1]
    print(
        f"[HistGB] Iterations: {hgb.n_iter_} | Val ROC-AUC: {roc_auc_score(y_val, probs):.4f} "
        f"| Val LogLoss: {log_loss(y_val, probs):.4f}"
    )

    # 2. XGBoost (optional if installed)
    try:
        import xgboost as xgb

        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            reg_lambda=2.0,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=20,
            eval_metric="logloss",
            random_state=42,
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        xgb_probs = xgb_model.predict_proba(X_val)[:, 1]
        print(
            f"[XGBoost] Best Iter: {xgb_model.best_iteration} | Val ROC-AUC: {roc_auc_score(y_val, xgb_probs):.4f}"
        )
    except ImportError:
        print("[XGBoost] Not installed in this environment (pip install xgboost).")

    # 3. LightGBM (optional if installed)
    try:
        import lightgbm as lgb

        lgb_model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        lgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
        lgb_probs = lgb_model.predict_proba(X_val)[:, 1]
        print(
            f"[LightGBM] Best Iter: {lgb_model.best_iteration_} | Val ROC-AUC: {roc_auc_score(y_val, lgb_probs):.4f}"
        )
    except ImportError:
        print("[LightGBM] Not installed in this environment (pip install lightgbm).")


if __name__ == "__main__":
    run_production_gbdt()
