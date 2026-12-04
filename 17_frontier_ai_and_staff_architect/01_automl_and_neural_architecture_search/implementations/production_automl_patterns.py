"""
Production AutoML Patterns: AutoGluon (Multi-Layer Stacking) & FLAML (Cost-Frugal Search).

This script shows the standard industry APIs used in production tabular ML.
If `autogluon` or `flaml` are not installed in the current environment, it prints
the exact patterns and exits cleanly without crashing.
"""


def run_autogluon_pattern(train_df, test_df, label_col="target"):
    """
    AutoGluon TabularPredictor automatically:
    - Trains LightGBM, CatBoost, XGBoost, Neural Nets, Random Forests, ExtraTrees
    - Uses multi-layer Out-of-Fold (OOF) bagging & stacking (`num_bag_folds=5`, `num_stack_levels=1`)
    - Ensembles via Caruana greedy weighted ensemble selection
    """
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        print("[AutoGluon] Not installed. Install with: pip install autogluon.tabular")
        return None

    predictor = TabularPredictor(label=label_col, eval_metric="roc_auc").fit(
        train_data=train_df,
        time_limit=300,
        presets="best_quality",
        num_bag_folds=5,
        num_stack_levels=1,
    )
    leaderboard = predictor.leaderboard(test_df, silent=True)
    return leaderboard


def run_flaml_pattern(X_train, y_train, X_test, time_budget=60):
    """
    FLAML (Fast and Lightweight AutoML) searches hyperparameters cost-frugally:
    - Starts with cheap configurations (small trees, low depth) before expensive ones
    - Uses CFO (Cost-Frugal Optimization) + BlendSearch to maximize accuracy per CPU-second
    """
    try:
        from flaml import AutoML
    except ImportError:
        print("[FLAML] Not installed. Install with: pip install flaml")
        return None

    automl = AutoML()
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        task="classification",
        metric="roc_auc",
        time_budget=time_budget,
        estimator_list=["lgbm", "xgboost", "rf", "extra_tree"],
        eval_method="cv",
        n_splits=5,
    )
    print("Best estimator:", automl.best_estimator)
    print("Best config:", automl.best_config)
    return automl.predict_proba(X_test)[:, 1]


if __name__ == "__main__":
    print("Checking production AutoML libraries...")
    run_autogluon_pattern(None, None)
    run_flaml_pattern(None, None, None)
