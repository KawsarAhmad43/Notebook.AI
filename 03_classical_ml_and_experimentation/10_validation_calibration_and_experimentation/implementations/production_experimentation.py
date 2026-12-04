"""
03.10 - Production Validation, Calibration & Experimentation (Scikit-Learn / SciPy)
===================================================================================
Demonstrates StratifiedKFold, GroupKFold, TimeSeriesSplit, CalibratedClassifierCV,
PR-AUC (average_precision_score), and two-sample t-test.
"""

import numpy as np
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit, train_test_split


def run_production_experimentation():
    # 1. Imbalanced dataset (2% positive)
    X, y = make_classification(
        n_samples=2000, weights=[0.98, 0.02], flip_y=0.01, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    base = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
    raw_probs = base.predict_proba(X_te)[:, 1]
    print(f"[Imbalanced 2%] ROC-AUC: {roc_auc_score(y_te, raw_probs):.4f} | "
          f"PR-AUC: {average_precision_score(y_te, raw_probs):.4f}")

    # 2. Probability Calibration (Platt sigmoid vs Isotonic)
    cal_sig = CalibratedClassifierCV(RandomForestClassifier(n_estimators=100, random_state=42), method="sigmoid", cv=3)
    cal_sig.fit(X_tr, y_tr)
    prob_pos = cal_sig.predict_proba(X_te)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_te, prob_pos, n_bins=5)
    print(f"[Calibrated Platt] Mean pred bins: {np.round(mean_pred, 3)} | True frac: {np.round(frac_pos, 3)}")

    # 3. CV splitters check
    skf = StratifiedKFold(n_splits=5)
    gkf = GroupKFold(n_splits=5)
    tss = TimeSeriesSplit(n_splits=4, gap=5)
    print(f"[CV Splitters] Stratified folds={skf.get_n_splits()}, Group folds={gkf.get_n_splits()}, "
          f"Purged TSS folds={tss.get_n_splits()}")

    # 4. Frequentist A/B test
    rng = np.random.default_rng(42)
    ctrl = rng.normal(10.0, 2.0, size=1000)
    trt = rng.normal(10.25, 2.0, size=1000)
    t_stat, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
    print(f"[A/B Welch t-test] t={t_stat:.3f}, p-value={p_val:.4f}")


if __name__ == "__main__":
    run_production_experimentation()
