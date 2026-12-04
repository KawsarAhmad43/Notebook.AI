"""
03.02 - Production Binary Logistic & Multiclass Softmax Regression with scikit-learn.
"""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # 1. Binary classification
    Xb, yb = make_classification(
        n_samples=400, n_features=8, n_informative=4, n_classes=2, random_state=42
    )
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=0.25, random_state=42)

    bin_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    )
    bin_pipe.fit(Xb_tr, yb_tr)
    pb = bin_pipe.predict_proba(Xb_te)
    print(
        f"Binary Logistic  | Acc: {accuracy_score(yb_te, bin_pipe.predict(Xb_te)):.3f} "
        f"| LogLoss: {log_loss(yb_te, pb):.4f}"
    )

    # 2. Multiclass classification (Softmax / Multinomial cross-entropy)
    Xm, ym = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=6,
        n_classes=3,
        random_state=42,
    )
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.25, random_state=42)

    mc_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42),
    )
    mc_pipe.fit(Xm_tr, ym_tr)
    pm = mc_pipe.predict_proba(Xm_te)
    print(
        f"Multiclass Softmax | Acc: {accuracy_score(ym_te, mc_pipe.predict(Xm_te)):.3f} "
        f"| LogLoss: {log_loss(ym_te, pm):.4f}"
    )


if __name__ == "__main__":
    main()
