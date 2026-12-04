"""
03.04 - Production Support Vector Machines with scikit-learn.
Always scale features before SVM!
"""

from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


def main():
    X, y = make_circles(n_samples=400, noise=0.1, factor=0.4, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    linear_pipe = make_pipeline(StandardScaler(), LinearSVC(C=1.0, random_state=42))
    linear_pipe.fit(X_tr, y_tr)
    print(f"LinearSVC Accuracy:     {accuracy_score(y_te, linear_pipe.predict(X_te)):.3f}")

    rbf_pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma="scale"))
    rbf_pipe.fit(X_tr, y_tr)
    svc = rbf_pipe.named_steps["svc"]
    print(
        f"RBF SVC Accuracy:       {accuracy_score(y_te, rbf_pipe.predict(X_te)):.3f} "
        f"(Support Vectors: {svc.n_support_.sum()})"
    )


if __name__ == "__main__":
    main()
