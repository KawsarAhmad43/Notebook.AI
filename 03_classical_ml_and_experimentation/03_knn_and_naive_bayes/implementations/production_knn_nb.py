"""
03.03 - Production k-NN & Naive Bayes with scikit-learn.
"""

from sklearn.datasets import make_classification
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = make_classification(
        n_samples=400, n_features=8, n_informative=5, n_classes=3, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    # k-NN MUST use StandardScaler so large-scale features don't dominate distances
    knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    knn_pipe.fit(X_tr, y_tr)
    print(f"k-NN (k=5) Accuracy:  {accuracy_score(y_te, knn_pipe.predict(X_te)):.3f}")

    gnb = GaussianNB()
    gnb.fit(X_tr, y_tr)
    print(f"GaussianNB Accuracy:  {accuracy_score(y_te, gnb.predict(X_te)):.3f}")

    # Text classification with CountVectorizer + MultinomialNB
    texts = [
        "free win cash prize now",
        "claim your free offer today",
        "win a brand new phone free",
        "project meeting at 3pm tomorrow",
        "quarterly report review and budget",
        "team standup notes for sprint",
    ]
    labels = [1, 1, 1, 0, 0, 0]  # 1 = spam, 0 = ham
    text_pipe = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
    text_pipe.fit(texts, labels)
    print("Spam predictions on new emails:", text_pipe.predict(["free prize offer", "sprint meeting notes"]).tolist())


if __name__ == "__main__":
    main()
