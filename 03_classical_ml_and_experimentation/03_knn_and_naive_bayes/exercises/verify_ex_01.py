"""Verification suite for Exercise 03.3.1 (k-NN & Multinomial Naive Bayes)."""

import math
import random
from ex_01_knn_nb_scratch import KNNClassifier, MultinomialNaiveBayes, euclidean_distance


def test_distance():
    assert abs(euclidean_distance([0, 0], [3, 4]) - 5.0) < 1e-9
    print("[PASS] euclidean_distance([0,0], [3,4]) == 5.0")


def test_knn():
    random.seed(42)
    X = [[-2.0, -2.0], [-1.8, -2.1], [-2.2, -1.9], [2.0, 2.0], [2.1, 1.9], [1.9, 2.2]]
    y = [0, 0, 0, 1, 1, 1]
    knn = KNNClassifier(k=3).fit(X, y)
    preds = knn.predict([[-1.5, -1.5], [1.5, 1.5]])
    assert preds == [0, 1], f"Expected [0, 1], got {preds}"
    print("[PASS] KNNClassifier predictions")


def test_laplace_smoothing_and_long_doc_no_underflow():
    # Vocab of 500 words: class 0 uses word 0..9, class 1 uses word 10..19
    # Words 20..499 are unseen during training!
    d = 500
    X_train = []
    y_train = []
    for _ in range(5):
        row0 = [2 if j < 10 else 0 for j in range(d)]
        X_train.append(row0)
        y_train.append(0)
        row1 = [2 if 10 <= j < 20 else 0 for j in range(d)]
        X_train.append(row1)
        y_train.append(1)

    mnb = MultinomialNaiveBayes(alpha=1.0).fit(X_train, y_train)

    # Check Laplace smoothing: unseen word at index 250 must still have finite log-prob
    assert math.isfinite(mnb.log_feature_probs[0][250])

    # Long document with 500 words (would underflow to 0.0 if multiplying raw probs!)
    long_doc_0 = [1 if j < 10 else (1 if j >= 20 else 0) for j in range(d)]
    long_doc_1 = [1 if 10 <= j < 20 else (1 if j >= 20 else 0) for j in range(d)]
    preds = mnb.predict([long_doc_0, long_doc_1])
    assert preds == [0, 1], f"Expected [0, 1], got {preds}"
    print("[PASS] MultinomialNB Laplace smoothing & 500-word log-space stability")


if __name__ == "__main__":
    test_distance()
    test_knn()
    test_laplace_smoothing_and_long_doc_no_underflow()
    print("\nAll 03.03 tests passed!")
