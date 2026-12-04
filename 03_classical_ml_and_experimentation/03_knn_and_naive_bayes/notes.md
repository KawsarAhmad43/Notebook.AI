# 03.03 — k-Nearest Neighbors (k-NN) & Naive Bayes (Gaussian/Multinomial) From Scratch

## 1. What You Will Learn & Real ML Problem
Suppose you need two very different tools in your ML toolkit:
1. **A similarity lookup model:** Given a new user's movie ratings, find the `k = 5` most similar users and average their scores. Zero training time!
2. **An ultra-fast spam filter:** Given a 500-word email, decide in microseconds whether it is `spam` or `ham` using word counts.

Two classic bugs hit newcomers on these models:
- On **k-NN**, forgetting to scale features lets a column like `annual_salary` (`50,000`) completely drown out `years_experience` (`5`), so neighbors are chosen only by salary.
- On **Naive Bayes**, multiplying 500 word probabilities together (`0.01 * 0.02 * ...`) underflows 64-bit floats straight to `0.0`, and a single unseen word multiplies the entire score by `0.0`!

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you multiply raw word probabilities in Naive Bayes on a 500-word email:

```python
# Suppose each word in a 500-word email has P(word | spam) = 0.002
prob = 1.0
for _ in range(500):
    prob *= 0.002
print(prob)  # Prints: 0.0  (64-bit float underflow! 0.002^500 < 1e-324)
```

**Why it broke:** IEEE-754 64-bit floats cannot represent positive numbers smaller than `~5e-324`. Multiplying 500 small probabilities turns both `spam` and `ham` into `0.0`, making classification random.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. k-Nearest Neighbors (k-NN)
k-NN is a **lazy learner**: `fit(X, y)` just memorizes the dataset. All work happens at `predict(x)`:
1. Compute the distance from query `x` to all `N` training points.
2. Sort and pick the `k` closest points.
3. **Classification:** Majority vote (or weighted vote by `1 / distance`).
4. **Regression:** Average target value of the `k` neighbors.

#### Three Distance Metrics:
- **Euclidean (`L2`):** `sqrt(sum((a_j - b_j)^2))` — straight-line distance. Sensitive to scale!
- **Manhattan (`L1`):** `sum(|a_j - b_j|)` — grid/city-block distance. More robust to outliers.
- **Cosine Distance:** `1 - (a . b) / (||a|| * ||b||)` — measures angle, ignores document length (great for text/embeddings).

#### Bias-Variance & Curse of Dimensionality
- **`k = 1`:** Memorizes every noisy point (low bias, high variance / overfitting).
- **`k = N`:** Always predicts the global majority class (high bias, underfitting).
- **Curse of Dimensionality:** In 1,000 dimensions, almost every point is nearly equidistant from every other point, so "nearest" stops meaning "similar". For fast lookup in low dimensions (`d <= 20`), spatial trees like **KD-Trees** partition space along one axis at a time (`O(log N)` average lookup instead of `O(N)`).

---

### B. Naive Bayes: Bayes' Theorem in Log-Space
Bayes' Theorem flips `P(x | y)` into `P(y | x)`:
`P(y | x) = P(y) * P(x | y) / P(x)`

Since `P(x)` is the same for every class, we drop it. The **"Naive" assumption** says features are conditionally independent given class `y`:
`P(x_1, x_2, ..., x_d | y) = P(x_1 | y) * P(x_2 | y) * ... * P(x_d | y)`

Take `log()` of both sides so multiplication turns into **addition** (no underflow!):
`log P(y | x)  propto  log P(y) + sum_{j=1..d} log P(x_j | y)`

#### 1. Gaussian Naive Bayes (Continuous Features)
Assumes each feature `j` in class `c` follows a Bell Curve `Normal(mu_{c,j}, var_{c,j})`:
```
log P(x_j | c) = -0.5 * log(2 * pi * var_{c,j}) - (x_j - mu_{c,j})^2 / (2 * var_{c,j})
```
We add a tiny `var_smoothing` to `var_{c,j}` so zero-variance features never divide by zero.

#### 2. Multinomial Naive Bayes (Word Counts) + Laplace Smoothing
Suppose `spam` emails have 100 total words, `"free"` appears 10 times, and `"blockchain"` appears `0` times.
- Without smoothing: `P("blockchain" | spam) = 0 / 100 = 0`, so `log(0) = -inf`! One unseen word kills the entire email's probability.
- With **Laplace smoothing (`+ alpha`, usually `alpha = 1.0`)** across vocabulary size `V`:
  `P(word_j | c) = (count(word_j, c) + alpha) / (total_words_in_c + alpha * V)`

Now `P("blockchain" | spam) = (0 + 1) / (100 + V) > 0`. Every word has a finite log-probability!

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/knn_nb_scratch.py`](implementations/knn_nb_scratch.py):
   - `KNNClassifier` & `KNNRegressor` compute distances using `euclidean_distance`, `manhattan_distance`, or `cosine_distance`, sort pairs, slice `[:self.k]`, and aggregate uniformly or via `1 / (d + 1e-9)`.
   - `GaussianNaiveBayes` computes per-class means and variances + `var_smoothing * max(global_vars)` and sums log-Gaussian PDFs in `_joint_log_likelihood`.
   - `MultinomialNaiveBayes` precomputes `log_priors[c]` and `log_feature_probs[c][j] = log((cnt + alpha) / (total + alpha * d))`, then multiplies `count * lfp[j]` in log-space.
2. [`implementations/production_knn_nb.py`](implementations/production_knn_nb.py):
   - Pairs `StandardScaler()` with `KNeighborsClassifier` and `CountVectorizer()` with `MultinomialNB(alpha=1.0)`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Multinomial Naive Bayes:** Ultra-fast baseline for spam filtering, support-ticket routing, and toxicity pre-filtering. Trains in a single pass (`O(N * d)`).
- **k-NN:** Anomaly detection (distance to `k`-th neighbor) and vector similarity search (via approximate nearest neighbors like FAISS/HNSW in production).

### Interview Traps
1. **"Why do we add logs in Naive Bayes instead of multiplying probabilities?"** Multiplying probabilities `< 1` across hundreds of features underflows 64-bit floats to `0.0`.
2. **"What happens if a test email contains a word never seen in training?"** Without Laplace smoothing (`alpha > 0`), `P(word | c) = 0`, wiping out the class score.
3. **"Why is k-NN slow at inference?"** `O(N * d)` per query because it scans all training points (unless indexed with KD-Tree in low dimensions or ANN/HNSW in high dimensions).

### Practice Plan
```bash
python 03_classical_ml_and_experimentation/03_knn_and_naive_bayes/implementations/knn_nb_scratch.py
python 03_classical_ml_and_experimentation/03_knn_and_naive_bayes/exercises/verify_ex_01.py
```
