# 03.02 — Logistic & Multiclass Softmax Regression (From Scratch)

## 1. What You Will Learn & Real ML Problem
Suppose you are building a fraud detector (`0 = legitimate`, `1 = fraud`) or an email router (`0 = work`, `1 = spam`, `2 = newsletter`). If you try to use Linear Regression (`y_hat = Xw + b`), it outputs numbers like `-4.2` or `+18.7`. What probability is `18.7`? And even worse, one extreme legitimate transaction far from the border pulls the fitted line sideways and ruins the threshold for normal transactions.

You need a model that:
1. Outputs **valid probabilities** between `0.0` and `1.0` that sum to `1.0` across classes.
2. Uses **Cross-Entropy loss**, which punishes confident wrong predictions heavily without letting far-away *correct* examples drag the decision boundary.

In this topic, you will build both **Binary Logistic Regression** and **Multiclass Softmax Regression** from scratch in pure Python, including the **Log-Sum-Exp stability trick** and **finite-difference gradient checking**.

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you write naive Softmax in Python or NumPy without subtracting the row maximum:

```python
import math

logits = [1000.0, 1001.0, 999.0]  # common in deep nets or unscaled features
exps = [math.exp(z) for z in logits]
# OverflowError: math range error!  (In NumPy: [inf, inf, inf] -> inf/inf = NaN!)
```

**Why it broke:** `exp(1000)` is roughly `10^434`, which exceeds the maximum 64-bit float (`~1.8e308`). The entire training run collapses to `NaN` in one step.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. From Linear Scores to Probabilities: Sigmoid (2 Classes)
First compute a raw score (called a **logit**): `z = x . w + b`.
Then squash `z` into `(0, 1)` with the **Sigmoid** function:
`p = sigma(z) = 1 / (1 + exp(-z))`

- If `z = 0`: `p = 0.5` (right on the decision boundary).
- If `z = +5`: `p = 0.993` (confident class 1).
- If `z = -5`: `p = 0.0067` (confident class 0).

**Log-Odds Meaning:** Solving for `z` gives `z = log(p / (1 - p))`. So a linear weight `w_j` tells you how much feature `j` increases the **log-odds** of class 1.

**Numerical Stability for Sigmoid:** If `z = -1000`, `exp(-z) = exp(+1000)` overflows! Instead:
- When `z >= 0`: use `1 / (1 + exp(-z))`
- When `z < 0`: multiply top and bottom by `exp(z)` to get `exp(z) / (1 + exp(z))` (safe because `exp(-1000) = 0.0`).

---

### B. Multiclass Softmax & The Log-Sum-Exp Trick (`C` Classes)
When there are `C` classes (say `C = 3`), we have:
- `X` with shape `(N, d)`
- `W` with shape `(d, C)` (one weight vector per class)
- `b` with shape `(C,)`
- Raw logits `Z = XW + b` with shape `(N, C)`

For a single sample's logit vector `z = [z_0, z_1, z_2]`, Softmax converts scores into probabilities:
`P(y = k | x) = exp(z_k - m) / sum_j exp(z_j - m)` where `m = max(z)`

Why does subtracting `m` not change the answer?
Because `exp(z_k - m) = exp(z_k) / exp(m)`, so `exp(m)` cancels out in numerator and denominator!
With `z = [1000, 1001, 999]`, `m = 1001`, so `z - m = [-1, 0, -2]`, giving `[0.2447, 0.6652, 0.0900]` with zero overflow.

---

### C. Cross-Entropy Loss & Its Clean Gradient
For one sample with true class `y`, Cross-Entropy is the negative log-probability of the true class:
`L_i = -log P(y_i | x_i) = -z[y_i] + log(sum_j exp(z_j))`

Using `m = max(z)`:
`log_sum_exp(z) = m + log(sum_j exp(z_j - m))`

Now look at the magic of combining Softmax + Cross-Entropy. When you take the derivative of `L` with respect to `W` and `b`:
```
X (N, d) ---> Z = XW + b (N, C) ---> P = softmax(Z) (N, C)
                                           |
                                     err = P - Y_onehot  (N, C)
                                           |
                      grad_W = (1 / N) * X^T @ err       (d, C)
                      grad_b = mean(err, axis=0)         (C,)
```
**Concrete check:** Suppose sample `i` is class `1` (`Y_onehot = [0, 1, 0]`) and the model predicts `P = [0.2, 0.7, 0.1]`.
Then `err = P - Y_onehot = [+0.2, -0.3, +0.1]`.
- Class 0's weights get nudged *down* (`+0.2` subtracted during gradient descent).
- Class 1's weights get nudged *up* (`-0.3` subtracted = added!).
- Notice it is the exact same `X^T (pred - target) / N` shape as Linear Regression!

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/logistic_softmax_scratch.py`](implementations/logistic_softmax_scratch.py):
   - `sigmoid(z)` branches on `z >= 0` vs `z < 0` so `math.exp` never receives a huge positive exponent.
   - `softmax_row(logits)` and `log_sum_exp(logits)` subtract `m = max(logits)` first.
   - `BinaryLogisticRegression.fit` shuffles indices each epoch, slices mini-batches of size `batch_size`, adds L2 weight decay (`self.l2 * self.weights[j]`), and restores the best validation weights via early stopping (`patience`).
   - `SoftmaxRegression.compute_gradients` computes `X^T (P - Y_onehot) / N + l2 * W`.
   - `finite_diff_grad_check` perturbs every weight by `+/- 1e-5` to prove the analytical gradient matches numerical calculus to `< 1e-7`.
2. [`implementations/production_logistic_softmax.py`](implementations/production_logistic_softmax.py):
   - Uses `sklearn.linear_model.LogisticRegression` inside a `StandardScaler` pipeline. Note that `C = 1 / lambda` (smaller `C` means *stronger* L2 regularization).

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Click-Through Rate (CTR) & Fraud:** Fast inference (`O(d)`), calibrated probabilities for expected-value bidding (`p_click * bid`).
- **LLM Output Heads:** The final layer of GPT/Llama is literally a giant Softmax Regression projecting hidden states to vocabulary probabilities!

### Interview Traps
1. **"What happens if you don't subtract `max(z)` in Softmax?"** `exp(z)` overflows to `inf`, producing `inf / inf = NaN`.
2. **"Why is `C` in scikit-learn's `LogisticRegression` inverted?"** `C` is inverse regularization strength (`1 / alpha`). Setting `C = 0.01` applies *heavy* regularization; `C = 100` applies *light* regularization.
3. **"Can Logistic Regression solve XOR?"** No—it only draws a single straight hyperplane per class unless you engineer non-linear features or use kernels/trees/neural nets.

### Practice Plan
```bash
python 03_classical_ml_and_experimentation/02_logistic_and_softmax_regression/implementations/logistic_softmax_scratch.py
python 03_classical_ml_and_experimentation/02_logistic_and_softmax_regression/exercises/verify_ex_01.py
```
