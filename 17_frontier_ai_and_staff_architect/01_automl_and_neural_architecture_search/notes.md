# 17.01 — AutoML & Neural Architecture Search (Stacking, FLAML & DARTS)

## 1. What You Will Learn & Real ML Problem
Suppose you have a new tabular dataset (50k rows, 40 features) or a tight edge-device latency budget for a vision model. Hand-tuning 15 models takes weeks, and guessing whether a 3x3 conv, 5x5 conv, or skip connection works best is pure trial-and-error.

**AutoML** automates model selection, feature/hyperparameter search, and multi-layer ensembling. **Neural Architecture Search (NAS)** automates choosing neural network building blocks. When done carelessly, both fail badly:
1. **In-Fold Stacking Leakage:** If you train 3 base models on all training data and train a meta-learner on their in-sample predictions, the meta-learner trusts the most overfit base model (e.g., a depth-20 tree with 99.9% train accuracy) and collapses on test data.
2. **NAS Memory Explosion:** Evaluating 1,000 candidate architectures from scratch takes thousands of GPU-days unless you share weights via **DARTS** (Differentiable Architecture Search).

---

## 2. Watch It Break (Minimal Example)
```python
# BROKEN: Stacking on in-fold predictions instead of Out-of-Fold (OOF)
base_A.fit(X_train, y_train)          # Memorizes training noise (99% train acc)
base_B.fit(X_train, y_train)          # Generalizes better (88% train, 87% val)
meta_X = np.column_stack([base_A.predict(X_train), base_B.predict(X_train)])
meta_model.fit(meta_X, y_train)       # Learns weight_A = 0.98, weight_B = 0.02 -> FAILS on test!
```
**Why it broke:** `meta_model` only sees how `base_A` performs on rows it already memorized.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Out-of-Fold (OOF) Multi-Model AutoML Stacking
Every base model predicts *only* on folds it was **not** trained on:
```text
Training Data (K=5 folds)
  ├── Fold 1..4 ──► fit Base Models ──► predict Fold 5 (unseen!)
  ├── ... repeat for all 5 folds ...
  ▼
OOF Matrix (N x M_models)  ──► fit Meta-Learner (Ridge / Logistic)
Test Data                  ──► average K-fold base predictions ──► Meta-Learner
```
- **FLAML** adds cost-frugal search: try cheap models/small samples first, only spend budget on expensive configs that beat the current best per unit time.

### B. Differentiable NAS (DARTS)
Instead of picking one discrete operation (`3x3 Conv` OR `5x5 Conv` OR `Identity`), DARTS computes **all** candidate operations in parallel and learns continuous architecture weights `alpha`:
`o_bar(x) = sum_{op in O} softmax(alpha)_op * op(x)`
- **Bilevel Optimization:** Update network weights `w` on training split, update architecture `alpha` on validation split.
- At the end, keep `argmax(alpha)` to discretize the final compact architecture (and optionally penalize `sum softmax(alpha)_op * latency_op` for **Hardware-Aware NAS**).

---

## 4. Code Walkthrough (`implementations/`)
- `oof_automl_stacker.py`: Pure-Python 5-fold OOF stacker combining diverse base learners (`LinearModel`, `DecisionStumpEnsemble`, `KNNModel`) with a Ridge meta-learner, proving OOF beats in-fold stacking on unseen test data.
- `darts_cell_search.py`: Pure-Python continuous relaxation over candidate ops (`zero`, `identity`, `relu`, `square`) learning `alpha` on validation loss.
- `production_automl_patterns.py`: Standard `AutoGluon` / `FLAML` / `scikit-learn` production patterns.

---

## 5. Industry Trade-offs & Interview Traps
- **Trap 1:** Training stacked meta-learners on in-sample predictions (always use strict K-fold OOF!).
- **Trap 2:** DARTS "skip-connection collapse" — `alpha` often collapses to `Identity` early because skip connections pass gradients easiest. Fix by early stopping or regularizing Hessian norm.
- **Practice:** Run `implementations/oof_automl_stacker.py` and `implementations/darts_cell_search.py`, then complete `exercises/ex_01_automl_darts.py` and run `exercises/verify_ex_01.py`.
