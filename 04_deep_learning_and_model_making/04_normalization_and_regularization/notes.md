# 04.04 — BatchNorm vs LayerNorm vs RMSNorm, Dropout & Clipping

## 1. What You Will Learn & Real ML Problem

You train an image or sequence classifier to 96% validation accuracy. You deploy it to production where requests arrive **one sample at a time** (`batch_size = 1`). Suddenly, accuracy collapses to 10% (random guessing) — or even crashes with `ValueError: Expected more than 1 value per channel when training`!

Why? Because **BatchNorm** computes mean and variance **across the batch axis**. At `batch_size = 1` in `model.train()` mode, the batch variance is `0.0`, or worse, `model.eval()` uses stale running statistics that drifted from your training distribution. Meanwhile, in NLP and LLMs, tokens in a batch have variable lengths and padding, making batch-axis normalization completely broken.

That is why modern Transformers switched to **LayerNorm** (normalizing across the feature axis of each token independently) and then to **RMSNorm** (dropping mean subtraction for ~15% faster fused GPU kernels).

---

## 2. Watch It Break (Minimal Example)

Here is how `BatchNorm` breaks on `batch_size = 1` or when you forget `model.eval()`:

```python
# Simulate BatchNorm1d on a batch of 2 samples vs 1 sample, each with 3 features
def batchnorm_train(batch):  # shape: (B, D)
    B, D = len(batch), len(batch[0])
    out = []
    # Compute mean & var ACROSS the batch axis (axis=0)
    means = [sum(batch[b][d] for b in range(B)) / B for d in range(D)]
    vars_ = [sum((batch[b][d] - means[d]) ** 2 for b in range(B)) / B for d in range(D)]
    for b in range(B):
        out.append([(batch[b][d] - means[d]) / ((vars_[d] + 1e-5) ** 0.5) for d in range(D)])
    return out

# At inference with B = 1, x - mean == 0 for EVERY feature!
print(batchnorm_train([[10.0, -5.0, 3.0]]))  # -> [[0.0, 0.0, 0.0]] — ALL information destroyed!
```

**Why it broke:** When $B = 1$, the sample *is* the batch mean (`batch[0][d] == means[d]`). Subtracting the batch mean zeroes out every single feature! In PyTorch, `nn.BatchNorm1d` raises a `ValueError` in `train()` mode when `B = 1`, and if you forget `model.eval()`, or if your running stats didn't match, inference predictions collapse.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Which Tensor Axis Gets Normalized?
Consider an activation tensor $X$ of shape `(B, T, D)` (Batch, Sequence Length, Feature Dimension), or `(B, D)` for an MLP:

```text
Tensor shape: (B, D)  [B rows = samples, D cols = features]

BatchNorm (axis=0):          LayerNorm (axis=-1):         RMSNorm (axis=-1):
  [ x00  x01  x02 ]            [ x00  x01  x02 ]  -> norm    [ x00  x01  x02 ]  -> rms
  [ x10  x11  x12 ]            [ x10  x11  x12 ]  -> norm    [ x10  x11  x12 ]  -> rms
  [ x20  x21  x22 ]
     |    |    |
   mean & var per col        mean & var per row (token)    RMS per row (no mean!)
```

1. **BatchNorm1d (`axis=0`):**
   - Training: $\mu_j = \frac{1}{B}\sum_{b=1}^B x_{b,j}$, $\sigma_j^2 = \frac{1}{B}\sum_{b=1}^B (x_{b,j} - \mu_j)^2$. Updates running EMA: `running_mean = (1 - m) * running_mean + m * mu`.
   - Eval (`model.eval()`): Uses frozen `running_mean` and `running_var`.
   - **Concrete numbers:** For `X = [[2, 4], [4, 8]]`, col 0 has $\mu_0 = 3, \sigma_0^2 = 1 \implies$ normalized col 0 is `[-1, +1]`.
2. **LayerNorm (`axis=-1`):**
   - Computes $\mu_i, \sigma_i^2$ independently for **each sample/token** across its $D$ features:
     $$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$
   - Zero batch dependence! Works identically at `batch_size = 1` and on variable-length sequences.
3. **RMSNorm (`axis=-1`, no mean subtraction, no $\beta$):**
   - Empirical finding (Zhang & Sennrich, 2019): re-centering (subtracting $\mu$) is unnecessary; re-scaling by the Root Mean Square is enough:
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{j=1}^D x_j^2 + \epsilon}} \odot \gamma$$
   - **Why 15% faster?** Skips the first reduction pass (computing $\mu$) and skips $\beta$ addition, cutting memory reads/writes in fused CUDA/Triton kernels. Used in LLaMA, Mistral, Gemma, Qwen.

### Inverted Dropout
During training with drop probability $p$ (e.g., $p = 0.2$):
- Randomly zero out each activation with probability $p$.
- **Scale remaining activations by $\frac{1}{1 - p}$** during training (`x * mask / (1 - p)`).
- Why? So $\mathbb{E}[x_{\text{train}}] = (1 - p) \cdot \frac{x}{1 - p} + p \cdot 0 = x$. At inference (`model.eval()`), dropout becomes a pure identity no-op (`return x`) with zero extra math!

### Label Smoothing
With one-hot targets `[0, 1, 0]` and Cross-Entropy loss, the model is pushed to make logits approach $+\infty$ to drive $\text{softmax} \to 1.0$, causing overconfidence. **Label smoothing** ($\alpha = 0.1$, $K$ classes) replaces the hard target with:
$$y_k^{\text{smooth}} = (1 - \alpha) y_k + \frac{\alpha}{K}$$
For $K=3, \alpha=0.1$: `[0, 1, 0]` becomes `[0.0333, 0.9333, 0.0333]`.

---

## 4. Code Walkthrough

Inside `implementations/`, you have two files:

1. **`implementations/norms_from_scratch.py`** (pure Python, zero external dependencies):
   - Implements `BatchNorm1d` (with `train()`/`eval()` mode switching and running mean/var EMA), `LayerNorm`, `RMSNorm`, `InvertedDropout`, and `label_smoothed_cross_entropy`.
   - Prints concrete numerical outputs on a `(2, 4)` tensor so you can inspect every axis.

2. **`implementations/broken_network_clinic.py`** (PyTorch debugging clinic):
   - Demonstrates the 5 classic bugs that silently break training:
     1. Passing `softmax(logits)` into `nn.CrossEntropyLoss` (double softmax!).
     2. Missing `optimizer.zero_grad()` (gradients accumulate across batches).
     3. Leaving `BatchNorm` in `train()` mode during single-sample inference (or forgetting `model.eval()`).
     4. Exploding gradients without `clip_grad_norm_`.
     5. Bad initialization (`N(0, 1)` on deep networks) or zero-init symmetry.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Using BatchNorm on variable-length sequences or `batch_size=1`:** Padding tokens pollute batch statistics, and `batch_size=1` fails in `train()` mode. Always use LayerNorm or RMSNorm for sequences.
2. **Passing probabilities into `nn.CrossEntropyLoss`:** PyTorch's `CrossEntropyLoss` expects **raw unnormalized logits** because it applies `log_softmax` internally for numerical stability. Passing `F.softmax(logits)` squashes gradients and caps confidence.
3. **Forgetting `model.eval()` during validation/inference:** Leaves Dropout active (noisy predictions) and BatchNorm using batch stats instead of running stats.

### Practice Plan
```bash
python 04_deep_learning_and_model_making/04_normalization_and_regularization/implementations/norms_from_scratch.py
python 04_deep_learning_and_model_making/04_normalization_and_regularization/exercises/verify_ex_01.py
```
In `exercises/ex_01_broken_clinic.py`, you will implement `RMSNorm` and `LayerNorm` from scratch and diagnose & fix the 5 broken training/inference patterns.
