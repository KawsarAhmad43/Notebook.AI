# 06.03 — RNNs, LSTMs, GRUs, BPTT & Sequence Bottlenecks

## 1. What You Will Learn & Real ML Problem

Before Transformers, sequence models processed text one token at a time using Recurrent Neural Networks (RNNs, LSTMs, GRUs). Suppose you train a Seq2Seq GRU translator on 80-token paragraphs:
- Your expensive A100 GPU sits **90% idle** during training because step $t=40$ cannot start until step $t=39$ finishes.
- Even worse, the model's accuracy collapses past 30 tokens because the entire 80-token source sentence must be squeezed through **one fixed-size hidden vector** $h_T \in \mathbb{R}^{d}$.
- If you forget one line of code (`clip_grad_norm_`), your loss suddenly explodes to `NaN` at epoch 2.

Understanding *why* recurrence stalls GPUs, why BPTT gradients vanish or explode, and how LSTM's additive highway only partially fixes it will make the leap to Attention in `06.04` crystal clear—and prepare you for modern recurrent-state revivals like **Mamba (SSMs)** and streaming on-device audio models.

---

## 2. Watch It Break (Minimal Example)

```python
# Standard Elman RNN forward loop:
# h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t)
#
# Suppose W_hh has singular values around 0.5, and T = 30 tokens.
# During Backpropagation Through Time (BPTT), the gradient at token 1
# is multiplied by W_hh and (1 - h_t^2) at EVERY step:
#
#   ||dL / dh_1||  ~  (0.5)^29 * ||dL / dh_30||  =  1.86e-9 * ||dL / dh_30||
#
# Result: Token 1 receives practically ZERO gradient. The RNN cannot learn
# long-range dependencies! And if ||W_hh|| > 1.2, (1.2)^30 = 237x -> NaN!
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Why $O(T)$ Sequential Dependency Stalls GPUs

In an RNN, the hidden state $h_t \in \mathbb{R}^{B \times H}$ depends on $h_{t-1}$:

```text
x_1 ──► [ RNN Cell ] ──► h_1 ──► [ RNN Cell ] ──► h_2 ──► ... ──► h_T
             ▲                        ▲
             └─ cannot run t=2 until t=1 finishes!
```

GPUs have thousands of cores designed to multiply huge `(B * T, H) @ (H, H)` matrices in parallel. Because an RNN forces a sequential loop of $T$ tiny `(B, H) @ (H, H)` launches, you are memory-bandwidth bound at every step and cannot parallelize across time $T$.

### B. BPTT Jacobian Products (Vanishing & Exploding)

Applying the chain rule from step $T$ back to step $1$:

$$\frac{\partial h_T}{\partial h_1} = \prod_{t=2}^{T} \frac{\partial h_t}{\partial h_{t-1}} = \prod_{t=2}^{T} \text{diag}\big(1 - h_t^2\big)\, W_{hh}$$

- Because $|1 - h_t^2| \le 1$ (and typically $\approx 0.5$ when saturated), multiplying $T-1$ matrices whose norms are $< 1$ shrinks the gradient **exponentially** toward $0$.
- Conversely, if the largest singular value of $W_{hh}$ is $> 1$ and $\text{tanh}$ isn't saturated, the product grows **exponentially** until `float32` overflows to `NaN`.

### C. LSTM Additive Cell-State Highway

LSTMs (and GRUs) fix vanishing gradients by adding a **linear, additive highway** $c_t$ alongside the hidden state $h_t$:

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$

Look at the derivative with respect to $c_{t-1}$:

$$\frac{\partial c_t}{\partial c_{t-1}} = f_t \quad \text{(elementwise multiply, NO } W_{hh}\text{ matrix, NO }\tanh'\text{!)}$$

When the forget gate $f_t = \sigma(\dots) \approx 0.95$ (often initialized with `forget_bias = 1.0` or `2.0`), gradients flow back dozens of steps without squashing.

### D. The Seq2Seq Information Bottleneck

Even with an LSTM/GRU, a vanilla Encoder-Decoder still compresses the entire input sequence $(x_1, \dots, x_T)$ into **one vector** $h_T \in \mathbb{R}^H$:

```text
Encoder:  x_1 ─► x_2 ─► ... ─► x_80 ──► [ h_80 (64 floats!) ] ──► Decoder: y_1 ─► ... ─► y_80
                                               ▲
                              80 tokens crammed into 64 numbers!
```

At $T=10$, a 64-dim vector easily remembers 10 tokens (~99% reversal accuracy). At $T=80$, 64 floats simply cannot store 80 arbitrary tokens without loss, and accuracy collapses.

---

## 4. Code Walkthrough

1. **`implementations/rnn_lstm_from_scratch.py`** (pure Python):
   - `elman_rnn_bptt_grad_norms(T, hidden_dim, w_scale)`: Runs a forward pass storing every `h_t` (just like PyTorch autograd must cache activations for BPTT), then walks backward from `t = T` down to `1`, multiplying by `1 - h_t^2` and `W_hh^T`. With `w_scale=0.5`, `||dL/dh_1||` drops by $10^{-11}$; with `w_scale=1.8`, it explodes.
   - `lstm_cell_highway_grad_norms(T, forget_bias)`: Shows that along $c_t$, the gradient only multiplies by $f_t = \sigma(\text{forget\_bias})$, staying orders of magnitude healthier.
   - `clip_grad_norm(grads, max_norm)`: Computes global $L_2$ norm and rescales all gradients by `max_norm / total_norm` if exceeded.
2. **`implementations/seq2seq_bottleneck_pytorch.py`** (PyTorch):
   - `Seq2SeqGRU`: Passes `src` of shape `(B, T)` through `nn.GRU`, extracts only the final hidden state `h_T` of shape `(1, B, H)`, and initializes the decoder with `h_T`.
   - `run_bottleneck_experiment(seq_len)`: Trains on sequence reversal at `T = 10, 30, 80` using `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Where recurrence still wins:** Streaming on-device audio/VAD, real-time control loops, and linear-time State Space Models (**Mamba / RWKV**), where $O(1)$ memory per decoding step beats Transformer KV-cache growth.
- **Truncated BPTT:** For very long streams, detach hidden states every $K$ steps (`h = h.detach()`) to cap VRAM and prevent infinite BPTT graphs.

### Common Interview Traps
1. **Forgetting `torch.nn.utils.clip_grad_norm_`:** Recurrent models share the same $W_{hh}$ across $T$ steps, so gradient spikes happen suddenly. Always clip global norm (typically `1.0`) *after* `loss.backward()` and *before* `optimizer.step()`.
2. **Why `clip_grad_value_` is worse than `clip_grad_norm_`:** Clamping individual coordinates changes the **direction** of the gradient vector; global norm clipping preserves the exact update direction while bounding step size.

### Practice Plan
```powershell
python 06_nlp_and_sequence_models\03_rnn_lstm_and_bptt\implementations\rnn_lstm_from_scratch.py
```
(If PyTorch is installed in your environment, also run `seq2seq_bottleneck_pytorch.py`.)
Then complete `exercises/ex_01_bptt_and_bottleneck.py` and verify:
```powershell
python 06_nlp_and_sequence_models\03_rnn_lstm_and_bptt\exercises\verify_ex_01.py
```
