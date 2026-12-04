# 14.02 — Deep Learning XAI: Grad-CAM, Integrated Gradients & Attention Rollout

## 1. What You Will Learn & Real ML Problem

In medical imaging and autonomous perception, **98% validation accuracy can hide a catastrophic "Clever Hans" shortcut.** A famous clinical example: a chest X-ray pneumonia model trained across multiple hospitals achieved near-perfect AUC on held-out test scans, then collapsed when deployed at a new clinic. Why? ICU patients (who had pneumonia more often) were scanned with portable X-ray machines that stamped a `"PORTABLE"` watermark in the top-left corner. The CNN learned to read the corner text instead of lung opacity.

You cannot catch shortcut learning from a confusion matrix. You need spatial and pixel-level attribution methods: **Grad-CAM** (for convolutional feature maps), **Integrated Gradients** (axiomatically sound pixel attributions), and **Attention Rollout** (for Vision Transformers).

---

## 2. Watch It Break (Minimal Example)

Why can't we just plot the raw input gradient $\nabla_x f(x)$ ("vanilla saliency")? Because **gradients saturate to zero in flat regions of ReLU/sigmoid**, even for pixels that caused the prediction:

```python
# Toy ReLU network: f(x) = 1.0 - max(0.0, 1.0 - (x0 + x1))
# When x0 = 0.9, x1 = 0.9: x0 + x1 = 1.8 > 1.0, so (1.0 - 1.8) is clipped to 0 by ReLU!
def f(x0, x1):
    return 1.0 - max(0.0, 1.0 - (x0 + x1))

# At (x0=0.9, x1=0.9), f(0.9, 0.9) = 1.0 (maximum prediction!).
# Perturb x0 by eps=1e-4 -> f(0.9001, 0.9) = 1.0 -> df/dx0 = 0.0!
# Perturb x1 by eps=1e-4 -> f(0.9, 0.9001) = 1.0 -> df/dx1 = 0.0!
# Vanilla gradient says BOTH pixels have ZERO importance, even though f(0, 0) = 0.0!
```

Both `x0` and `x1` are 100% responsible for pushing $f$ from $0.0$ to $1.0$, yet the local derivative at $(0.9, 0.9)$ is identically zero.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Grad-CAM (Gradient-weighted Class Activation Mapping)
Instead of differentiating all the way back to noisy input pixels, Grad-CAM stops at the **last convolutional layer** $A \in \mathbb{R}^{C \times H \times W}$, which still preserves spatial layout $(H \times W)$ while encoding high-level semantic concepts across $C$ channels.

```text
Input Image [3, 224, 224]
   |
   v  Conv Backbone
Last Conv Map A [C, H, W]  (e.g. [512, 7, 7])
   |  \
   |   \---> Global Avg Pool -> Linear -> Class Logit y^c
   |                                        |
   |<--- Backprop d(y^c)/d(A^k_{ij}) -------+
   |
   v  Spatial average per channel: alpha_k^c = (1 / HW) * sum_{i,j} d(y^c)/d(A^k_{ij})
   |
   v  Weighted sum + ReLU: L_GradCAM = ReLU( sum_k alpha_k^c * A^k )  -> [H, W]
   |
   v  Bilinear upsample to [224, 224]
```

- **Why ReLU?** We only want features that have a *positive* influence on class $c$ (features that increase $y^c$). Negative regions often belong to competing classes.
- **Concrete shape check:** If $A$ has shape `(512, 7, 7)`, `d(y^c)/dA` has shape `(512, 7, 7)`. Averaging over `(7, 7)` gives channel weights $\alpha \in \mathbb{R}^{512}$. Multiplying $\alpha_k A^k$ and summing over $k=1 \dots 512$ produces a `(7, 7)` heatmap.

### B. Integrated Gradients (IG)
Integrated Gradients fixes gradient saturation by integrating gradients along a **straight-line path** from a neutral baseline $x'$ (e.g., blurred image or mean gray) to the actual input $x$:

$$\text{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i}\, d\alpha$$

In practice, we approximate the integral with an $m$-step Riemann sum ($\alpha_k = \frac{k}{m}$ for $k=1 \dots m$, typically $m = 50 \text{ to } 300$):

$$\text{IG}_i^{\text{approx}}(x) = (x_i - x'_i) \cdot \frac{1}{m} \sum_{k=1}^{m} \frac{\partial F\left(x' + \frac{k}{m}(x - x')\right)}{\partial x_i}$$

**Why IG is gold-standard (Completeness Axiom):**
By the Fundamental Theorem of Calculus for line integrals, the attributions sum *exactly* to the output difference:
$$\sum_{i=1}^D \text{IG}_i(x) = F(x) - F(x')$$
In our "Watch It Break" example $f(x_0, x_1) = 1 - \max(0, 1 - (x_0 + x_1))$ with baseline $(0, 0)$ and input $(0.9, 0.9)$:
- For $\alpha \in [0, 0.555]$, $x' + \alpha(x - x')$ is in the active linear region where $\frac{\partial f}{\partial x_0} = \frac{\partial f}{\partial x_1} = 1$.
- For $\alpha \in (0.555, 1]$, the gradient is $0$.
- Integral $= 0.9 \times 0.555 = 0.5$ for *each* feature, summing to $0.5 + 0.5 = 1.0 = f(0.9, 0.9) - f(0, 0)$!

**The Baseline $x'$ Trap:** If you use an all-black image $x' = 0$ as baseline, then for any black pixel in $x$ ($x_i = 0$), $(x_i - x'_i) = 0$, so $\text{IG}_i(x) = 0$ **no matter how important that black object is** (e.g., a black dog or dark lesion). Always check your baseline!

### C. Why Raw Attention $\neq$ Explanation, and Attention Rollout
In a Vision Transformer (ViT), plotting the last layer's self-attention matrix $A_L$ is misleading because:
1. Residual connections ($x_{l+1} = x_l + \text{Attn}(x_l)$) carry half the information *around* the attention weights.
2. Tokens mix across layers, so layer $L$ attends to already-mixed representations.

**Attention Rollout** (Abnar & Zuidema, 2020) tracks information flow from layer $1$ to $L$ by averaging heads $\bar{A}_l$, adding the identity matrix $I$ for the residual skip connection, re-normalizing rows, and multiplying matrices across layers:

$$\tilde{A}_l = 0.5\,\bar{A}_l + 0.5\,I, \qquad R_L = \tilde{A}_L \tilde{A}_{L-1} \cdots \tilde{A}_1$$

The `[CLS]` token's row in $R_L$ gives the cumulative attention flow from every input patch to the final classification token.

---

## 4. Code Walkthrough

1. `implementations/pure_python_ig_and_gradcam.py` (zero dependencies):
   - Implements a tiny 2D Conv + ReLU + Global Average Pooling + Linear classifier in pure Python on an `8x8` grayscale image.
   - `compute_gradcam_2d(...)`: Runs forward pass saving feature maps `A`, computes exact analytical gradients `dL/dA` via backprop, averages spatially to get `alpha`, and returns `ReLU(sum_k alpha_k * A_k)`.
   - `integrated_gradients_2d(...)`: Runs $m$-step Riemann sum along `x' + alpha * (x - x')` using exact finite-difference/analytical input gradients, and verifies the Completeness axiom `|sum(IG) - (F(x) - F(x'))| < 1e-3`.
   - `attention_rollout(...)`: Computes $R_L = \prod_l (0.5 \bar{A}_l + 0.5 I)$ across transformer layers.

2. `implementations/pytorch_gradcam_ig_rollout.py` (production PyTorch):
   - `GradCAM`: Attaches `register_forward_hook` and `register_full_backward_hook` to any target `nn.Conv2d` layer, computes channel weights, ReLU heatmap, and `F.interpolate` upsampling.
   - `integrated_gradients`: Batches all $m$ interpolated images into a single `[m, C, H, W]` tensor for one fast GPU forward+backward pass via `torch.autograd.grad`.
   - `attention_rollout`: Computes batched ViT rollout across `[L, B, Heads, T, T]` attention tensors.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **Grad-CAM** is fast (1 forward + 1 backward pass) and great for coarse localization ("is the model looking at the lung or the corner watermark?"), but its spatial resolution is limited to the last conv grid (e.g., `7x7`).
- **Integrated Gradients** gives sharp pixel-level attributions and satisfies Completeness, but costs $m$ forward+backward passes (50x–200x slower) and requires careful baseline selection.
- **Sanity Checks (Adebayo et al.):** Always run a weight-randomization sanity check. If your saliency map looks the same after randomizing the final layer's weights, your method is acting like an edge detector, not explaining the model!

### Common Interview Traps
- **Trap 1:** Using an all-zero (black) baseline $x' = 0$ in Integrated Gradients when dark pixels carry the target signal—$(x_i - 0) = 0$ forces zero attribution on black pixels.
- **Trap 2:** Claiming raw ViT attention weights are a faithful explanation—they ignore residual skip connections and value vector norms.
- **Trap 3:** Forgetting `ReLU` in Grad-CAM, which mixes negative-evidence regions (supporting other classes) into the target heatmap.

### Practice Plan
1. Run the pure-Python implementation:
   `python 14_explainable_ai_and_ai_safety/02_vision_xai_gradcam_ig/implementations/pure_python_ig_and_gradcam.py`
2. Complete the 4 `TODO` functions in `exercises/ex_01_gradcam_ig_shortcut.py`.
3. Verify your solution:
   `python 14_explainable_ai_and_ai_safety/02_vision_xai_gradcam_ig/exercises/verify_ex_01.py`
