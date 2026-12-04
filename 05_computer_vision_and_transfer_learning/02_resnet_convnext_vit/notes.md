# 05.02 — ResNets, ConvNeXt & Vision Transformers (ViT)

## 1. What You Will Learn & Real ML Problem

Suppose you build a 20-layer convolutional classifier for medical X-rays, expecting it to beat your 10-layer baseline. Instead, **both training loss and validation accuracy get worse**. It is not overfitting—the 20-layer network cannot even fit the training set as well as the 10-layer one!

Why? Without skip connections, gradients and identity mappings decay through 20 nonlinear layers. ResNets solved this with a simple additive gradient highway (`y = x + F(x)`). Years later, Vision Transformers (ViTs) replaced local `3x3` convolutions with global patch self-attention, and ConvNeXt modernized CNNs using ViT design choices (`7x7` depthwise convs, LayerNorm, GELU, inverted bottlenecks).

In this lesson, you will master:
- Why **Pre-activation ResNets** create an unimpeded gradient highway from loss to layer 1.
- How **ConvNeXt** bridges CNNs and Transformers (`7x7` depthwise + `1x1` inverted bottleneck).
- How **ViT** turns an image `(B, 3, 224, 224)` into a sequence of patch tokens `(B, N, D)` using a single strided `Conv2d`.
- Why pure ViTs fail on small datasets (`1,000` images) without pretraining, and when to choose ConvNeXt vs ViT.

---

## 2. Watch It Break (Minimal Example)

Watch what happens to the gradient at layer 1 when you stack 20 plain `3x3` conv layers without skip connections:

```python
import torch
import torch.nn as nn

# 20-layer PlainNet (no skip connections)
layers = []
for i in range(20):
    layers.extend([nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU()])
plain_net = nn.Sequential(*layers)

x = torch.randn(4, 64, 32, 32, requires_grad=True)
loss = plain_net(x).pow(2).mean()
loss.backward()

# First-layer weight gradient collapses toward zero as depth grows
print("Layer 0 grad norm:", plain_net[0].weight.grad.norm().item())
# Typical output: ~1e-5 to 1e-7 (vanishing) vs ~1e-1 in a 20-layer ResNet
```

**Why it broke:**
During backpropagation, the gradient passes through 20 ReLU masks (each zeroing ~50% of activations) and 20 Jacobian matrix multiplications. Even with BatchNorm stabilizing forward variance, the backward signal attenuates exponentially with depth, leaving early edge detectors starved of updates.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Pre-Activation ResNet Gradient Highway

In a standard residual block, `y = ReLU(x + F(x))` still puts a ReLU on the main skip path.
In a **Pre-Activation ResNet** (He et al., 2016), normalization and activation move *inside* the residual branch:

```
x_l ──────────────────────────────────────────(+)──> x_{l+1}
     |                                         ^
     └─> BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv3x3 ─┘
```

Mathematically, across `L` blocks:
```
x_L = x_l + sum_{i=l}^{L-1} F(x_i, W_i)
```
Taking the gradient with respect to `x_l`:
```
dLoss / dx_l = (dLoss / dx_L) * (1 + d/dx_l sum F(x_i, W_i))
```
That **`1`** in `(1 + ...)` means the loss gradient travels straight back to `x_l` **unattenuated**, regardless of how small the weights in `F` are!

---

### B. ConvNeXt: Modernizing the CNN

ConvNeXt (2022) took a ResNet-50 and applied ViT's macro and micro design choices:
1. **Patchify stem:** `4x4` conv with `stride=4` (instead of `7x7` stride 2 + maxpool).
2. **`7x7` Depthwise Conv:** Wide spatial receptive field (`groups=C`) at low FLOPs.
3. **LayerNorm + Channels-Last:** Permute `(B, C, H, W)` -> `(B, H, W, C)`, apply `LayerNorm(C)`, then run two `1x1` linear layers.
4. **Inverted Bottleneck (`C -> 4C -> C`) + GELU:** Mirrors a Transformer FFN block (`MLP ratio = 4`).
5. **LayerScale (`gamma`):** Learnable per-channel vector initialized to `1e-6` multiplying the residual branch for training stability at depth.

---

### C. Vision Transformer (ViT) Patchification & Tokens

A ViT treats an image like a sentence of `16x16` word patches.
Instead of manually slicing the image with `unfold`, PyTorch implements patch embedding as a single **strided convolution**:

```
Image: (B, 3, 224, 224)
   |
   |  Conv2d(in=3, out=D=768, kernel_size=P=16, stride=P=16)
   v
Grid:  (B, 768, 14, 14)       <-- 14 = 224 / 16
   |
   |  Flatten spatial dims (14*14 = 196) & transpose
   v
Patch Tokens: (B, 196, 768)
   |
   |  Prepend learnable [CLS] token (1, 1, 768) -> (B, 197, 768)
   |  Add learnable Positional Embeddings (1, 197, 768)
   v
Transformer Encoder (L blocks of Multi-Head Self-Attention + MLP)
```

**Key formula:**
```
Number of patch tokens N = (H / P) * (W / P)
```
For `224x224` with patch size `P=16`: `N = (224/16) * (224/16) = 14 * 14 = 196` tokens.
**`[CLS]` vs Global Average Pooling (GAP):**
Original ViT prepends a `[CLS]` token and classifies from its final hidden state. Modern ViTs (e.g., SigLIP, ConvNeXt-style heads) often drop `[CLS]` and use **GAP** (averaging all `196` patch tokens) or attention pooling, which is more translation-friendly.

**Inductive Bias vs Data Scale:**
- **CNNs** bake in *locality* and *translation equivariance* (`3x3` sliding weights). On small datasets (e.g., 1,000–10,000 images), CNNs generalize much better.
- **ViTs** have almost *no spatial inductive bias*—every patch attends to every other patch from layer 1. They must *learn* 2D spatial structure from data, so they underperform ResNets on small datasets unless pretrained on massive corpora (ImageNet-21k, JFT, WebLI) or regularized heavily (DeiT: RandAugment, Mixup, CutMix).

---

## 4. Code Walkthrough

1. [`implementations/plain_vs_resnet_grad_norm.py`](implementations/plain_vs_resnet_grad_norm.py):
   - `PlainBlock` vs `PreActResBlock`: Both have two `3x3` convs + BatchNorm + ReLU, but `PreActResBlock` adds the identity shortcut `x + out`.
   - `build_20_layer_net(use_residual=...)`: Builds a 3-stage CIFAR-10 style network (`3 -> 16 -> 32 -> 64`, 3 blocks per stage = 18 convs + stem + head = 20 layers).
   - `measure_grad_norms()`: Runs one forward/backward pass and prints the L2 gradient norm of the very first `conv1` layer and the mean gradient norm across all layers.

2. [`implementations/convnext_and_vit_patchifier.py`](implementations/convnext_and_vit_patchifier.py):
   - `ConvNeXtBlock`: Implements `7x7` depthwise conv -> permute to `(B, H, W, C)` -> `LayerNorm` -> `Linear(C, 4C)` -> `GELU` -> `Linear(4C, C)` -> `LayerScale` -> permute back + residual add.
   - `ViTPatchEmbed`: Implements `Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)`, flattens `(H/P)*(W/P)`, prepends `[CLS]`, and adds positional embeddings.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Interview Traps
1. **Trap: "Let's fine-tune a ViT-Base from scratch on our 1,200-image defect dataset."**
   - *Reality:* Without ImageNet/CLIP/DINOv2 pretraining, a ViT-Base (86M params, zero spatial inductive bias) will overfit or fail to converge on 1,200 images. Either use a **pretrained ViT** (SigLIP/DINOv2) or a **ConvNeXt-Tiny / ResNet-34** with strong augmentation.
2. **Trap: "What happens if you feed a `448x448` image into a ViT pretrained at `224x224`?"**
   - *Reality:* The `Conv2d` patchifier works at any resolution divisible by `P=16`, producing `28 * 28 = 784` tokens instead of `196`. However, the **positional embedding** has shape `(1, 197, 768)` and will crash with a shape mismatch unless you **bicubic-interpolate** the `14x14` positional grid to `28x28`!
3. **Trap: "Why does ConvNeXt use `LayerNorm` instead of `BatchNorm`?"**
   - *Reality:* BatchNorm depends on batch statistics (which break at small batch sizes like `B=2` in object detection or vary across GPUs). LayerNorm normalizes per-token across channels, making it batch-size independent and cleaner for distributed training.

### Practice Plan
1. Run the gradient norm experiment and ConvNeXt/ViT demos:
   ```bash
   python 05_computer_vision_and_transfer_learning/02_resnet_convnext_vit/implementations/plain_vs_resnet_grad_norm.py
   python 05_computer_vision_and_transfer_learning/02_resnet_convnext_vit/implementations/convnext_and_vit_patchifier.py
   ```
2. Complete `exercises/ex_01_resnet_vs_plainnet.py` and verify with:
   ```bash
   python 05_computer_vision_and_transfer_learning/02_resnet_convnext_vit/exercises/verify_ex_01.py
   ```
