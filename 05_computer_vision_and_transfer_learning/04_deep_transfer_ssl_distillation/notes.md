# 05.04 — Deep Transfer Learning, Contrastive SSL & Knowledge Distillation

## 1. What You Will Learn & Real ML Problem

You are hired to build a skin-lesion classifier with only `2,500` labeled dermatology images. You download a pretrained ImageNet/DINOv2 backbone, attach a randomly initialized linear head, and unfreeze the entire network with `lr = 1e-3` using AdamW. Within 2 epochs, validation accuracy drops below a simple linear probe!

Why? On step 1, your random classification head produces huge, noisy gradients that propagate backward into the pretrained backbone and **shatter** the carefully learned edge and texture filters (catastrophic forgetting).

Meanwhile, in production, your best model might be a 300M-parameter ViT-Large trained via Self-Supervised Learning (DINOv2 / SimCLR / MAE)—far too slow for a mobile app. You need **Knowledge Distillation** to compress its dark knowledge into a tiny 3M-parameter CNN.

In this lesson, you will master:
- **Linear Probe vs. Gradual Unfreezing vs. Differential Learning Rates** (and why `lr_backbone = 0.01 * lr_head` protects pretrained features).
- **Self-Supervised Learning (SSL):** SimCLR (InfoNCE & collapse prevention), DINO (self-distillation), and MAE (75% patch masking).
- **Knowledge Distillation:** Why temperature `T` softens logits and why the **`T^2` gradient scaling factor** is mandatory.

---

## 2. Watch It Break (Minimal Example)

Watch what happens when you forget the `T^2` factor in Knowledge Distillation (`L_KD`) at high temperature `T=4.0`:

```python
import torch
import torch.nn.functional as F

teacher_logits = torch.tensor([[4.0, 1.0, 0.5]])
student_logits = torch.tensor([[2.0, 1.5, 0.5]], requires_grad=True)

T = 4.0
p_t = F.softmax(teacher_logits / T, dim=-1)
log_p_s = F.log_softmax(student_logits / T, dim=-1)

# BUG: Missing (T ** 2) multiplier!
loss_broken = F.kl_div(log_p_s, p_t, reduction="batchmean")
loss_broken.backward()
print("Grad norm WITHOUT T^2:", student_logits.grad.norm().item())
# Grad norm is shrunk by 1 / T^2 = 1 / 16 (16x weaker than intended)!
```

**Why it broke:**
When you divide logits by `T`, the derivative of `softmax(z / T)` with respect to `z` picks up a `1 / T` factor for both `log_p_s` and `p_t`, shrinking the gradient magnitude by **`1 / T^2`**. Without multiplying the KL loss by `T^2`, raising temperature `T` silently turns off your distillation signal relative to the cross-entropy loss!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Deep Transfer Learning: Protecting Pretrained Features

```
Step 1: Warmup Head (Linear Probe)
  [ Frozen Backbone ] ---> [ Trainable Head (lr = 1e-3) ]
  (Random head aligns with backbone features without corrupting them)

Step 2: Gradual Unfreezing + Differential LRs
  [ Early Backbone (lr = 1e-5) ] -> [ Late Backbone (lr = 1e-4) ] -> [ Head (lr = 1e-3) ]
```

- **Linear Probe:** Freeze backbone (`requires_grad=False`), train only the head. Fast, zero overfitting, but cannot adapt to new domains (e.g., X-rays or satellite imagery).
- **Differential Learning Rates:** Assign smaller LRs to earlier layers (`1e-5` for general Gabor edges, `1e-4` for high-level semantic blocks, `1e-3` for the task head).
- **BatchNorm Gotcha:** When fine-tuning on tiny batches (`B <= 4`), keep `BatchNorm` layers in `.eval()` mode (frozen running mean/var) or switch to `LayerNorm`/`GroupNorm` so noisy batch stats do not corrupt features.

---

### B. Contrastive SSL: SimCLR, DINO & MAE

Labeling millions of images is expensive. Self-Supervised Learning creates training signals from raw images alone:

1. **SimCLR (InfoNCE Loss):**
   Take an image `x`, create two random augmented views (`x_i`, `x_j`: crop, color jitter, blur). Pass both through encoder + projection MLP to get L2-normalized embeddings `z_i, z_j`.
   ```
   InfoNCE(i, j) = -log( exp(sim(z_i, z_j) / tau) / sum_{k != i} exp(sim(z_i, z_k) / tau) )
   ```
   - **Collapse prevention:** Without negative pairs (`z_k`), the encoder could output a constant vector `[1, 0, 0, ...]` for every image (`loss = 0`). Negative pairs push different images apart. Requires large batch sizes (e.g., `4096`) or a momentum queue (MoCo).

2. **DINO (Self-Distillation with No Labels):**
   No negative pairs needed! A **student** sees local + global crops; an **EMA teacher** (exponential moving average of student weights) sees only global crops. Collapse is prevented by **centering** (subtracting running mean of teacher logits) and **sharpening** (low teacher temperature).

3. **MAE (Masked Autoencoders):**
   Split image into `16x16` patches, **randomly mask 75%** of patches, run the ViT encoder *only* on the remaining **25% visible patches** (4x faster!), then use a tiny decoder to reconstruct raw pixels of the masked 75%.

---

### C. Knowledge Distillation (Teacher -> Student)

A hard one-hot label `[1, 0, 0]` only says "this is a cat." A trained teacher's soft probabilities at temperature `T=4` say `[0.70 cat, 0.25 lynx, 0.05 dog]`—revealing **which classes look similar** (dark knowledge).

```
L_KD = (1 - alpha) * CE(y_true, p_student) + alpha * (T^2) * KL(p_teacher^T || p_student^T)
```
Where:
- `p_teacher^T = softmax(z_teacher / T)`
- `p_student^T = softmax(z_student / T)`
- `T^2` restores gradient scale so `alpha` stays invariant when tuning `T`.

---

## 4. Code Walkthrough

1. [`implementations/transfer_and_kd_pipeline.py`](implementations/transfer_and_kd_pipeline.py):
   - `build_differential_optimizer(model, base_lr, head_mult)`: Splits parameters into backbone vs head groups with different learning rates and weight decay.
   - `distillation_loss(student_logits, teacher_logits, targets, T, alpha)`: Computes `(1 - alpha) * CE + alpha * (T**2) * KL_div` with `log_target=False`.
   - `run_kd_demo()`: Distills a 6-layer Teacher CNN into a 2-layer Student CNN on synthetic classification data and verifies student loss drops.

2. [`implementations/simclr_infonce_and_mae.py`](implementations/simclr_infonce_and_mae.py):
   - `info_nce_loss(z1, z2, temperature)`: L2-normalizes `(B, D)` views, concatenates to `(2B, D)`, masks out self-similarity on the diagonal, and applies `F.cross_entropy` against positive pair indices.
   - `mae_random_masking(x, mask_ratio=0.75)`: Randomly shuffles `N` patch tokens per image and keeps only `N * (1 - mask_ratio)` visible tokens, returning `(x_visible, mask, ids_restore)`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Interview Traps
1. **Trap: "Why not use SimCLR with batch size 16?"**
   - *Reality:* SimCLR relies on in-batch negatives (`2B - 2` negatives per sample). At `B=16`, there are only `30` negatives, so the contrastive task is trivial and representations collapse/underfit. Use **MoCo** (memory bank), **DINO** (no negatives needed), or **MAE** for small-batch SSL.
2. **Trap: "Why does MAE mask 75% of an image when BERT masks only 15% of text?"**
   - *Reality:* Images have huge spatial redundancy—a masked `16x16` patch can be trivially copied from its neighbor at 15% masking. At 75% masking, the model cannot rely on local interpolation and must learn semantic object structure.
3. **Trap: "Should the teacher be updated during Knowledge Distillation?"**
   - *Reality:* In offline KD, the teacher is **frozen** (`model.eval()` + `torch.no_grad()`). In self-distillation (DINO), the teacher is an **EMA** of the student, never updated by backprop.

### Practice Plan
1. Run both implementation scripts:
   ```bash
   python 05_computer_vision_and_transfer_learning/04_deep_transfer_ssl_distillation/implementations/transfer_and_kd_pipeline.py
   python 05_computer_vision_and_transfer_learning/04_deep_transfer_ssl_distillation/implementations/simclr_infonce_and_mae.py
   ```
2. Complete `exercises/ex_01_transfer_and_kd.py` and verify with:
   ```bash
   python 05_computer_vision_and_transfer_learning/04_deep_transfer_ssl_distillation/exercises/verify_ex_01.py
   ```
