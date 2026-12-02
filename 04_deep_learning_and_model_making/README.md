# Phase 04: Deep Learning Core & Custom Model Making

> Build an Autograd engine from scratch, design custom nn.Module architectures, master Kaiming/muP scaling, AdamW, Norms, AMP, and torch.compile.

## Topics / Chapters

### [04.01 — Computation Graphs & Reverse-Mode Autograd Engine](./01_autograd_from_scratch/index.html)
- **Intuition:** Backpropagation is reverse-mode AD over a dynamic DAG caching forward activations.
- **Industry:** Understanding autograd underpins custom CUDA/Triton backwards and gradient checkpointing.
- **Exercises:** 1 tasks in `./01_autograd_from_scratch/exercises/`

### [04.02 — Custom nn.Module Design, Activations, Init & muP Scaling](./02_custom_architectures_and_init/index.html)
- **Intuition:** Bad initialization collapses or explodes signals; Maximal Update Parametrization (muP) lets hyperparameters transfer from 50M to 70B models.
- **Industry:** Frontier labs use muP so they can tune LR on a cheap 40M proxy model and transfer directly to multi-billion scale.
- **Exercises:** 1 tasks in `./02_custom_architectures_and_init/exercises/`

### [04.03 — SGD+Momentum, Adam, AdamW & LR Schedules](./03_optimizers_and_lr_schedules/index.html)
- **Intuition:** Adaptive moment scaling navigates ravines; decoupled weight decay (AdamW) fixes L2 shrinkage interaction with adaptive denominators.
- **Industry:** AdamW + Warmup + Cosine/WSD + grad clip 1.0 drives nearly all modern large-scale training.
- **Exercises:** 1 tasks in `./03_optimizers_and_lr_schedules/exercises/`

### [04.04 — BatchNorm vs LayerNorm vs RMSNorm, Dropout & Clipping](./04_normalization_and_regularization/index.html)
- **Intuition:** Normalization choice dictates batch independence, sequence compatibility, and fused kernel speed.
- **Industry:** LLM architectures standardized on Pre-RMSNorm; knowing exact normalized tensor axes is an interview staple.
- **Exercises:** 1 tasks in `./04_normalization_and_regularization/exercises/`

### [04.05 — FP16 vs BF16, AMP, Gradient Checkpointing & torch.compile](./05_mixed_precision_and_compile/index.html)
- **Intuition:** BF16 doubles speed and halves activation VRAM without FP16 underflow headaches; activation checkpointing trades 33% compute for huge VRAM savings.
- **Industry:** Every production DL training stack relies on BF16 + Checkpointing + torch.compile.
- **Exercises:** 1 tasks in `./05_mixed_precision_and_compile/exercises/`
