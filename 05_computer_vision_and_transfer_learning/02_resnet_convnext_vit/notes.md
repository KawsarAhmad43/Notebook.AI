# 05.02 — ResNets, ConvNeXt & Vision Transformers (ViT)

## First-Principles Intuition
Skip connections fixed gradient collapse in deep CNNs; ViTs replaced local convolutions with global patch attention.

## Core Internals
- Pre-activation ResNet gradient highway.
- ConvNeXt (7x7 depthwise, LayerNorm, GELU, inverted bottleneck).
- ViT: strided Conv2d patchification, [CLS] vs GAP, 2D positional embeddings, inductive bias vs data scale.

## Key Equations & Mental Checks
- `Patch tokens N = (H/P) * (W/P)`

## Industry Context
SigLIP, EVA-CLIP, and DINOv2 ViTs serve as the standard visual encoders in multimodal AI.

## Common Interview Traps
- Fine-tuning a pure ViT on 1,000 images from scratch without pretraining or heavy augmentation.

## Implementation Targets
- 20-layer PlainNet vs ResNet gradient norm experiment + ViT Patchifier.

## Exercises
- Ex 05.2.1: Compare first-layer gradient norms of 20-layer PlainNet vs ResNet on CIFAR-10.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
