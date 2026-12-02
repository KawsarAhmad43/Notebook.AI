# 08.03 — Multimodal Alignment (CLIP) & Vision-Language Models (VLMs)

## First-Principles Intuition
VLMs fuse visual encoders with LLM reasoning by aligning vision-text spaces contrastively or projecting patch tokens into the LLM stream.

## Core Internals
- CLIP symmetric InfoNCE contrastive loss over image-text batch matrices.
- VLM architectures (LLaVA / Qwen-VL / Gemini): Vision Encoder -> Projector (MLP/Perceiver) -> LLM.
- Dynamic high-res AnyRes tiling for dense OCR, charts, and GUI screenshots.

## Key Equations & Mental Checks
- `L_CLIP = 0.5 * (CE(logits, I) + CE(logits^T, I))`

## Industry Context
Powers multimodal assistants, OCR/document parsing, and GUI/computer-use agents.

## Common Interview Traps
- Downsampling 2000x2000 document screenshots to 224x224, destroying small text.

## Implementation Targets
- From-scratch symmetric CLIP InfoNCE loss + AnyRes patch-tiler prototype.

## Exercises
- Ex 08.3.1: Implement symmetric InfoNCE loss in PyTorch and verify top-1 retrieval on synthetic image-text pairs.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
