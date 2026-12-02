# 15.01 — Distributed Training: DDP, FSDP/ZeRO & 3D Parallelism

## First-Principles Intuition
70B AdamW training needs ~1.1TB of state; scaling demands sharding across GPUs while overlapping communication with compute.

## Core Internals
- DDP: Ring-AllReduce gradient averaging overlapped with backward pass.
- ZeRO / FSDP: Stage 1 (optimizer), Stage 2 (+ grads), Stage 3 (+ params) exact per-GPU VRAM math.
- Tensor Parallelism (Megatron column/row splits over NVLink) + Pipeline Parallelism (1F1B bubble minimization).

## Key Equations & Mental Checks
- `VRAM_AdamW_BF16 ~ 16 bytes/param (2w + 2g + 4m + 4v + 4fp32_w)`

## Industry Context
Foundational infrastructure interview topic for large-model engineering.

## Common Interview Traps
- Running Tensor Parallelism across slow Ethernet nodes instead of fast intra-node NVLink.

## Implementation Targets
- DDP torchrun script + DDP vs ZeRO-1/2/3/TP VRAM & comm estimator.

## Exercises
- Ex 15.1.1: Build an exact distributed VRAM calculator for 7B/70B models and execute a local DDP training run.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
