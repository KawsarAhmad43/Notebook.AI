# 00.04 — GPU Hardware (HBM/SRAM, Roofline) & Custom Triton Kernels

## First-Principles Intuition
Knowing FLOPs alone is wrong: modern AI kernels are mostly bottlenecked by HBM memory bandwidth, not math units.

## Core Internals
- GPU hierarchy: SMs, Warps (32 threads), Tensor Cores, Registers, Shared SRAM (~20TB/s) vs HBM (~3TB/s).
- Roofline Model: Arithmetic Intensity = FLOPs / Bytes moved from HBM.
- Kernel fusion rationale: fusing Softmax/RMSNorm cuts HBM round-trips 3x-5x.
- Writing blocked/tiled GPU kernels in OpenAI Triton (program_id, tl.load, tl.store).

## Key Equations & Mental Checks
- `Arithmetic Intensity I = FLOPs / Bytes_HBM`
- `Achievable Perf = min(Peak_FLOPs, I * BW_HBM)`

## Industry Context
DeepMind, OpenAI, and NVIDIA rely on Triton kernels for custom norms, FlashAttention variants, and quantized matmuls.

## Common Interview Traps
- Thinking a kernel with fewer FLOPs is automatically faster even if it adds extra HBM reads/writes.

## Implementation Targets
- Roofline calculator script + Triton (or CPU-simulated tiled) fused Softmax kernel.

## Exercises
- Ex 00.4.1: Compute arithmetic intensity for matmul (M=N=K=4096) vs elementwise ReLU and classify compute vs memory bound.
- Ex 00.4.2: Implement a tiled fused Softmax kernel and verify numerical parity with torch.softmax.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
