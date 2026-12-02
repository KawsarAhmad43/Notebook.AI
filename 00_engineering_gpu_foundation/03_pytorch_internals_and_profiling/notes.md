# 00.03 — PyTorch Storage Internals, Async CUDA & Profiling

## First-Principles Intuition
Calling .item() or moving unpinned tensors inside a training step stalls a $30k GPU waiting on the CPU.

## Core Internals
- Tensor views over shared raw Storage; view() vs reshape() vs contiguous().
- PCIe host-to-device bottleneck, pin_memory=True, non_blocking=True.
- Async CUDA kernel queue and hidden sync points (.item(), print, .cpu()).
- torch.profiler traces separating CPU, memory-bandwidth, and compute bottlenecks.

## Key Equations & Mental Checks
- `T_step = max(T_cpu_prep, T_pcie_xfer, T_gpu_compute)`

## Industry Context
First diagnostic at Google/Meta when GPU utilization drops below 85%: inspect a profiler trace.

## Common Interview Traps
- Calling loss.item() on every batch step forces CPU-GPU synchronization and wrecks throughput.

## Implementation Targets
- Stride inspector script + profiled PyTorch loop removing async stalls.

## Exercises
- Ex 00.3.1: Predict exact stride() and is_contiguous() after slice+transpose before running; fix broken view().
- Ex 00.3.2: Eliminate sync stalls in a slow training loop for 5x+ speedup.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
