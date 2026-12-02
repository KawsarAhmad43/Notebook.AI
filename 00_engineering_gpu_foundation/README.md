# Phase 00: ML Engineering, Tensor Memory & GPU Architecture

> Think in contiguous memory, SIMD vectorization, tensor strides, async CUDA queues, GPU roofline bounds, and custom Triton kernels.

## Topics / Chapters

### [00.01 — Reproducible Environments, Configs & Experiment Science](./01_reproducible_setup/index.html)
- **Intuition:** ML bugs hide behind mutable notebooks and unseeded randomness. Reproducibility turns experiments into verifiable engineering.
- **Industry:** Every frontier lab logs git commit SHA, config hash, and seed before step 0.
- **Exercises:** 1 tasks in `./01_reproducible_setup/exercises/`

### [00.02 — NumPy Memory Layout, Strides, Broadcasting & einsum](./02_numpy_vectorization_strides/index.html)
- **Intuition:** Python loops interpret bytecode per element. Vectorized ops push execution into contiguous C/SIMD loops for 50x-500x speedups.
- **Industry:** Careless 3D broadcasting silently OOMs production batch jobs.
- **Exercises:** 2 tasks in `./02_numpy_vectorization_strides/exercises/`

### [00.03 — PyTorch Storage Internals, Async CUDA & Profiling](./03_pytorch_internals_and_profiling/index.html)
- **Intuition:** Calling .item() or moving unpinned tensors inside a training step stalls a $30k GPU waiting on the CPU.
- **Industry:** First diagnostic at Google/Meta when GPU utilization drops below 85%: inspect a profiler trace.
- **Exercises:** 2 tasks in `./03_pytorch_internals_and_profiling/exercises/`

### [00.04 — GPU Hardware (HBM/SRAM, Roofline) & Custom Triton Kernels](./04_gpu_architecture_and_triton/index.html)
- **Intuition:** Knowing FLOPs alone is wrong: modern AI kernels are mostly bottlenecked by HBM memory bandwidth, not math units.
- **Industry:** DeepMind, OpenAI, and NVIDIA rely on Triton kernels for custom norms, FlashAttention variants, and quantized matmuls.
- **Exercises:** 2 tasks in `./04_gpu_architecture_and_triton/exercises/`
