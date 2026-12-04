# 00.03 — PyTorch Storage Internals, Async CUDA & Profiling

## 1. What You Will Learn & Real ML Problem
You spin up an expensive GPU to train a model, check `nvidia-smi`, and see **18% GPU utilization**. Each epoch takes 4x longer than expected. Your math is tiny, so why is the GPU sitting idle?

Because in PyTorch, **the CPU and GPU are two separate computers connected over a slow PCIe cable**. If you call `loss.item()` or `print(loss)` on every batch, or forget `pin_memory=True` and `non_blocking=True`, you force the $30,000 GPU to stop and wait for the CPU on every single step.

Today you will learn how PyTorch separates `Tensor` metadata from raw `Storage`, why `view()` crashes after `transpose()`, how the async CUDA queue works, and how to use `torch.profiler` to spot CPU, PCIe, and GPU bottlenecks.

---

## 2. Watch It Break (Minimal Example)
```python
import torch

# Bug 1: Broken view() after slice + transpose
x = torch.arange(24).reshape(2, 3, 4)
y = x[:, :, 1:3].transpose(0, 1)  # shape=(3, 2, 2), stride=(4, 12, 1)
z = y.view(-1)                    # RuntimeError: view size is not compatible...

# Bug 2: Hidden CPU-GPU sync stall inside the training loop
for xb, yb in dataloader:         # pin_memory=False (default!)
    xb, yb = xb.cuda(), yb.cuda() # Blocking copy over PCIe
    loss = model(xb, yb)
    loss.backward()
    optimizer.step()
    print(f"loss={loss.item()}")  # DRAINS THE ENTIRE GPU QUEUE EVERY STEP!
```

Bug 1 crashes immediately because `y` is non-contiguous. Bug 2 silently ruins throughput by turning an asynchronous pipeline into a stop-and-go traffic jam.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. `Storage` vs. `Tensor` Views (`view()` vs. `reshape()` vs. `contiguous()`)
Every PyTorch `Tensor` is a lightweight header pointing to a flat 1D buffer called `UntypedStorage`:

```text
TensorView (metadata)               Raw UntypedStorage (1D buffer)
  shape:   (3, 2, 2)       ───►     [0, 1, 2, 3, 4, 5, ..., 23]
  stride:  (4, 12, 1)
  offset:  1
```

Trace `x = torch.arange(24).reshape(2, 3, 4)` step by step:
1. Initial `x`: `shape = (2, 3, 4)`, `stride = (12, 4, 1)`, `offset = 0`. Walking backward from the last axis: `1 == 1`, `4 == 4`, `12 == 3 * 4`. So `is_contiguous() == True`.
2. Slice `x[:, :, 1:3]`: `shape = (2, 3, 2)`, `stride = (12, 4, 1)`, `offset = 1`. Notice `stride[1] = 4`, which does **not** equal `shape[2] * stride[2] = 2 * 1 = 2`! Already non-contiguous, zero bytes copied.
3. `.transpose(0, 1)`: swaps axis 0 and 1 -> `shape = (3, 2, 2)`, `stride = (4, 12, 1)`, `offset = 1`. Still shares the exact same `Storage`!

Now compare the three reshaping methods:
- **`.view(new_shape)`**: Requires a contiguous stride pattern. Returns a zero-copy view or **throws `RuntimeError`**.
- **`.contiguous()`**: If already contiguous, returns `self` (no-op). Otherwise, **allocates a brand-new `Storage`** and copies elements into standard row-major order.
- **`.reshape(new_shape)`**: Calls `.view()` if possible, or silently calls `.contiguous().view()` if not. Convenient, but hides memory allocations!

### B. PCIe Bottleneck, `pin_memory=True`, and `non_blocking=True`
Host (CPU) RAM is **pageable** by default—the OS can swap pages to disk or move them. A GPU's DMA (Direct Memory Access) engine cannot safely read pageable RAM directly, so PyTorch must first copy your batch into a temporary **pinned (page-locked)** staging buffer on the CPU, and *then* send it over PCIe to the GPU.

- **`DataLoader(..., pin_memory=True)`**: Allocates batches directly in page-locked RAM, cutting out the extra CPU staging copy.
- **`.to(device, non_blocking=True)`**: Tells the CPU to hand the DMA copy to the GPU copy engine and return **immediately**, without waiting for the transfer to finish.

### C. Async CUDA Queue & Hidden Sync Points
When you run `y = model(x)` in PyTorch, **the CPU does not run the math**. The CPU just drops a tiny command ("launch GEMM kernel") into the **CUDA Stream** queue in ~5 microseconds and immediately moves to the next Python line.

```text
Stalled (sync every step via .item()):
  Step 1: [CPU prep] -> [PCIe copy] -> [GPU compute] -> [SYNC!]
  Step 2:                                                     [CPU prep] -> [PCIe] -> [GPU]
  T_step = T_cpu_prep + T_pcie_xfer + T_gpu_compute

Async Pipeline (pin_memory + non_blocking + deferred logging):
  CPU:    [Step 1 prep][Step 2 prep][Step 3 prep]
  PCIe:               [Step 1 xfer][Step 2 xfer][Step 3 xfer]
  GPU:                            [Step 1 comp][Step 2 comp][Step 3 comp]
  T_step = max(T_cpu_prep, T_pcie_xfer, T_gpu_compute)
```

Anything that forces the CPU to read a concrete GPU value drains the entire queue and kills overlap:
- `loss.item()`
- `print(tensor)`
- `tensor.cpu()` or `tensor.numpy()`
- `if tensor > 0:` (Python branch on a GPU scalar!)

**The Fix:** Accumulate `running_loss += loss.detach()` on the GPU, and call `.item()` only once every 50–100 steps (or at the end of the epoch).

### D. `torch.profiler`: Separating CPU, Memory, and Compute
When GPU utilization drops below 85% at Google/Meta, the first diagnostic is capturing a trace with `torch.profiler.profile(...)`. It shows two timelines side by side:
1. **CPU thread:** If the CPU has huge gaps or `DataLoader` dominates, you are **CPU/input-bound**.
2. **CUDA stream:** If kernels have big empty gaps between them, you have **sync stalls** or **CPU launch overhead**. If kernels are packed back-to-back, check whether they are **memory-bandwidth-bound** or **compute-bound** (Topic 00.04!).

---

## 4. Code Walkthrough (`implementations/`)
1. **`implementations/storage_and_async_sim.py` (From-Scratch, Zero Dependencies):**
   - `RawStorage` assigns a unique `id` to each 1D buffer so you can verify when two tensors share memory.
   - `TensorView` implements `is_contiguous()`, `transpose()`, `slice_axis()`, `contiguous()`, `view()`, and `reshape()` using exact stride arithmetic.
   - `simulate_training_epoch(...)` models `T_step = sum` (stalled + unpinned) vs `T_step = max` (async + pinned).
2. **`implementations/pytorch_profiling_pipeline.py` (Production PyTorch):**
   - `inspect_tensor_storage()` prints live `untyped_storage().data_ptr()` and `stride()` before and after `.contiguous()`.
   - `benchmark_training_loops()` compares a stalled loop (`.item()` every step, `pin_memory=False`) against an async loop (`pin_memory=True`, `non_blocking=True`, `loss.detach()`).
   - `run_profiler_demo()` captures CPU/CUDA op timings using `torch.profiler`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Calling `loss.item()` every batch:** The #1 silent throughput killer in beginner PyTorch code. Always keep running metrics on-device (`loss.detach()`) and sync periodically.
2. **Overusing `pin_memory=True` on low-RAM machines:** Pinned memory cannot be paged out by the OS. Pinning huge datasets on a small-RAM CPU host can trigger Linux OOM-killer. Pin only the DataLoader's active batch buffer.
3. **`view()` vs `reshape()` in `torch.compile`:** Prefer `.reshape()` when writing general modules so non-contiguous inputs don't crash, but know where `.contiguous()` copies happen in hot loops.

### Run & Practice Commands
```powershell
# 1. Run the from-scratch storage & async pipeline simulator
python 00_engineering_gpu_foundation/03_pytorch_internals_and_profiling/implementations/storage_and_async_sim.py

# 2. Run the production PyTorch & profiler script (requires torch)
python 00_engineering_gpu_foundation/03_pytorch_internals_and_profiling/implementations/pytorch_profiling_pipeline.py

# 3. Complete exercises/ex_01_strides_and_async_stalls.py, then verify:
python 00_engineering_gpu_foundation/03_pytorch_internals_and_profiling/exercises/verify_ex_01.py
```
