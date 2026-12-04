# 15.01 — Distributed Training: DDP, FSDP/ZeRO & 3D Parallelism

## 1. What You Will Learn & Real ML Problem

Suppose your team needs to fine-tune or pre-train a **7B** or **70B** parameter Transformer using **AdamW** in **BF16 mixed precision** on **80 GB H100 GPUs**.

You might think: "7B parameters at 2 bytes each (BF16) is only 14 GB. That easily fits on one 80 GB GPU!"

It does not. During training, you do not just store the model weights. You store:
- BF16 weights (`2 bytes/param`)
- BF16 gradients (`2 bytes/param`)
- FP32 master copy of weights (`4 bytes/param`, needed so small gradient updates do not underflow in BF16)
- FP32 AdamW first moment `m` (`4 bytes/param`)
- FP32 AdamW second moment `v` (`4 bytes/param`)

That is **16 bytes per parameter** before counting a single activation tensor:
- **7B model:** `7e9 * 16 bytes = 112 GB` -> **OOM on a single 80 GB H100.**
- **70B model:** `70e9 * 16 bytes = 1,120 GB (~1.12 TB)` -> Needs **at least 14 H100s** just to hold the static model states, plus extra GPUs for activations and batch throughput.

In this lesson, you will learn how **DDP**, **ZeRO / FSDP (Stages 1, 2, 3)**, **Tensor Parallelism (TP)**, and **Pipeline Parallelism (PP)** split memory and communication across GPUs so you can size clusters accurately and avoid catastrophic network bottlenecks.

---

## 2. Watch It Break (Minimal Example)

Two classic mistakes happen when engineers scale beyond one GPU:

```python
import torch
import torch.nn as nn

# MISTAKE 1: Naive single-GPU AdamW on a 7B model (~112 GB static state)
model = load_7b_bf16_model().cuda()          # 14 GB
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss = model(batch.cuda()).loss
loss.backward()                               # +14 GB grads
optimizer.step()                              # +84 GB FP32 master + m + v -> CUDA OOM!

# MISTAKE 2: Using legacy nn.DataParallel instead of DistributedDataParallel (DDP)
model = nn.DataParallel(model)                # Single Python process!
# GPU 0 becomes a traffic jam: scatters inputs, gathers outputs, computes loss,
# and synchronizes gradients through Python's GIL on every single step.
```

**Why it breaks:**
1. **Static state explosion:** `optimizer.step()` lazily allocates FP32 `m` and `v` states (8 bytes/param) plus FP32 master weights if using mixed precision, blowing past 80 GB.
2. **DataParallel bottleneck:** `nn.DataParallel` runs in one process, saturates GPU 0's PCIe/NVLink, and hits the Python GIL. Production always uses **`DistributedDataParallel` (DDP)** (1 process per GPU via `torchrun`) or **FSDP/ZeRO**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. The 16 Bytes/Param Rule (Mixed-Precision AdamW)

For a model with `Psi` parameters trained in BF16/FP16 with FP32 AdamW:

```text
Static Memory per Parameter (16 bytes total):
+------------------+------------------+------------------+------------------+------------------+
| BF16 Weights (2B)| BF16 Grads (2B)  | FP32 Master (4B) | AdamW m (4B)     | AdamW v (4B)     |
+------------------+------------------+------------------+------------------+------------------+
|<--- 2 bytes ---->|<--- 2 bytes ---->|<---------------- 12 bytes (Optimizer State) ---------->|
```

- **7B (`7e9` params):** `7e9 * 16 = 112 GB` (14 GB weights + 14 GB grads + 84 GB optimizer).
- **70B (`70e9` params):** `70e9 * 16 = 1,120 GB` (140 GB weights + 140 GB grads + 840 GB optimizer).

*(Note: Pure FP32 training is `4 + 4 + 4 + 4 = 16 bytes/param` too, because weights and grads are already FP32 so no separate FP32 master copy is needed. Mixed-precision BF16 keeps compute fast on Tensor Cores while keeping optimizer updates numerically stable.)*

---

### B. DDP & Ring-AllReduce

In **DDP**, every GPU (`N` total GPUs) holds a **full replica** of weights, gradients, and optimizer states (`16 * Psi` bytes per GPU). Each GPU processes a different micro-batch of data.

Before `optimizer.step()`, all GPUs must average their gradients. Instead of sending all gradients to GPU 0, NCCL uses **Ring-AllReduce**, which has two phases:
1. **Reduce-Scatter:** Each GPU sends `1/N` chunks around the ring, summing as it goes. After `N - 1` hops, each GPU holds the fully summed `1/N` shard of the gradient.
2. **All-Gather:** Each GPU broadcasts its summed `1/N` shard around the ring. After `N - 1` hops, every GPU has the full averaged gradient.

```text
Ring-AllReduce (N=4 GPUs, total model size = Psi bytes):
  Reduce-Scatter: (N-1)/N * Psi bytes sent per GPU
  All-Gather:     (N-1)/N * Psi bytes sent per GPU
  Total comm/GPU: 2 * (N-1)/N * Psi bytes  (~ 2 * Psi for large N)
```

**Why DDP is fast:** PyTorch groups gradients into **buckets** (default 25 MB). As soon as the backward pass finishes computing gradients for the last layers, DDP launches Ring-AllReduce for that bucket **in parallel** with computing earlier layers' gradients. Communication overlaps with backward compute.

**Limitation of DDP:** Every GPU still pays `16 * Psi` bytes of memory. If the model doesn't fit on 1 GPU, DDP cannot help.

---

### C. ZeRO / FSDP (Sharding Across Data-Parallel GPUs)

**ZeRO (Zero Redundancy Optimizer)**—implemented in PyTorch as **FSDP (Fully Sharded Data Parallel)**—keeps the data-parallel workflow, but removes redundant copies across the `N` GPUs:

| Strategy | What is Sharded Across `N` GPUs? | Per-GPU Static VRAM (Bytes/Param) | Comm Volume per Step (per GPU) |
| :--- | :--- | :--- | :--- |
| **DDP** | Nothing (full replica) | `2 + 2 + 12 = 16` | `2 * Psi` (AllReduce grads) |
| **ZeRO-1** | Optimizer States (`m, v, FP32_w`) | `2 + 2 + 12/N` | `2 * Psi` (ReduceScatter grads + AllGather params) |
| **ZeRO-2** | Optimizer + Gradients | `2 + (2 + 12)/N = 2 + 14/N` | `2 * Psi` (ReduceScatter grads + AllGather params) |
| **ZeRO-3 / FSDP** | Optimizer + Grads + **Weights** | `(2 + 2 + 12)/N = 16/N` | `3 * Psi` (AllGather params fwd + AllGather params bwd + ReduceScatter grads) |

Let's check concrete numbers for **70B (`Psi = 70e9`, BF16 size = 140 GB)** across **`N = 64` GPUs**:
- **DDP:** `1,120 GB / GPU` -> **Impossible** on 80 GB H100s.
- **ZeRO-1:** `70e9 * (4 + 12/64) = 293.1 GB / GPU` -> Still OOM.
- **ZeRO-2:** `70e9 * (2 + 14/64) = 155.3 GB / GPU` -> Still OOM.
- **ZeRO-3 / FSDP:** `70e9 * (16/64) = 17.5 GB / GPU` -> **Fits easily** with 62.5 GB left for activations and KV/batch!

Notice the trade-off in ZeRO-3: because weights are discarded after each layer's forward pass, FSDP must **AllGather** weights again before that layer's backward pass, increasing communication from `2 * Psi` to `3 * Psi` (a 1.5x comm increase, overlapped with compute via prefetching).

---

### D. Tensor Parallelism (TP) & Pipeline Parallelism (PP)

When a single layer is huge or `N` gets so large that batch-size per GPU shrinks too much, we add **Model Parallelism**:

1. **Tensor Parallelism (Megatron-LM style):**
   Splits individual matrix multiplications across `TP` GPUs. In a Transformer MLP (`Y = GeLU(X * W1) * W2`):
   - `W1` is split **column-wise** across `TP` GPUs (each GPU computes a slice of the hidden dimension; GeLU runs locally without communication).
   - `W2` is split **row-wise** across `TP` GPUs (each GPU multiplies its local hidden slice by its rows of `W2`, then **1 AllReduce** sums the partial outputs).
   - Attention + MLP together require **2 AllReduces per Transformer layer** in forward and **2 in backward**.
   - **Hardware rule:** Because TP synchronizes *inside every single layer* on the critical path, it **must** stay inside a single node over **NVLink (~900 GB/s on H100)**. Running TP over 100 Gbps Ethernet stalls the GPUs waiting on network.

2. **Pipeline Parallelism (PP):**
   Splits layers across `PP` stages (e.g., layers 0-19 on GPU 0, 20-39 on GPU 1).
   - Naive sequential execution leaves GPUs idle waiting for earlier stages (**pipeline bubble**).
   - Splitting a global batch into `m` micro-batches and using the **1F1B (One-Forward-One-Backward)** schedule keeps memory bounded and shrinks the idle bubble fraction to:
     ```text
     Bubble Fraction = (PP - 1) / (m + PP - 1)
     ```
   - Example: `PP = 4` stages, `m = 32` micro-batches -> `(4 - 1) / (32 + 4 - 1) = 3 / 35 = 8.6%` idle time.
   - PP only sends activation tensors between adjacent stages (point-to-point `Send/Recv`), so it works well **across nodes**.

3. **3D Parallelism:**
   Combine all three: `World Size = DP * TP * PP`.
   For a 70B model on 64 H100s (8 nodes x 8 GPUs/node):
   - `TP = 8` (intra-node NVLink)
   - `PP = 4` (across 4 nodes)
   - `DP = 2` (ZeRO-1 across the 2 remaining replicas) -> `8 * 4 * 2 = 64 GPUs`.

---

## 4. Code Walkthrough

We provide two files in `implementations/`:

1. [`implementations/vram_and_comm_estimator.py`](implementations/vram_and_comm_estimator.py):
   - `DistributedConfig` & `estimate_memory_and_comm()`: Computes exact per-GPU static VRAM (weights, gradients, optimizer states), approximate activation memory, communication bytes per step, and pipeline bubble fraction for DDP, ZeRO-1/2/3, TP, PP, and 3D configs.
   - `simulate_ring_allreduce_ms()`: Models Ring-AllReduce latency (`alpha` network latency + `2*(N-1)/N * bytes / bandwidth`) across NVLink (900 GB/s) vs InfiniBand (50 GB/s) vs Ethernet (12.5 GB/s).
   - `compare_7b_and_70b()`: Prints a side-by-side table showing where DDP/ZeRO-1/ZeRO-2 OOM on 80 GB H100s and how ZeRO-3 / 3D Parallelism solves it.

2. [`implementations/ddp_torchrun_train.py`](implementations/ddp_torchrun_train.py):
   - A clean, production-structured PyTorch DDP training script launched via `torchrun --nproc_per_node=...`.
   - Demonstrates `dist.init_process_group`, `DistributedSampler(shuffle=True)` + `sampler.set_epoch(epoch)`, `model.no_sync()` during gradient accumulation (skipping redundant AllReduces until the final micro-step), and rank-0-only checkpoint saving.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Running Tensor Parallelism across nodes.** TP triggers AllReduce inside every layer's forward and backward pass. Over Ethernet/InfiniBand, communication latency dominates compute. Keep `TP <= 8` (intra-node NVLink).
- **Trap 2: Forgetting Activation Memory.** Static VRAM (16B/param) is only half the story. Long sequences (`seq_len = 8192+`) and large micro-batches blow up activations. Use **Activation Checkpointing** (recompute forward activations during backward) + **FlashAttention** to trade ~33% extra compute for massive activation VRAM savings.
- **Trap 3: Confusing `no_sync()` in DDP gradient accumulation.** If you accumulate gradients for 4 micro-steps without `with model.no_sync():` on the first 3 steps, DDP wastes bandwidth running Ring-AllReduce 4 times instead of 1.

### Practice Plan
1. Run the VRAM & communication estimator:
   ```bash
   python 15_mlops_inference_and_edge_ai/01_distributed_training_ddp_fsdp/implementations/vram_and_comm_estimator.py
   ```
2. Complete the guided exercise in `exercises/ex_01_vram_calculator.py` and verify your math:
   ```bash
   python 15_mlops_inference_and_edge_ai/01_distributed_training_ddp_fsdp/exercises/verify_ex_01.py
   ```
3. (If PyTorch is installed) Run a local 2-process CPU/Gloo DDP test:
   ```bash
   torchrun --nproc_per_node=2 15_mlops_inference_and_edge_ai/01_distributed_training_ddp_fsdp/implementations/ddp_torchrun_train.py --backend gloo
   ```
