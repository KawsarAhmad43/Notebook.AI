# 16.01 — The 7-Step Principal ML System Design Framework & Scale Math

## 1. What You Will Learn & Real ML Problem

Imagine you are in a Staff ML System Design interview, or leading an architecture review at work. The prompt is:

> *"Design a real-time semantic search and LLM answer service handling 10,000 search QPS and 500 LLM requests/second at P99 latency under 150ms for search and 400ms Time-To-First-Token (TTFT) for the LLM."*

Most candidates immediately jump to: *"We will embed documents with BGE-large, store them in a vector DB, and serve Llama-3-8B with vLLM."*

Within five minutes, the interviewer asks:
- *"How much RAM does your vector index need if we have 200M documents at 1024 dimensions?"*
- *"How many H100 GPUs do you need at peak traffic, and what happens to P99 latency when KV-cache fills up?"*
- *"What happens when the embedding service times out?"*

Without a structured framework and back-of-the-envelope capacity math, you end up guessing numbers, under-provisioning GPUs by 4x, or designing a system that crashes under peak traffic.

In this lesson, you will master:
1. The **7-Step Principal ML System Design Framework** with exact time-boxing for 45-minute interviews.
2. **Back-of-the-envelope scale math** for QPS, Vector Search RAM (HNSW), LLM Weights + KV-Cache VRAM, and GPU fleet sizing.
3. **Production guardrails, fallbacks, and A/B testing** that separate Senior/Staff engineers from junior model builders.

---

## 2. Watch It Break (Minimal Example)

Here is how a naive GPU fleet calculation breaks in production. Suppose an 8B parameter LLM takes `0.05s` per request on average on one H100 GPU, and average traffic is `200 req/s`. A naive engineer writes:

```python
import math

avg_qps = 200
t_req_gpu_s = 0.05  # average GPU time per request
naive_gpus = math.ceil(avg_qps * t_req_gpu_s)
print(f"Provisioned GPUs: {naive_gpus}")  # Prints: 10 GPUs
```

**Why this fails catastrophically in production:**
1. **No Peak-to-Average Multiplier:** Production traffic has diurnal spikes (typically `3x` average). At `600 peak req/s`, 10 GPUs hit `300%` capacity and requests queue until they time out.
2. **100% Utilization Assumption:** Queuing theory (M/M/1) tells us that as utilization approaches `100%`, wait time explodes toward infinity. Production GPU fleets target `65%–70%` max utilization to protect P99 latency.
3. **No KV-Cache Memory Check:** Even if compute fits, if `batch_size * seq_len` KV-cache exceeds free VRAM, the server OOMs or preempts requests.

With a `3x` peak factor and `0.70` target utilization:
`GPUs_needed = ceil((600 * 0.05) / 0.70) = ceil(42.86) = 43 GPUs` — more than **4x** the naive estimate!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### The 7-Step Framework (45-Minute Interview Pacing)

```
+-------------------------------------------------------------------+
| 1. Scope & Constraints (0-5 min)                                  |
|    Users, QPS (avg/peak), Latency SLA (P50/P99), Data Freshness   |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 2. Metrics & Guardrails (5-10 min)                                |
|    Offline (Recall@K, AUC, NDCG) -> Online (CTR, Revenue)         |
|    Guardrails (Latency P99, OOM rate, Cost/1k req, Toxicity)      |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 3. Data, Labels & Train-Serve Parity (10-16 min)                  |
|    Explicit vs Implicit labels, Position bias, Point-in-time join |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 4. Baseline -> Multi-Stage Architecture (16-24 min)               |
|    Heuristic/BM25 -> Two-Tower Retrieval -> Cross-Encoder Ranker  |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 5. Back-of-the-Envelope Scale Math (24-32 min)                    |
|    Peak QPS, Index RAM, Model Weights + KV-Cache VRAM, GPU Count  |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 6. Fallbacks & Feedback Loops (32-39 min)                         |
|    Timeouts, Circuit Breakers, Rule/Cache Fallbacks, Cold Start   |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 7. A/B Testing & Drift Monitoring (39-45 min)                     |
|    Shadow deploy, Canary, Feature/Prediction Drift, Retraining    |
+-------------------------------------------------------------------+
```

### Core Scale Math Formulas (With Concrete Numbers)

#### A. Traffic & Peak QPS
If a service handles `D` requests per day:
- `Avg_QPS = D / 86,400` (remember: `1 day = 86,400s ≈ 10^5 s` for quick mental math).
- `Peak_QPS = Avg_QPS * peak_factor` (use `3x` for steady enterprise traffic, `5x` for consumer spikes).

#### B. Vector Search RAM Sizing (HNSW)
Suppose we index `N = 100,000,000` (100M) vectors of dimension `D = 768` in `FP16` (`2 bytes` per float):
1. **Raw Vector Memory:**
   `Raw_Bytes = N * D * bytes_per_dim = 10^8 * 768 * 2 = 153.6 GB`
2. **HNSW Graph Overhead:**
   Each node stores `M` bi-directional links (typically `M = 16` or `32`, 4 bytes per link ID, across layers). In practice, HNSW adds a `1.3x` to `1.5x` multiplier on raw vector size, plus ~64 bytes/doc for IDs/metadata.
   `Total_RAM ≈ 153.6 GB * 1.35 + (10^8 * 64 B) ≈ 207.4 GB + 6.4 GB ≈ 214 GB`
3. **Sharding & Replication:**
   With `2x` replication for high availability, total cluster RAM = `214 * 2 = 428 GB` (e.g., 8 shards of 64 GB RAM each).

#### C. LLM VRAM Sizing (Weights + KV-Cache)
Let's size an **8B parameter LLM** (e.g., Llama-3-8B, `L=32` layers, `n_kv_heads=8` GQA, `head_dim=128`) in `FP16` (`2 bytes`):
1. **Model Weights:**
   `Weights_GB = 8 * 10^9 * 2 bytes / 10^9 = 16 GB`
2. **KV-Cache per Token:**
   For every token in context, we store both `K` and `V` tensors (`2x`) across `L` layers:
   `KV_bytes_per_token = 2 * L * n_kv_heads * head_dim * bytes_per_elem`
   `= 2 * 32 * 8 * 128 * 2 = 131,072 bytes ≈ 128 KB / token`
3. **KV-Cache for Concurrent Batch:**
   With `batch_size = 64` concurrent requests at `seq_len = 4096` tokens:
   `KV_Cache_GB = (64 * 4096 * 131,072) / 10^9 ≈ 34.36 GB`
4. **Total VRAM Required:**
   `Total_VRAM = Weights (16 GB) + KV_Cache (34.36 GB) + Activations/Overhead (~4 GB) ≈ 54.4 GB`
   This fits comfortably on a single **80 GB H100/A100**, but **OOMs** on a 40 GB A100 unless you reduce batch size or quantize to FP8/INT8!

#### D. GPU Fleet Sizing
```
GPUs_needed = ceil((Peak_QPS * T_req_gpu_s) / target_util)
```
Where:
- `Peak_QPS`: Peak requests per second.
- `T_req_gpu_s`: Effective GPU-seconds consumed per request (including continuous batching speedup).
- `target_util`: Usually `0.70` (70%) so bursty arrivals do not violate P99 SLA.

---

## 4. Code Walkthrough (`implementations/capacity_calculator.py`)

In `implementations/capacity_calculator.py`, we build a clean, zero-dependency capacity and GPU fleet sizing calculator:
1. **`VectorSearchSpec` & `size_vector_search(...)`:** Computes raw vector bytes, HNSW graph overhead, metadata RAM, total cluster RAM with replication, and CPU/RAM node count.
2. **`LLMServingSpec` & `size_llm_fleet(...)`:** Computes exact model weight VRAM, per-token KV-cache bytes (accounting for Grouped-Query Attention `n_kv_heads`), batch KV-cache VRAM, minimum GPUs per replica (Tensor Parallelism if weights + KV exceed single GPU VRAM), and total GPU fleet size using `ceil((Peak_QPS * T_req_gpu_s) / target_util)`.
3. **`__main__` Demo:** Runs two realistic interview scenarios:
   - Scenario A: 10,000 Peak QPS Vector Search over 100M 768-d FP16 vectors.
   - Scenario B: 500 Peak req/s 8B LLM Gateway on 80 GB H100 GPUs.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Never size for average QPS:** Always apply a `3x` peak factor (or `5x` for event-driven consumer apps).
- **Never size for 100% GPU utilization:** Target `65%–70%` utilization for latency-sensitive online serving; `85%–95%` is only for offline batch jobs.
- **Quantization trade-off:** Moving from FP16 to INT8/FP8 cuts weight VRAM in half and doubles memory-bandwidth-bound token generation speed, usually with `<1%` quality loss.
- **Train-Serve Parity:** Log features at inference time into your offline training store rather than recomputing them later, or point-in-time feature leakage will inflate offline AUC while hurting online A/B metrics.

### Common Interview Traps
1. Jumping straight to neural architectures before agreeing on QPS, P99 latency SLA, and business metrics.
2. Ignoring **KV-cache memory** when sizing LLM GPUs (counting only `2 * params` bytes).
3. Forgetting **online guardrail metrics** (e.g., optimizing CTR while ignoring bounce rate, latency P99, or cost per 1k requests).

### Practice Plan (Run Commands)
```bash
# 1. Run the reference capacity calculator
python 16_system_design_and_interview_mastery/01_principal_system_design_framework/implementations/capacity_calculator.py

# 2. Complete the guided exercise (TODOs inside)
python 16_system_design_and_interview_mastery/01_principal_system_design_framework/exercises/ex_01_scale_math.py

# 3. Verify your solution with automated tests
python 16_system_design_and_interview_mastery/01_principal_system_design_framework/exercises/verify_ex_01.py
```
