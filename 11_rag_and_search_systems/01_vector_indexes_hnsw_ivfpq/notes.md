# 11.01 — Vector DB Internals: HNSW, IVF-PQ & Quantization

## 1. What You Will Learn & Real ML Problem

Imagine your company runs an enterprise support assistant over **100 million** customer tickets, each embedded with OpenAI's `text-embedding-3-small` (`1536` dimensions, `float32`). A user types a question, and your RAG pipeline needs the top-10 closest documents in **under 15 milliseconds** at P99.

If you naively store those `100,000,000` vectors in a flat array and scan all of them on every query:
1. **Latency explodes:** Each query performs `100M * 1536 = 153.6 billion` multiply-add operations. Even on a fast CPU, brute-force takes seconds per query, blowing your SLA past ~100k vectors.
2. **Memory explodes:** `100,000,000 * 1536 * 4 bytes = 614.4 GB` of raw RAM before you even add graph pointers or OS overhead.

In this lesson, you will master how Approximate Nearest Neighbor (ANN) indexes—specifically **HNSW** and **IVF-PQ**—plus **Scalar (int8) and Binary (1-bit) quantization** trade `< 2%` recall to drop P99 latency to single-digit milliseconds and shrink RAM by `10x–60x`.

---

## 2. Watch It Break (Minimal Example)

Here is what happens when an engineer forgets two rules: (a) scaling brute-force without an ANN index, and (b) mixing Cosine vs L2 metrics without L2-normalizing vectors.

```python
import math, time

# 100k docs x 1536 dims in float32 = 614 MB; brute-force scans every single one
docs = [[float(i % 7)] * 1536 for i in range(100_000)]
query = [1.0] * 1536

t0 = time.perf_counter()
# Brute-force L2 scan: O(N * D) per query!
best = min(range(len(docs)), key=lambda i: sum((a - b) ** 2 for a, b in zip(query, docs[i])))
print(f"1 query took {(time.perf_counter() - t0):.2f}s")  # ~12+ seconds in Python!

# Metric trap: unnormalized vectors give DIFFERENT top-1 for L2 vs Cosine!
v_short = [1.0, 0.0]     # same direction as query [2, 0], cosine = 1.0
v_long  = [10.0, 0.0]    # same direction, cosine = 1.0, but L2^2 = 64 vs 1!
```

**Why it breaks:**
- Brute-force scales linearly as `O(N * D)`. At 100k–100M vectors, every query touches every byte in RAM, saturating memory bandwidth.
- When vectors are **not** L2-normalized (`||v|| != 1`), `L2` distance penalizes magnitude differences while `Cosine` ignores them. Once you L2-normalize (`v / ||v||_2`), all three metrics rank identically because:
  `||a - b||^2 = ||a||^2 + ||b||^2 - 2 <a, b> = 2 - 2 * cos(a, b)`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Cosine vs Dot Product vs L2 Under L2-Normalization

Suppose `a` and `b` are normalized to unit length (`||a||_2 = 1`, `||b||_2 = 1`):
- **Dot Product:** `<a, b> = sum(a_i * b_i) = cos(theta)` (higher is closer).
- **Squared L2:** `||a - b||^2 = 2 - 2 * <a, b>` (lower is closer).

Notice that maximizing `<a, b>` gives the **exact same ranking** as minimizing `||a - b||^2`. In production, teams pre-normalize all vectors once at index time and run `IndexFlatIP` (Inner Product) or `METRIC_INNER_PRODUCT` so queries skip division by norms completely.

### B. HNSW (Hierarchical Navigable Small World)

Think of HNSW like a **highway system** on top of local streets:
- **Layer 2 (Interstate):** Very few nodes, long-range jumps across the vector space.
- **Layer 1 (Arterial roads):** Medium density, medium-range jumps.
- **Layer 0 (Local streets):** Contains **all** `N` vectors with short-range links to nearest neighbors.

```
Layer 2:  [Entry: 42] ------------------------> [19]
               |                                  |
Layer 1:      [42] --------> [7] -------------> [19] --------> [88]
               |              |                  |              |
Layer 0:  [42]-[3]-[11]-[7]-[55]-[23]-[19]-[64]-[88]-[91]
```

**How a query runs:**
1. Start at the single `entry_point` on the top layer (`Layer 2`).
2. Do a fast **greedy walk** (`ef = 1`): jump to whichever neighbor is closest to `query` until no neighbor is closer.
3. Drop down to `Layer 1` from that node and repeat greedy descent.
4. At `Layer 0`, switch to a **beam search** of width `efSearch` (keep the best `efSearch` candidates in a priority queue) and return the top-`k`.

**The 3 HNSW tuning knobs:**
- `M` (typically `16–64`): Max neighbors per node on upper layers (`2*M` on Layer 0). Higher `M` = higher recall, more RAM (`N * 2*M * 4` bytes just for edges!).
- `efConstruction` (typically `100–200`): Beam width while building the graph. Higher = better graph quality, slower indexing, zero query-time RAM cost.
- `efSearch` (typically `32–256`): Beam width at query time. Tune this per SLA to trade latency for recall without rebuilding the index.

**HNSW's limitation:** It keeps **all raw vectors + graph edges in RAM**. For 100M x 1536-dim vectors with `M=32`, HNSW needs `614 GB + 25.6 GB = ~640 GB` of RAM!

### C. IVF-PQ (Inverted File + Product Quantization)

When vectors no longer fit in RAM, **IVF-PQ** solves both speed and memory:

1. **IVF (Coarse Partitioning):** Run k-means to split the vector space into `nlist` Voronoi cells (e.g., `nlist = 4096`). At query time, only probe the `nprobe` closest cells (e.g., `nprobe = 16`), cutting the search space by `16 / 4096 = 0.39%`.
2. **Residual Encoding:** Instead of quantizing the raw vector `x`, compute the residual `r = x - coarse_centroid(x)` so the vector is centered near zero.
3. **PQ (Product Quantization):** Split the `D`-dim residual (`1536`) into `M_sub` smaller subspaces (e.g., `M_sub = 64` chunks of `24` dims each). In each subspace, run k-means with `K_sub = 256` centroids (8 bits = 1 byte). Now each vector is stored as just **64 bytes** instead of `6,144` bytes (`96x` compression!).

```
1536-dim float32 residual (6,144 bytes)
  |
  +---> Split into M=64 subspaces of 24 dims each
  |       [sub_0] [sub_1] ... [sub_63]
  |          |       |            |
  |       nearest centroid ID (0..255 = 1 byte each)
  v
PQ Code: [ 14,   209,   ...,    77 ]   <-- Only 64 bytes!
```

**Memory Formula:**
`RAM_PQ = N * M_subspaces * (bits / 8)`
For `N = 100,000,000`, `M_subspaces = 64`, `bits = 8`:
`RAM_PQ = 100M * 64 * 1 byte = 6.4 GB` (fits on a single cheap machine instead of a `614 GB` cluster!).

**Fast Querying with ADC (Asymmetric Distance Computation):**
We never decompress the 100M PQ codes! Instead, for each probed Voronoi cell, we precompute a tiny lookup table `dist_table[m][c]` of size `64 x 256` (`16,384` floats) storing the squared distance from query subspace `q_m` to centroid `c`. Then scoring any database vector is just `64` table lookups and additions:
`approx_dist = sum_{m=0..63} dist_table[m][code[m]]`.

### D. Scalar (int8) & Binary (1-bit) Quantization

- **Scalar Quantization (SQ8):** Maps each `float32` coordinate linearly into an `int8` (`-128..127`). `4x` RAM reduction (`614 GB -> 153.6 GB`) with `< 0.5%` recall loss.
- **Binary Quantization (1-bit):** Keeps only the sign bit (`x >= 0 -> 1`, `x < 0 -> 0`). `32x` RAM reduction (`1536 bits = 192 bytes/vector -> 19.2 GB` for 100M docs). Distance becomes `XOR + POPCNT` (CPU hardware instruction!), running 20–40x faster. Best used as a fast Stage-1 filter followed by `float32` rescoring on top-100 candidates.

---

## 4. Code Walkthrough

1. **`implementations/vector_indexes_scratch.py`**
   - `l2_normalize`, `dot_product`, `l2_distance_sq`, `cosine_similarity`: Core metric primitives.
   - `FlatIndex`: Exact `O(N * D)` baseline.
   - `HNSWIndex`: Implements `_sample_level` using `int(-log(u) / ln(M))`, `_greedy_descent_single` for upper layers, and `_search_layer` (min-heap candidates + max-heap beam of size `ef`) for Layer 0.
   - `IVFPQIndex`: `train()` learns `nlist` coarse centroids and `m_sub` residual codebooks via k-means; `add()` stores `(doc_id, pq_codes)` in inverted lists; `search()` builds the `m_sub x k_sub` ADC lookup table per probed cell.
   - `run_benchmark()`: Compares Flat vs HNSW vs IVF-PQ on Recall@10, latency, and RAM, and prints the 100M x 1536-dim capacity projection.

2. **`implementations/faiss_production_patterns.py`**
   - `IndexBudget` and `recommend_faiss_factory()`: Production capacity planner that selects `"Flat"`, `"HNSW32,Flat"`, `"IVF{nlist},PQ{m_sub}"`, or 4-bit fast-scan PQ based on a server's RAM budget.
   - `run_production_demo()`: Uses `faiss.IndexFlatIP`, `faiss.IndexHNSWFlat`, and `faiss.IndexIVFPQ` when `faiss` is installed, and falls back to our pure-Python engine otherwise.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **< 50k vectors:** Just use `Flat` (`IndexFlatIP`). Exact 100% recall, zero index build time, `< 2ms` latency.
- **50k – 5M vectors (fits in RAM):** Use `HNSW` (`M=16..32`, `efConstruction=128`, `efSearch=64`). Best latency/recall curve.
- **10M – 1B+ vectors (RAM-bound):** Use `IVF-PQ` or `DiskANN` / `Binary + Rescore`. Always retrieve `3x–5x` more candidates (`top-50` instead of `top-10`) and rescore with full-precision vectors from SSD/NVMe.

### Common Interview Traps
1. **The 614 GB RAM Trap:** Proposing raw `float32` HNSW for 100M x 1536-dim vectors without calculating `N * D * 4`. Always do the back-of-the-envelope RAM math first.
2. **Forgetting `train()` on IVF-PQ:** Unlike Flat and HNSW, IVF-PQ requires a representative training sample (`30 * nlist` to `100 * nlist` vectors) before `add()`. If you train on biased data (e.g. only English docs before adding Japanese docs), Voronoi cells become skewed and recall collapses.
3. **Post-filtering kills HNSW recall:** If you filter metadata *after* HNSW returns top-10, you may get 0 matching results. Always use pre-filtering or filtered-HNSW (covered in Topic 11.04).

### Practice Plan
Run the implementations and complete the exercise:
```powershell
python 11_rag_and_search_systems/01_vector_indexes_hnsw_ivfpq/implementations/vector_indexes_scratch.py
python 11_rag_and_search_systems/01_vector_indexes_hnsw_ivfpq/implementations/faiss_production_patterns.py
# Complete TODOs in exercises/ex_01_vector_benchmark.py, then verify:
python 11_rag_and_search_systems/01_vector_indexes_hnsw_ivfpq/exercises/verify_ex_01.py
```
