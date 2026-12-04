# 16.03 — Timed 45-Minute Coding Drills & Flagship Production Capstone

## 1. What You Will Learn & Real ML Problem

In Staff/Senior ML interviews, knowing how LoRA, RoPE, or Non-Maximum Suppression work *conceptually* is not enough. You will be dropped into an empty CoderPad with a 45-minute clock and asked:

> *"Implement Multi-Head Attention with causal masking and Rotary Position Embeddings (RoPE) from scratch — no HuggingFace, no `nn.MultiheadAttention`."*

Or:

> *"Implement LoRA linear adaptation and Reciprocal Rank Fusion (RRF) for hybrid search."*

Candidates who only read papers freeze when they have to index pairs `(2i, 2i+1)` for RoPE, or forget why LoRA initializes matrix `B` to zero. On top of coding fluency, top teams look for **shipped proof**: one end-to-end flagship repository combining training/adaptation, retrieval/agents, automated evals, serving, and telemetry.

In this lesson, you will master:
1. All **6 Timed 45-Minute Coding Drills** (K-Means, Logistic Regression, MHA + RoPE, LoRA, Vectorized NMS, Hybrid RRF).
2. A **Flagship Production Capstone** architecture combining Hybrid RRF retrieval, LoRA adaptation, automated evaluation, serving, and drift/latency telemetry.

---

## 2. Watch It Break (Minimal Example)

Here are two classic live-coding bugs that fail ML interviews on the spot:

```python
import math, random

# BUG 1: Causal Attention without -inf masking BEFORE softmax
scores = [2.1, 0.8, 3.5]  # Query at token t=0 attending to t=0, 1, 2
# Naive zeroing AFTER softmax leaves probability mass stolen by future tokens!
probs = [math.exp(s) for s in scores]
probs = [p / sum(probs) for p in probs]
probs[1] = 0.0; probs[2] = 0.0  # BROKEN: probs no longer sum to 1.0, future leaked!

# BUG 2: LoRA B initialized with random noise instead of zeros
# At step 0: W_eff = W_0 + (alpha/r) * (B @ A) != W_0 -> corrupts pretrained model!
```

**Why these break:**
1. **Post-softmax masking:** Future tokens (`t=1, 2`) still appear in the softmax denominator, stealing probability mass from `t=0` and breaking the probability simplex. You MUST set future logits to `-1e9` (or `-inf`) **before** softmax.
2. **Non-zero LoRA `B`:** LoRA requires `delta_W = (alpha / r) * B @ A` to be **identically zero** at initialization so training starts smoothly from the pretrained weights `W_0`. Initialize `A ~ N(0, sigma^2)` and `B = 0`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### The 45-Minute Live Coding Protocol

```
[0-5 min]   Clarify tensor shapes, edge cases (empty batch, k=0, ties), and API.
[5-15 min]  Write the core math on paper/comments (shapes at every line).
[15-35 min] Implement cleanly with helper functions and numerical stability guards.
[35-45 min] Run sanity tests: shape check, zero-init check, gradient/loss decrease.
```

### The 6 Must-Pass 45-Minute Drills

1. **K-Means Clustering (`[N, D]` -> `K` centroids):**
   - Initialize `K` centroids from distinct data points.
   - E-step: Assign each point `x_i` to `argmin_k ||x_i - c_k||^2`.
   - M-step: Recompute each centroid as the mean of assigned points (guard against empty clusters by keeping the previous centroid or re-seeding).
   - Stop when centroid shift `< tol` or `max_iters` reached.

2. **Logistic Regression (`[N, D]` -> `[N]` probabilities):**
   - Forward: `z = X @ w + b`, `p = sigmoid(z)` clamped for numerical stability (`z >= 0` vs `z < 0` branch avoids `exp(1000)` overflow).
   - Loss: Binary Cross-Entropy + L2 penalty: `-mean(y*log(p) + (1-y)*log(1-p)) + 0.5*reg*||w||^2`.
   - Backward: `dw = (1/N) * X^T @ (p - y) + reg * w`, `db = mean(p - y)`.

3. **Multi-Head Attention + RoPE (`[T, d_model]`):**
   - Project `Q, K, V` and split into `H` heads of dimension `d_head = d_model // H` (even `d_head`).
   - **RoPE:** Rotate each adjacent pair `(x_{2i}, x_{2i+1})` at position `m` by angle `theta = m * 10000^(-2i / d_head)`:
     `x'_{2i} = x_{2i}*cos(theta) - x_{2i+1}*sin(theta)`
     `x'_{2i+1} = x_{2i}*sin(theta) + x_{2i+1}*cos(theta)`
   - **Causal Mask:** For `j > i`, set `score[i][j] = -1e9` **before** softmax.
   - Output: `softmax(Q K^T / sqrt(d_head) + mask) @ V`, concat heads, project `W_o`.

4. **LoRA Linear Layer (`[in_dim]` -> `[out_dim]`):**
   - `y = W_0 @ x + (alpha / r) * (B @ (A @ x))`
   - `A` shape `[r, in_dim]` initialized with small Gaussian noise; `B` shape `[out_dim, r]` initialized to **zeros**.
   - **Merge for zero-overhead serving:** `W_merged = W_0 + (alpha / r) * (B @ A)`.

5. **Non-Maximum Suppression (NMS, `N` boxes `[x1, y1, x2, y2]` + scores):**
   - Sort box indices descending by confidence score.
   - Pop highest-scoring box `best`, keep it, and suppress any remaining box `j` where `IoU(best, j) > iou_thresh`.
   - `IoU = inter_area / (area_a + area_b - inter_area + 1e-9)`.

6. **Hybrid Reciprocal Rank Fusion (RRF):**
   - Combine ranked lists from BM25 (lexical) and Dense ANN (semantic) without needing score calibration:
     `RRF_score(doc) = sum_{list L} 1.0 / (k + rank_L(doc))` where `k = 60` and `rank` is 1-based.

### Flagship Production Capstone Specification

```
Query -> [ Hybrid RRF Retriever (BM25 + Dense) ] -> Top-K Docs
                                                        |
                                                        v
User <- [ Telemetry & Drift Logger ] <- [ LoRA-Adapted Scorer/Generator ]
                                                        |
                                                        v
                                        [ Automated Eval Harness ]
                                        (Recall@K, P95/P99 Latency, Drift)
```

Your flagship capstone repository should demonstrate:
- **Training/Adaptation:** LoRA fine-tuning or domain-adapted embedding/reranker.
- **Retrieval:** Hybrid BM25 + Dense search merged with RRF.
- **Automated Evals:** Golden dataset running Recall@K, faithfulness/accuracy, and P95/P99 latency gates in CI.
- **Serving & Telemetry:** FastAPI/vLLM endpoint logging request latency, token counts, and embedding/score drift.

---

## 4. Code Walkthrough

1. **`implementations/timed_drills.py`:** Pure-Python, zero-dependency reference implementations of all 6 timed coding drills (`kmeans`, `LogisticRegression`, `multi_head_attention_rope`, `LoRALinear`, `nms`, `reciprocal_rank_fusion`) with self-tests.
2. **`implementations/capstone_pipeline.py`:** Runnable end-to-end Flagship Capstone skeleton connecting Hybrid RRF retrieval, LoRA-adapted scoring, an automated evaluation harness (Recall@K + P95/P99 latency), and drift telemetry.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **RoPE Pair Indexing:** Rotating `(x[i], x[i+1])` with stride 1 instead of `(x[2i], x[2i+1])` with stride 2.
- **NMS Off-by-One:** Forgetting `+1` or consistent continuous coordinates (for float pixel/normalized boxes, `max(0, x2 - x1)` is standard).
- **RRF Rank Base:** Using 0-based vs 1-based ranks (`1 / (60 + rank)` assumes 1-based rank, though consistent ordering is preserved; always document `rank >= 1`).

### Practice Plan (Run Commands)
```bash
# 1. Run all 6 timed coding drill reference solutions
python 16_system_design_and_interview_mastery/03_timed_coding_and_capstone/implementations/timed_drills.py

# 2. Run the end-to-end Flagship Capstone pipeline
python 16_system_design_and_interview_mastery/03_timed_coding_and_capstone/implementations/capstone_pipeline.py

# 3. Complete the timed coding exercise (4 core drills)
python 16_system_design_and_interview_mastery/03_timed_coding_and_capstone/exercises/ex_01_timed_drills.py

# 4. Verify your exercise solutions
python 16_system_design_and_interview_mastery/03_timed_coding_and_capstone/exercises/verify_ex_01.py
```
