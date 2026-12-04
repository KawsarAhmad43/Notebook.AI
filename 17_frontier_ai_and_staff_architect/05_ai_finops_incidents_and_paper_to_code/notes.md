# 17.05 — AI FinOps, Production Incident Forensics & Paper-to-Code Protocol

## 1. What You Will Learn & Real ML Problem
Junior engineers celebrate when validation accuracy hits 92%. Staff & Principal AI Architects are judged on three realities after launch:
1. **Unit Economics (AI FinOps):** Your LLM product gets 1M users, and the monthly GPU bill exceeds revenue 4x because every simple query hits a frontier 70B+ model with zero caching or routing.
2. **Silent 3 AM Production Incidents:** No HTTP 500 error fires, yet RAG recall drops to `0%` or fraud predictions freeze at `0.50` because an upstream embedding version or feature schema changed silently.
3. **Research Velocity (Paper-to-Code):** A new paper drops this morning — can you extract its core equation, spot its hidden compute assumption in 20 minutes, and build a working prototype today?

---

## 2. Watch It Break (The Silent Embedding Version Mismatch)
```python
# BROKEN: Query encoder upgraded to v2, Vector DB still stores v1 embeddings!
doc_vec = embed_v1("refund policy for annual plans")     # stored 3 months ago
qry_vec = embed_v2("how do annual refunds work?")        # deployed today!
score = cosine_similarity(doc_vec, qry_vec)              # ~ 0.02 (random orthogonality!)
```
**Why it broke:** Different embedding models live in completely unrelated vector spaces. Zero exceptions are raised, latency looks normal, and RAG answers become garbage.
**Fix:** Tag every vector in the index with `embed_model_version` and enforce a hard startup/query assertion (`assert index_version == query_encoder_version`).

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. AI FinOps Unit-Economics Math
- **Self-Hosted Cost per 1M Tokens:**
  `Cost_1M = (GPU_hourly_USD / 3600) * (1,000,000 / effective_tokens_per_sec)`
  Example: An H100 node at `$3.00/hr` serving `1,500 tok/s` costs `($3.00 / 3600) * (1e6 / 1500) = $0.556 / 1M tokens`.
- **Cascade Routing Savings:** If 80% of traffic is handled cleanly by a small `$0.15/1M` model (or semantic cache) and only 20% escalates to a `$3.00/1M` frontier model:
  `Blended = 0.80 * 0.15 + 0.20 * 3.00 = $0.72/1M` (**76% cost reduction**!).

### B. Three Classic Production Incidents & Defenses
| Incident | Symptom | Root Cause | Permanent Guard |
| :--- | :--- | :--- | :--- |
| **Embedding Mismatch** | 0% RAG recall, no 500s | Query encoder ≠ Index encoder | Version tag metadata assertion + blue/green re-index |
| **Feature NaN Storm** | Constant fallback predictions | Upstream schema rename / null spike | Input NaN-rate circuit breaker (>1% NaNs -> alert + fallback) |
| **Runaway Agent Loop** | 50x token spike at 3 AM | Unbounded retries on 429/tool error | Per-request token cap + loop hash detector + circuit breaker |

### C. The 20-Minute Paper-to-Code Protocol
1. **Pass 1 (3 min):** Abstract + Figure 1 + Architecture Diagram -> What problem broke before? What is the single core change?
2. **Pass 2 (7 min):** Method section -> Write down exact tensor shapes `(B, T, D)` and the 1–2 core equations.
3. **Pass 3 (5 min):** Ablations & Limitations -> Did they test at real scale, or cherry-pick a tiny metric?
4. **Pass 4 (15–30 min):** Implement the core equation in 40 lines of PyTorch/Python and run a gradient + shape sanity check.

---

## 4. Code Walkthrough (`implementations/`)
- `finops_and_incidents.py`: Pure-Python AI FinOps cost/cascade calculator plus working simulators and guards for all 3 production incidents (Embedding Version Guard, NaN Feature Circuit Breaker, and Token-Budget Agent Guard).

---

## 5. Industry Trade-offs & Practice Plan
- **Practice:** Run `implementations/finops_and_incidents.py`, then complete `exercises/ex_01_finops_and_incidents.py` and run `exercises/verify_ex_01.py`.
