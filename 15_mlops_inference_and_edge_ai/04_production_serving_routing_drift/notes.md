# 15.04 — Production Serving, Feature Stores, Caching, Routing & Drift Ops

## 1. What You Will Learn & Real ML Problem

Shipping a model to production is **Day 1**. Keeping latency predictable, GPU bills under control, and model accuracy intact is **Day 2 through Year 5**.

Here is what breaks in real production systems after launch:
1. **The Mean Latency Illusion:** Your dashboard says average latency is **48 ms**, so you think everything is healthy. Meanwhile, **P99 latency is 2,400 ms** because 1 in 100 requests hits a cold cache or a 4,000-token prompt, causing 1% of your users (often your heaviest power users) to time out.
2. **Runaway LLM GPU Spend:** Every user query—even "How do I reset my password?"—is routed to a 70B model at 1,500 ms and $0.002/call, when 70% of queries are either exact/semantic repeats or trivial enough for an 8B model.
3. **Silent Model Decay & Train-Serve Skew:** Six weeks after launch, fraud detection precision drops by 15%. No exception was thrown, HTTP status is `200 OK`, and `P(X)` might even look normal—yet `P(Y|X)` shifted because fraudsters adapted their tactics (**Concept Drift**).

In this lesson, you will learn how to build **Feature Stores**, **Semantic Caches**, **Small-to-Large Cascade Routers**, **Shadow/Canary Rollouts**, **P50/P95/P99 Observability**, and **PSI/KS Drift Monitors**.

---

## 2. Watch It Break (Minimal Example)

```python
# MISTAKE 1: Tracking only mean latency hides tail disasters
latencies_ms = [30, 32, 29, 31, 33, 28, 30, 31, 32, 2400]
mean_ms = sum(latencies_ms) / len(latencies_ms)  # 267.6 ms (or 48 ms at 1% tail)
# P99 is 2,400 ms! Mean hides tail queueing, GC pauses, and long-context stalls.

# MISTAKE 2: Train-Serve Skew (re-implementing feature logic in two places)
# Offline training (pandas):
#   df["days_since_signup"] = (df["event_ts"] - df["signup_ts"]).dt.days
# Online serving (Python API):
#   days_since_signup = round((now - signup_ts).total_seconds() / 86400)  # rounding != floor!
# Result: silent distribution shift on day 1 of serving!
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Online / Offline Feature Stores

A **Feature Store** (e.g., Feast, Tecton) defines each feature transformation **once** and serves it to two paths:
- **Offline Store** (Parquet / BigQuery / Snowflake): Runs **point-in-time joins** so training rows never leak future information (no data leakage).
- **Online Store** (Redis / DynamoDB): Stores the latest precomputed feature vector per `user_id` for **<5 ms** key-value lookup at inference time.

---

### B. LLM Production Patterns: Semantic Caching & Cascade Routing

```text
User Query
   │
   ▼
[1. Semantic Cache] ──(cosine_sim >= 0.92)──► Return cached answer (~10 ms, $0)
   │ (cache miss)
   ▼
[2. Small Model (8B)] ──(confidence >= 0.85)──► Stream 8B answer (~120 ms, 1x cost)
   │ (low confidence / high entropy)
   ▼
[3. Large Model (70B)] ───────────────────────► Stream 70B answer (~900 ms, 10x cost)
```

1. **Semantic Caching:** Embed the incoming prompt (e.g., with a fast 33M-param bi-encoder), search a vector index, and if `cosine_similarity(q, cached_q) >= threshold` (e.g., `0.92`), return the cached response immediately.
   - **Risk:** False positives on subtle differences (`"Reset password for prod"` vs `"Reset password for staging"`). Always include metadata filters (tenant, user role, entity IDs) in the cache key!
2. **Small-to-Large Cascade Routing:** Route all cache misses to a fast 8B model first. If its output confidence (log-prob margin or verifier score) is high, return it; otherwise escalate to 70B. This routinely cuts LLM serving cost by **50%-70%** with near-zero quality loss.

---

### C. Shadow & Canary Rollouts

- **Shadow Rollout:** Mirror live production traffic asynchronously to `Model_v2` while still returning `Model_v1`'s response to the user. Zero user risk; measures `Model_v2` latency, error rate, and prediction agreement on real traffic.
- **Canary Rollout:** Route 1% -> 10% -> 50% -> 100% of live traffic to `Model_v2`. Automated rollback triggers if P99 latency, 5xx rate, or business KPIs regress.

---

### D. Latency Percentiles & Drift Detection (PSI, KS-Test, Wasserstein)

1. **Latency Percentiles (P50 / P95 / P99):**
   Sort request latencies in a sliding window (or HDR Histogram / Prometheus buckets). **P99** means 99% of requests finished faster than this value. SLAs are almost always written on **P95** or **P99**, never mean.

2. **Data Drift (`P(X)` shifts):** Input feature distributions change compared to the training baseline.
   - **PSI (Population Stability Index):** Bin the baseline (`Expected%`) and production (`Actual%`) distributions into `B` buckets (e.g., 10 quantiles):
     ```text
     PSI = sum_{i=1..B} (Actual_i% - Expected_i%) * ln(Actual_i% / Expected_i%)
     ```
     **Industry rules of thumb:**
     - `PSI < 0.10`: No significant drift (green).
     - `0.10 <= PSI < 0.25`: Moderate drift — investigate (yellow).
     - `PSI >= 0.25`: Significant drift — retrain or alert (red).
   - **KS-Test (Kolmogorov-Smirnov):** Maximum vertical distance between two empirical CDFs (`D = max |F_train(x) - F_prod(x)|`). Great for continuous 1D features.
   - **Wasserstein Distance (Earth Mover's Distance):** Measures the minimum "work" to transform `P_train` into `P_prod` (sensitive to how far apart shifted values are, unlike KL/PSI which blow up on zero-overlap bins).

3. **Concept Drift (`P(Y|X)` shifts):** The relationship between inputs `X` and true label `Y` changes—even if `P(X)` looks identical! Example: the same user income & credit score `X` suddenly defaults more often during a recession. Detecting concept drift requires **delayed ground-truth labels** or proxy business metrics.

---

## 4. Code Walkthrough

1. [`implementations/serving_ops_engine.py`](implementations/serving_ops_engine.py):
   - `LatencyTracker`: Computes exact P50, P95, P99 over recorded latencies.
   - `SemanticCache`: Stores `(embedding, response)` pairs and retrieves hits above a cosine-similarity threshold.
   - `CascadeRouter`: Routes queries across a cheap small model and an expensive large model based on confidence threshold, tracking cost savings.
   - `compute_psi()` & `ks_statistic()`: Implements exact PSI (with epsilon smoothing for empty bins) and two-sample KS statistic.

2. [`implementations/fastapi_serving_app.py`](implementations/fastapi_serving_app.py):
   - Async FastAPI service exposing `/predict`, `/stream` (Server-Sent Events token streaming), and `/metrics` (P50/P95/P99 + live PSI drift status), ready to wrap in a `Dockerfile`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: "Zero data drift means our model is healthy."** False! `P(X)` can stay completely stationary while `P(Y|X)` shifts (**Concept Drift**), silently destroying accuracy.
- **Trap 2: Using a naive semantic cache without entity/metadata keys.** Two users asking `"What is my account balance?"` have cosine similarity `1.0`—returning User A's cached answer to User B is a critical security/privacy bug.
- **Trap 3: Reporting mean latency in an SLA review.** Tail latency (P99) governs user experience and downstream microservice timeouts.

### Practice Plan
1. Run the pure-Python serving ops & drift simulator:
   ```bash
   python 15_mlops_inference_and_edge_ai/04_production_serving_routing_drift/implementations/serving_ops_engine.py
   ```
2. Complete `exercises/ex_01_drift_and_routing.py` and verify:
   ```bash
   python 15_mlops_inference_and_edge_ai/04_production_serving_routing_drift/exercises/verify_ex_01.py
   ```
