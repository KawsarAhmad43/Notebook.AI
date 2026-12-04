# 16.02 — Ten End-to-End Production System Design Blueprints

## 1. What You Will Learn & Real ML Problem

In a Principal/Staff ML System Design interview, you rarely get asked to design a generic "model." You get asked to design a **specific production system** under strict latency, cost, safety, and freshness constraints:
- *"Design Stripe's real-time payment fraud engine under 50ms P99."*
- *"Design an Enterprise Agentic RAG platform where users never see documents they lack ACL permissions for."*
- *"Design a full-duplex voice agent that responds in under 500ms Time-To-First-Audio."*

If you treat all ML systems the same, you will fail. A fraud detector cannot wait 300ms for an LLM; a voice agent cannot wait for a full sentence to finish before starting TTS; a search ranker cannot run a cross-encoder on 10 million documents.

In this lesson, you will master:
1. The **End-to-End SLA Budget Equation** (`sum(stage_latencies) <= P99_SLA`) and circuit-breaker fallbacks.
2. **All 10 Production Blueprints** with exact target SLAs, multi-stage architectures, metrics, failure modes, and fallback paths.
3. A **Monte Carlo Latency & Fallback Simulator** to test whether an architecture actually meets its P99 SLA under tail-latency spikes.

---

## 2. Watch It Break (Minimal Example)

Here is how an unguarded multi-stage pipeline blows past its SLA when a single downstream model experiences tail latency:

```python
# Target SLA: 50ms P99 for Real-Time Payment Fraud
stages_p99_ms = {
    "feature_fetch_redis": 8,
    "gnn_graph_score": 38,     # tail spike when graph neighborhood is dense!
    "lgbm_ensemble": 12,
    "policy_rules": 3,
}

total_p99 = sum(stages_p99_ms.values())
print(f"Total P99: {total_p99}ms (SLA: 50ms)")  # Prints: 61ms -> SLA VIOLATION!
```

**Why this breaks in production:**
1. **Additive Tail Latencies:** Even if average latencies look fine (`3ms + 15ms + 6ms + 2ms = 26ms`), P99 latencies stack up. A dense fraud ring triggers a 38ms GNN spike, pushing total latency to `61ms` and causing payment gateway timeouts.
2. **No Timeout + Fallback:** Without a strict `20ms` timeout on `gnn_graph_score` that falls back to `cached_node_risk + lgbm_only`, one slow GPU/graph worker degrades the entire checkout flow.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### The SLA Budget & Circuit-Breaker Pattern

```
Request -> [ Stage 1: Fast Fetch (8ms) ]
                 |
                 v
           [ Stage 2: Heavy Model (Timeout: 20ms) ]
                 |                      |
          (within 20ms)           (timeout / OOM)
                 |                      |
                 v                      v
           [ Primary Score ]     [ Fallback: Cached / LightGBM / Rules (5ms) ]
                 |                      |
                 +----------+-----------+
                            |
                            v
                 [ Stage 3: Guardrails & Response ] -> Total <= P99_SLA
```

**Key Rule:**
```
End-to-end SLA budget = sum(stage latencies) <= P99_SLA
```
Every heavy ML stage (GNN, Cross-Encoder, LLM) MUST have a **hard timeout** and a **deterministic or lightweight fallback** whose latency is `< 20%` of the total SLA.

---

### The 10 Production System Design Blueprints

#### 1. Real-Time Payment Fraud Detection
- **Target SLA & Metrics:** `< 50ms P99` | Offline: PR-AUC, Recall@1%FPR | Online: Fraud Loss Rate, False Decline Rate.
- **Architecture:** API Gateway -> Redis/DynamoDB Feature Store (`8ms`, sliding window velocity features) -> Parallel `[LightGBM (10ms) + Inductive GNN on recent transaction subgraph (20ms timeout)]` -> Calibrated Risk Score + Hard Policy Rules (`3ms`).
- **Bottleneck & Failure Mode:** Celebrity/merchant hub nodes cause GNN k-hop neighborhood explosion.
- **Fallback:** Cap neighbor sampling (`fanout=[10, 5]`); if GNN times out, serve LightGBM-only + static merchant risk rules.

#### 2. Social / E-Commerce Feed Recommendation System
- **Target SLA & Metrics:** `< 100ms P99` | Offline: Recall@500, NDCG@10 | Online: Session Time, Engagement, Hide/Report Rate.
- **Architecture:** Candidate Generation (`10M -> 1,000` via Two-Tower ANN + Trending + Social Graph in `20ms`) -> Light Ranker (`1,000 -> 200` in `15ms`) -> Heavy Ranker (DLRM / Multi-Task Transformer predicting `P(click)`, `P(like)`, `P(skip)` in `35ms`) -> Diversity & Freshness Re-ranker (`10ms`).
- **Bottleneck & Failure Mode:** Feature store read amplification (`1,000 items * 100 features`) and cold-start items.
- **Fallback:** Pre-computed regional trending cache if ANN or Heavy Ranker times out.

#### 3. Search & Ads CTR Engine
- **Target SLA & Metrics:** `< 80ms P99` | Offline: LogLoss, Calibration Error (ECE), NDCG | Online: Revenue/1k queries, CTR, Ad Quality.
- **Architecture:** Query Understanding & Spellcheck (`5ms`) -> Hybrid Retrieval (BM25 + Dense Two-Tower, `15ms`) -> Ads Auction & DeepFM/DCNv2 CTR Model (`25ms`) -> Isotonic / Platt Calibration (`2ms`) -> Generalized Second-Price (GSP) Auction (`5ms`).
- **Bottleneck & Failure Mode:** Uncalibrated probabilities (`predicted CTR != actual CTR`) overbid and burn advertiser budgets.
- **Fallback:** Exact-match keyword + historical CTR lookup table.

#### 4. Enterprise Agentic RAG
- **Target SLA & Metrics:** `< 2.5s P99` | Offline: Recall@10, Faithfulness, Citation Accuracy | Online: Task Resolution Rate, Zero ACL Leaks.
- **Architecture:** Query Rewrite + **Pre-Retrieval ACL Filter** (`doc_acl INTERSECT user_groups`, `25ms`) -> Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion, `60ms`) -> Cross-Encoder Reranker (`120ms`) -> LLM Generator with Strict Grounding Prompt (`1.5s`) -> PII & Hallucination Guardrail (`80ms`).
- **Bottleneck & Failure Mode:** Filtering ACLs *after* retrieval leaks existence of restricted docs or returns empty top-k.
- **Fallback:** Return top-3 verified snippets with "Insufficient evidence to synthesize" if groundedness check fails.

#### 5. High-Throughput LLM Gateway
- **Target SLA & Metrics:** `< 400ms TTFT` (Time-To-First-Token), `> 50 tok/s` | Guardrails: Cost/1M tokens, Error Rate.
- **Architecture:** Auth & Rate Limiter -> Semantic Cache (Embedding similarity `> 0.96`, `12ms`) -> Complexity Router (Small 8B model for simple queries, 70B/Frontier for hard reasoning, `10ms`) -> vLLM Fleet (Continuous Batching + PagedAttention + Prefix Caching) -> Multi-region Health Router.
- **Bottleneck & Failure Mode:** KV-cache exhaustion under long-context bursts causes request preemption and TTFT spikes.
- **Fallback:** Shed non-critical batch traffic, route to secondary region or quantized 8B model.

#### 6. Diffusion Image Generation Platform
- **Target SLA & Metrics:** `< 4.0s P99` (512/1024px) | Offline: FID, CLIPScore | Online: Generation Success Rate, NSFW Block Rate.
- **Architecture:** Prompt Safety Classifier (`15ms`) -> Text Encoder (CLIP/T5, `30ms`) -> Latent Diffusion DiT/UNet with LCM/Turbo (4–8 steps, FP8) + **Hot-Swappable LoRA Adapters** (`2.8s`) -> VAE Decode (`200ms`) -> Post-Gen NSFW & Watermark Classifier (`50ms`).
- **Bottleneck & Failure Mode:** Loading a 200MB LoRA from disk per request adds `500ms+` cold latency.
- **Fallback:** Pin top-50 LoRAs in pinned host RAM for async DMA transfer; fall back to base model if adapter load fails.

#### 7. Full-Duplex Voice Agent
- **Target SLA & Metrics:** `< 500ms TTFA` (Time-To-First-Audio) | Online: Interruption Handling Latency, Conversation Completion.
- **Architecture:** WebRTC Audio Stream -> Streaming VAD (Voice Activity Detection, `10ms`) -> Streaming ASR (chunked Whisper/Conformer, `120ms`) -> Low-latency LLM (streaming tokens on first clause, `180ms TTFT`) -> Streaming TTS (chunked phoneme-to-audio, `120ms`).
- **Bottleneck & Failure Mode:** Waiting for full LLM completion before TTS adds `1.5s+`; user barge-in causes echo/overlapping audio.
- **Fallback:** Cancel in-flight LLM/TTS streams immediately on VAD speech-start; play cached "One moment..." filler if LLM > 400ms.

#### 8. Edge Perception Pipeline (Autonomous / Robotics)
- **Target SLA & Metrics:** `< 33ms` per frame (`30 FPS` deterministic) | Offline: mAP@50, MOTA | Online: False Brake Rate, Thermal Throttling.
- **Architecture:** Camera/LiDAR Sync (`2ms`) -> TensorRT INT8 Calibration Backbone (shared encoder for Detection + Lane Seg + Depth, `14ms`) -> Kalman / ByteTrack Temporal Tracker (`4ms`) -> Occupancy Grid & Safety Watchdog (`3ms`).
- **Bottleneck & Failure Mode:** Thermal throttling on Jetson/Orin or dynamic memory allocation causing GC pauses.
- **Fallback:** Pre-allocate all CUDA buffers at boot; if neural tracker drops a frame, propagate Kalman constant-velocity prediction + ultrasonic/radar fallback.

#### 9. Dynamic Pricing Engine
- **Target SLA & Metrics:** `< 100ms P99` | Offline: Uplift Qini AUC, Regret | Online: Gross Margin, Conversion Rate, Price Stability.
- **Architecture:** Context Fetch (inventory, competitor price, demand elasticity, `10ms`) -> Causal Uplift / Elasticity Estimator (`15ms`) -> Contextual Thompson Sampling Explorer (`5ms`, bounded exploration) -> **Hard Guardrail Layer** (min margin floor, max daily price delta cap, `2ms`).
- **Bottleneck & Failure Mode:** Feedback loop collapse (only observing demand at chosen prices) or runaway algorithmic price wars.
- **Fallback:** Deterministic cost-plus markup table if model confidence is low or features are stale.

#### 10. Autonomous Coding Agent Platform
- **Target SLA & Metrics:** `< 60s` per agent step | Offline: SWE-bench Pass@1 | Online: Verified Patch Rate, Sandbox Escape = 0.
- **Architecture:** Repo Graph & AST Indexer -> Planner LLM -> Tool-Calling Loop inside **Ephemeral MicroVM/Container Sandbox** (Firecracker/gVisor, network-isolated) -> Deterministic Verifier (pytest + linter + typecheck) -> Human-in-the-loop Diff Review.
- **Bottleneck & Failure Mode:** Infinite edit-fail loops burning tokens, or untrusted code executing inside host network.
- **Fallback:** Hard cap at `N=8` iterations or `$X` token budget; return best partial diff + failing test trace.

---

## 4. Code Walkthrough (`implementations/blueprint_simulator.py`)

In `implementations/blueprint_simulator.py`, we model all 10 blueprints as structured `BlueprintSpec` objects:
1. **`StageSpec`:** Stores each stage's `p50_ms`, `p99_ms`, optional `timeout_ms`, and `fallback_ms`.
2. **`simulate_blueprint(...)`:** Runs 2,000 Monte Carlo requests per blueprint using log-normal latency sampling calibrated to each stage's P50 and P99.
3. **With vs. Without Fallback:** Shows side-by-side how enforcing `timeout_ms` + `fallback_ms` brings failing blueprints back under their `sla_p99_ms` budget, and computes cost per 1M requests.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **No Fallback Path:** Designing a pipeline where a timeout or OOM in the primary model returns HTTP 500 to the user.
- **Post-Retrieval ACLs in RAG:** Retrieving top-k chunks first and filtering permissions afterward leaks sensitive snippets or yields 0 results.
- **Uncalibrated Probabilities in Ads/Fraud:** Using raw neural logits or tree scores in expected-value math (`pCTR * Bid`) without Platt/Isotonic calibration.

### Practice Plan (Run Commands)
```bash
# 1. Run the 10-blueprint Monte Carlo SLA & fallback simulator
python 16_system_design_and_interview_mastery/02_ten_production_blueprints/implementations/blueprint_simulator.py

# 2. Complete the guided SLA & fallback router exercise
python 16_system_design_and_interview_mastery/02_ten_production_blueprints/exercises/ex_01_blueprint_router.py

# 3. Verify your solution with automated tests
python 16_system_design_and_interview_mastery/02_ten_production_blueprints/exercises/verify_ex_01.py
```
