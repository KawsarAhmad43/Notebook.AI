# 12.03 — Agent Memory & Context Engineering

## 1. What You Will Learn & Real ML Problem

Your coding agent starts strong on Turn 1. By Turn 15, after running `grep`, `pytest`, and reading 3 log files, the context window is stuffed with 40,000 tokens of stack traces and JSON dumps. Two things happen simultaneously:
1. **Context rot:** The model's attention gets diluted across irrelevant old logs, and it forgets a constraint from Turn 1.
2. **KV-cache thrashing:** Because someone injected `Current time: 14:03:22` into the system prompt on every turn, the inference server recomputes the entire 40,000-token prefill from scratch on every step, multiplying latency and API bills by 5x.

In this topic, you will learn how to structure **Working, Episodic, and Semantic Memory**, isolate noisy logs in **subagents**, and align prompts for **KV-Prefix Caching** (cutting costs by 50%–85%).

---

## 2. Watch It Break (Minimal Example)

Look at what one dynamic timestamp in the system prompt does to KV-prefix caching:

```python
# BAD: Mutating the prefix on every turn busts the KV-cache!
for turn in range(1, 6):
    prompt = f"[timestamp=2026-12-03T00:0{turn}] " + SYSTEM_INSTRUCTIONS + history
    call_llm(prompt)
# Prefix match with previous turn = 0 tokens -> Cache_Hit_Ratio = 0.0%
```

Because token `0` changed (`00:01` -> `00:02`), the transformer's causal attention keys/values for *every subsequent token* are invalidated. You pay full prefill compute on `SYSTEM_INSTRUCTIONS` and all tool schemas on every single turn.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. KV-Prefix Caching Alignment

Modern inference engines (vLLM Automatic Prefix Caching, SGLang RadixAttention, Anthropic/OpenAI prompt caching) hash the leading blocks of tokens. If the leading $N_{\text{prefix}}$ tokens match a previous request, their KV tensors are reused from GPU HBM with zero prefill compute:

$$\text{Cache\_Hit\_Ratio} = \frac{\text{prefix\_tokens}}{\text{total\_input\_tokens}}$$

```
KV-Cache Friendly Layout (Append-Only Tail):
┌──────────────────────────────┬──────────────────────┬────────────────────┐
│ Immutable System + Tool Docs │ Compacted Summary    │ Recent K Turns     │
│ (2,000 tokens — NEVER edits) │ (200 tokens)         │ (append new turns) │
└──────────────────────────────┴──────────────────────┴────────────────────┘
 ▲────────────────────────────────────────────────────▲
   100% KV-Cache Hit across turns (prefill only new turn!)
```

**Concrete numbers:** If your system prompt + 15 tool schemas are `3,000` tokens and each new turn adds `200` tokens, an aligned prompt hits `3,000 / 3,200 = 93.75%` cache reuse on Turn 2. Put dynamic timestamps or user session IDs at the *end* of the prompt, never at the top.

### B. Three Types of Agent Memory

1. **Working Memory (Active Context Window):** What the model sees right now. Managed via **sliding compaction**: keep the immutable prefix, keep the last $K$ raw turns verbatim, and compress older verbose tool outputs into 1-line summaries.
2. **Episodic Memory (Past Trajectories):** Lessons learned from previous runs (e.g., *"When migrating Postgres orders table, check foreign keys before ALTER TABLE"*). Retrieved at task start by similarity search.
3. **Semantic Memory (User / Domain Facts):** Durable structured facts (e.g., user's preferred cloud region, repo coding conventions) stored in a key-value or graph store.

### C. Subagent Context Isolation

Never dump 500 lines of `pytest` or Kubernetes logs into the main coordinator's window. Spawn a short-lived **subagent** with its own throwaway context to read the raw logs and return a 3-line JSON summary (`{"error_count": 2, "sample_error": "..."}`) back to the coordinator.

---

## 4. Code Walkthrough

Open `implementations/context_and_memory.py`:

- **`KVCachePrefixTracker` (lines 28–52):** Splits consecutive prompts into tokens and counts the Longest Common Prefix (`lcp`). Running `main()` shows `Aligned Cache_Hit_Ratio` > 80% vs `Busted Cache_Hit_Ratio` = 0.00%.
- **`ContextCompactor` (lines 65–99):** Holds `system_prefix` untouched, evicts the oldest turn from `recent_turns` whenever total tokens exceed `max_working_tokens`, and compresses it to a 12-word summary line.
- **`EpisodicMemoryStore` (lines 110–131):** Indexes past `(task, outcome, lesson)` records and retrieves the top-$k$ relevant lessons using Jaccard token overlap.
- **`subagent_analyze_logs` (lines 138–148):** Filters 100 log lines down to a tiny JSON summary so the main agent's context stays clean.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs & Rules of Thumb
- **Lossy compaction risk:** Summarizing old turns can drop an exact ID or file path. Always preserve structured identifiers (file paths, SQL table names, error codes) when compacting.
- **Compaction vs KV-cache:** Every time you rewrite the `COMPACTED_HISTORY` block in the middle of the prompt, you invalidate the KV-cache *after* that block. In production, compact in batches (e.g., every 8–10 turns) rather than every single turn so you keep high cache hits between compactions.

### Common Interview Traps
1. **Trap:** Injecting `datetime.now()` or dynamically re-sorting tools alphabetically/by score at the top of the system prompt. Both destroy KV-prefix caching.
2. **Trap:** Treating a vector database (RAG) as the only kind of agent memory. RAG handles semantic/episodic retrieval, not working-memory compaction or subagent isolation.

### Practice Plan
1. Run the reference implementation:
   ```bash
   cd 12_agentic_ai_and_autonomous_systems/03_agent_memory_and_context_eng
   python implementations/context_and_memory.py
   ```
2. Complete all 3 TODOs in `exercises/ex_01_context_compactor.py` and verify (>40% token reduction):
   ```bash
   python exercises/verify_ex_01.py
   ```
