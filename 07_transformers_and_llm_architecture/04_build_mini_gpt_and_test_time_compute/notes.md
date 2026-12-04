# 07.04 — Capstone: Mini-GPT from Scratch & Test-Time Compute (PRM/MCTS)

## 1. What You Will Learn & Real ML Problem

You now know every building block of a modern LLM: Pre-RMSNorm, SwiGLU, RoPE, GQA, and KV-Caching. In this capstone, we wire them all together into a complete, trainable **Mini-GPT** and tackle a second, equally important reality of frontier AI:

Suppose your trained model solves a hard math or coding problem **20% of the time** on a single greedy pass (`pass@1 = 0.20`). Training a 10x larger model costs millions of dollars. Can we instead spend extra **test-time compute** (sampling + verification + step search) to push success from **20% to ~90%** with the *exact same weights*?

Yes — that is how modern reasoning systems (self-consistency, Process Reward Models, MCTS step search) trade inference FLOPs for accuracy.

---

## 2. Watch It Break (Minimal Example)

Two classic bugs break Mini-GPT generation and Best-of-N search:

```python
import torch

# Bug 1: Best-of-N with temperature=0.0 (zero diversity!)
logits = torch.tensor([[1.0, 3.0, 2.0]])
samples = [torch.argmax(logits / 1e-8, dim=-1).item() for _ in range(16)]
# samples == [1, 1, 1, ..., 1] -> All 16 candidates are identical!
# You paid 16x inference cost for the exact same answer!

# Bug 2: Forgetting RoPE position offset during KV-cached decode!
# Prefill processed positions 0..9 (cache length = 10).
# At decode step 1, if you call rope(seq_len=1, offset=0) instead of offset=10,
# token 10 gets rotated as if it were at position 0 -> output turns to gibberish!
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Full Mini-GPT Architecture Wiring

```
token_ids: (B, T)
   │
   ▼
Token Embedding: (V, D) ──────────────────────┐ (Tied Weights!)
   │  (B, T, D)                               │
   ▼                                          │
┌──────────────────────────────────────────┐  │
│  Repeat N_layers times:                  │  │
│    h = x + GQA(RMSNorm(x), kv_cache,     │  │
│                rope_offset=past_len)     │  │
│    x = h + SwiGLU(RMSNorm(h))            │  │
└──────────────────────────────────────────┘  │
   │                                          │
   ▼                                          │
Final RMSNorm(x)                              │
   │                                          │
   ▼                                          │
LM Head: F.linear(x, tok_emb.weight) ◄────────┘
   │
   ▼
logits: (B, T, V)
```

- **Weight Tying:** The input embedding matrix `(V, D)` and output LM head `(V, D)` share the exact same weight tensor. For a 128K vocabulary and `D=4096`, that saves `524M` parameters.
- **Prefill + KV-Cached Decode:**
  1. **Prefill:** Pass the entire prompt `prompt_ids` `(B, T_prompt)` once with `offset = 0`. Receive `logits[:, -1, :]` and `kv_cache` of length `T_prompt`.
  2. **Decode loop:** For each new token, pass only `(B, 1)` with `offset = kv_cache_len`, update `kv_cache`, and sample the next token.

---

### B. Decoding Strategies: Turning Logits into Tokens

Given raw logits $z \in \mathbb{R}^V$ for the next token:

1. **Repetition Penalty ($\theta > 1$):** For any token ID $i$ already in the sequence, penalize its logit: if $z_i > 0$, set $z_i \leftarrow z_i / \theta$; if $z_i < 0$, set $z_i \leftarrow z_i \cdot \theta$.
2. **Temperature ($T$):** Scale $z \leftarrow z / T$.
   - $T = 0$: Greedy `argmax(z)` (deterministic).
   - $T < 1$: Sharper distribution (more conservative).
   - $T > 1$: Flatter distribution (more creative/diverse).
3. **Top-K Filtering:** Keep only the $K$ largest logits; set all others to $-\infty$.
4. **Top-P (Nucleus) Filtering:**
   - Sort logits descending and compute `probs = softmax(sorted_logits)`.
   - Compute cumulative sum `cum_probs = cumsum(probs, dim=-1)`.
   - Remove tokens where `cum_probs - probs > p` (shifting right by 1 guarantees we **always keep at least the top-1 token**, even if `probs[0] > p`!).

---

### C. Test-Time Compute Scaling: Best-of-N, Majority Vote, PRM & MCTS

If a model's single-attempt accuracy on a problem is $p = p_{\text{pass@1}}$, and we draw $N$ independent samples (with $T > 0$), the probability that **at least one** sample succeeds is:

$$P_{\text{success}}(N) = 1 - (1 - p_{\text{pass@1}})^N$$

**Concrete Numbers (`p = 0.20`):**
- `N = 1`: `20.0%`
- `N = 5`: `1 - 0.8^5 = 67.2%`
- `N = 16`: `1 - 0.8^16 = 97.2%`

Generating 16 candidates is easy; **selecting the right one** is the hard part:

1. **Majority Voting (Self-Consistency):** Sample $N$ reasoning chains, extract the final answer from each, and pick the most frequent answer. Correct reasoning paths tend to agree on the same answer, while wrong paths scatter across different errors.
2. **Outcome Reward Model (ORM) / Unit-Test Verifier:** Score each complete solution at the end and pick the highest-scoring one (Best-of-N).
3. **Process Reward Model (PRM) + Step Search (Beam / MCTS):** Instead of waiting until the end of a 500-token solution to discover a math error on line 2, a PRM scores **each intermediate step**. MCTS / Beam Search expands promising steps and prunes broken branches early, dramatically beating blind Best-of-N at the same token budget.

---

## 4. Code Walkthrough

1. **[mini_gpt.py](implementations/mini_gpt.py):**
   - Combines `RMSNorm`, `RotaryEmbedding(offset=...)`, `GroupedQueryAttention` with KV-cache, `SwiGLU`, and weight-tied `MiniGPT`.
   - `sample_next_token(...)` implements repetition penalty, temperature, Top-K, and Top-P filtering.
   - `generate(...)` runs prefill + KV-cached autoregressive decode.
   - `__main__` trains Mini-GPT on a tiny built-in corpus for 80 steps and generates text.
2. **[test_time_compute.py](implementations/test_time_compute.py):**
   - Computes `p_success(N)` across `N = 1..32`.
   - Demonstrates `majority_vote` vs `best_of_n_prm` vs `beam_step_search` on a multi-step arithmetic reasoning simulation.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **`temperature = 0` in Best-of-N:** Always use `T > 0` (e.g., `0.6–0.8`) when sampling multiple candidates.
2. **Top-P off-by-one bug:** If `probs[0] = 0.95` and `top_p = 0.9`, naively masking `cum_probs > top_p` masks out **all** tokens and produces `NaN` in `softmax`! Always keep the top-1 token (`cum_probs - probs > top_p`).
3. **Forgetting RoPE `offset` during KV-cached decode:** Always pass `offset = past_kv_len` to RoPE so token `t` gets rotated by angle `t * theta`.
4. **Test-Time Compute vs. Pre-training:** For verifiable domains (math, code, formal proofs), spending inference compute on search + PRM verification can match a 10x larger model; for simple factual lookup ("What is the capital of France?"), test-time search adds latency without helping.

### Practice Plan
Run the Mini-GPT training & generation demo and the Test-Time Compute demo:
```bash
python 07_transformers_and_llm_architecture/04_build_mini_gpt_and_test_time_compute/implementations/mini_gpt.py
python 07_transformers_and_llm_architecture/04_build_mini_gpt_and_test_time_compute/implementations/test_time_compute.py
```
Complete `exercises/ex_01_sampling_and_minigpt.py` and run verification:
```bash
python 07_transformers_and_llm_architecture/04_build_mini_gpt_and_test_time_compute/exercises/verify_ex_01.py
```
