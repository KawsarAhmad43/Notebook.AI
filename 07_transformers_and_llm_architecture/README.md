# Phase 07: Transformers & LLM Model Making (From Scratch)

> Master Pre-Norm, SwiGLU, RoPE, KV-Cache, MHA/MQA/GQA/MLA, FlashAttention, MoE, Mamba SSMs, Chinchilla Scaling, Mini-GPT, and Test-Time Compute.

## Topics / Chapters

### [07.01 — Modern Decoder Block: Pre-Norm, SwiGLU & RoPE](./01_modern_transformer_block/index.html)
- **Intuition:** Modern LLMs use Pre-RMSNorm, SwiGLU gated MLPs, and Rotary Position Embeddings for stability and relative distance awareness.
- **Industry:** Tested relentlessly in LLM research and architecture interviews.
- **Exercises:** 1 tasks in `./01_modern_transformer_block/exercises/`

### [07.02 — KV-Cache VRAM Math, MHA/MQA/GQA/MLA & FlashAttention](./02_kv_cache_gqa_flashattention/index.html)
- **Intuition:** Autoregressive decoding is HBM memory-bandwidth bound; KV-cache dictates max batch size and context length.
- **Industry:** Mandatory back-of-the-envelope calculation in every LLM systems interview.
- **Exercises:** 1 tasks in `./02_kv_cache_gqa_flashattention/exercises/`

### [07.03 — Mixture-of-Experts (MoE), Mamba SSMs & Scaling Laws](./03_moe_ssms_and_scaling_laws/index.html)
- **Intuition:** MoE decouples total parameter knowledge from active per-token FLOPs; Chinchilla laws govern optimal compute allocation.
- **Industry:** Powers DeepSeek-V3, Mixtral, Gemini variants, and hybrid edge architectures.
- **Exercises:** 1 tasks in `./03_moe_ssms_and_scaling_laws/exercises/`

### [07.04 — Capstone: Mini-GPT from Scratch & Test-Time Compute (PRM/MCTS)](./04_build_mini_gpt_and_test_time_compute/index.html)
- **Intuition:** Assembling a full modern Transformer from scratch and scaling inference-time search unlocks reasoning beyond single-pass decoding.
- **Industry:** Spending test-time compute (search + verification) rivals scaling model size 10x on math/code.
- **Exercises:** 1 tasks in `./04_build_mini_gpt_and_test_time_compute/exercises/`
