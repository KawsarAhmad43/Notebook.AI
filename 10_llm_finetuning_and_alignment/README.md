# Phase 10: LLM Fine-Tuning, Post-Training & Alignment

> Master SFT loss masking & packing, LoRA/QLoRA/DoRA & model merging, RLHF (PPO), DPO/ORPO, GRPO verifiable reasoning RL, and LLM-as-a-Judge evals.

## Topics / Chapters

### [10.01 — SFT Chat Templates, -100 Loss Masking & Sequence Packing](./01_sft_masking_and_packing/index.html)
- **Intuition:** Computing loss on user prompts wastes gradient updates memorizing inputs; padding short examples wastes 60%+ GPU FLOPs.
- **Industry:** First place to check when fine-tuned models hallucinate user turns or fail to stop generating.
- **Exercises:** 1 tasks in `./01_sft_masking_and_packing/exercises/`

### [10.02 — Full FT vs CPT vs LoRA/QLoRA/DoRA & Model Merging](./02_lora_qlora_dora_merging/index.html)
- **Intuition:** Low-rank adapters freeze pretrained weights and update tiny B*A factors, enabling 70B fine-tuning on commodity GPUs with zero serving overhead after merge.
- **Industry:** Powers multi-tenant adapter serving and rapid domain adaptation.
- **Exercises:** 1 tasks in `./02_lora_qlora_dora_merging/exercises/`

### [10.03 — RLHF (PPO), DPO/ORPO & Verifiable Reasoning RL (GRPO)](./03_rlhf_dpo_and_grpo/index.html)
- **Intuition:** SFT imitates; preference RL and verifiable outcome RL (RLVR) teach models what NOT to say and how to reason step-by-step.
- **Industry:** Core post-training stack behind ChatGPT, Claude, Gemini, and thinking/reasoning models.
- **Exercises:** 1 tasks in `./03_rlhf_dpo_and_grpo/exercises/`

### [10.04 — Synthetic Data Pipelines, Benchmarks & LLM-as-a-Judge](./04_synthetic_data_and_llm_evals/index.html)
- **Intuition:** Fine-tuning without rigorous deterministic and judge evals leads to silent regressions.
- **Industry:** Post-training engineers spend >50% of their cycle curating evals and synthetic verification loops.
- **Exercises:** 1 tasks in `./04_synthetic_data_and_llm_evals/exercises/`
