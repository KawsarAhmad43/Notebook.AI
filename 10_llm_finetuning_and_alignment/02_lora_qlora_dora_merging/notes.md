# 10.02 — Full FT vs CPT vs LoRA/QLoRA/DoRA & Model Merging

## First-Principles Intuition
Low-rank adapters freeze pretrained weights and update tiny B*A factors, enabling 70B fine-tuning on commodity GPUs with zero serving overhead after merge.

## Core Internals
- When to use RAG vs LoRA SFT vs Continued Pre-Training (CPT) vs Full FT.
- LoRA W = W_0 + (alpha/r) B A (B=0, A~N), target module selection.
- QLoRA: 4-bit NormalFloat (NF4) + Double Quantization + Paged Optimizers.
- DoRA magnitude/direction decoupling; SLERP, TIES, DARE model merging.

## Key Equations & Mental Checks
- `Params_LoRA = r * (d_in + d_out)  <<  d_in * d_out`

## Industry Context
Powers multi-tenant adapter serving and rapid domain adaptation.

## Common Interview Traps
- Applying LoRA only to q_proj/v_proj instead of all linear layers including MLP projections.

## Implementation Targets
- From-scratch PyTorch LoRALinear with weight merging + PEFT QLoRA script.

## Exercises
- Ex 10.2.1: Implement LoRALinear from scratch, train it, merge weights, and assert output parity (<1e-6).

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
