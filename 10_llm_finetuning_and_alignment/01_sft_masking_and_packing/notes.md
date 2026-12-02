# 10.01 — SFT Chat Templates, -100 Loss Masking & Sequence Packing

## First-Principles Intuition
Computing loss on user prompts wastes gradient updates memorizing inputs; padding short examples wastes 60%+ GPU FLOPs.

## Core Internals
- Chat templates (ChatML, Llama-3, Gemma) and EOS token placement.
- Loss masking (labels[prompt] = -100) for assistant-only supervision.
- Sequence packing with block-diagonal causal masks preventing cross-document attention leakage.

## Key Equations & Mental Checks
- `L_SFT = -(1/|A|) sum_{t in assistant} log P(y_t | x, y_{<t})`

## Industry Context
First place to check when fine-tuned models hallucinate user turns or fail to stop generating.

## Common Interview Traps
- Masking out the <eos> token during SFT, causing infinite rambling at inference.

## Implementation Targets
- Multi-turn conversation label masker + block-diagonal sequence packer.

## Exercises
- Ex 10.1.1: Write an SFT label masker setting prompt tokens to -100 while preserving EOS, and assert zero grad on prompt tokens.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
