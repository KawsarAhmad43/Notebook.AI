# 06.01 — Tokenization Internals (Byte-Level BPE, WordPiece, Unigram)

## First-Principles Intuition
LLMs operate on integer token IDs, not characters. Token boundary quirks explain character counting failures, arithmetic errors, and whitespace bugs.

## Core Internals
- Vocabulary size V vs sequence length T trade-off.
- Byte-Pair Encoding (BPE) merge training and UTF-8 byte-level fallback.
- WordPiece vs SentencePiece Unigram.
- Special tokens, chat boundaries, trailing whitespace sensitivity.

## Key Equations & Mental Checks
- `Compression ratio ~ bytes / tokens`

## Industry Context
Understanding token budgets and prompt boundary tokens prevents subtle production parsing bugs.

## Common Interview Traps
- Leaving trailing spaces on prompt templates causing unexpected token splits on the first generated word.

## Implementation Targets
- From-scratch Byte-Level BPE Tokenizer with train(), encode(), and lossless UTF-8 decode().

## Exercises
- Ex 06.1.1: Build Byte-Level BPE from scratch and verify lossless round-trips on code, emojis, and Bengali/UTF-8 text.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
