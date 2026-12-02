# 06.03 — RNNs, LSTMs, GRUs, BPTT & Sequence Bottlenecks

## First-Principles Intuition
Seeing why O(T) recurrence stalls GPUs and compresses context into one fixed vector clarifies why Transformers won.

## Core Internals
- Recurrent hidden state sequential dependency blocking parallel time-step training.
- BPTT vanishing/exploding Jacobian products.
- LSTM additive cell-state highway + gates; Seq2Seq bottleneck.

## Key Equations & Mental Checks
- `dh_T / dh_1 = prod_{t=2}^T diag(f'(...)) W_hh`

## Industry Context
Recurrent state concepts return in Mamba SSMs and streaming on-device audio.

## Common Interview Traps
- Forgetting torch.nn.utils.clip_grad_norm_ in recurrent training.

## Implementation Targets
- Seq2Seq GRU copy/reverse bottleneck demonstration across sequence lengths.

## Exercises
- Ex 06.3.1: Train GRU Seq2Seq on reversal at lengths 10, 30, 80 and measure exact bottleneck collapse.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
