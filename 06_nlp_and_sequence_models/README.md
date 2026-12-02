# Phase 06: NLP Foundations, Information Retrieval & Sequence Modeling

> Master subword tokenization internals, BM25, Word2Vec, applied NLP, RNN/LSTM/BPTT bottlenecks, and Scaled Dot-Product Attention.

## Topics / Chapters

### [06.01 — Tokenization Internals (Byte-Level BPE, WordPiece, Unigram)](./01_tokenization_bpe_internals/index.html)
- **Intuition:** LLMs operate on integer token IDs, not characters. Token boundary quirks explain character counting failures, arithmetic errors, and whitespace bugs.
- **Industry:** Understanding token budgets and prompt boundary tokens prevents subtle production parsing bugs.
- **Exercises:** 1 tasks in `./01_tokenization_bpe_internals/exercises/`

### [06.02 — Lexical IR (BM25), Word2Vec & Applied NLP](./02_lexical_ir_and_applied_nlp/index.html)
- **Intuition:** Dense embeddings miss exact codes and rare entities; BM25 lexical scoring pairs with embeddings to form modern search baselines.
- **Industry:** BM25 + Bi-Encoder + Cross-Encoder is the backbone of production search and RAG.
- **Exercises:** 1 tasks in `./02_lexical_ir_and_applied_nlp/exercises/`

### [06.03 — RNNs, LSTMs, GRUs, BPTT & Sequence Bottlenecks](./03_rnn_lstm_and_bptt/index.html)
- **Intuition:** Seeing why O(T) recurrence stalls GPUs and compresses context into one fixed vector clarifies why Transformers won.
- **Industry:** Recurrent state concepts return in Mamba SSMs and streaming on-device audio.
- **Exercises:** 1 tasks in `./03_rnn_lstm_and_bptt/exercises/`

### [06.04 — Scaled Dot-Product Attention & Causal Masking](./04_attention_from_scratch/index.html)
- **Intuition:** Attention connects every token pair in O(1) path length via differentiable query-key-value lookup.
- **Industry:** Core kernel behind Transformers, VLMs, and Diffusion Cross-Attention.
- **Exercises:** 1 tasks in `./04_attention_from_scratch/exercises/`
