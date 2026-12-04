# 06.02 — Lexical IR (BM25), Word2Vec & Applied NLP

## 1. What You Will Learn & Real ML Problem

Imagine you build a RAG search engine for your company's internal engineering runbooks using a state-of-the-art dense embedding model. An on-call engineer searches `"ERR-4092"` at 3 AM—and gets **zero relevant results**, because the embedding model's tokenizer chopped `"ERR-4092"` into `["ERR", "-", "409", "2"]` and averaged them into a generic vector!

Meanwhile, when someone searches `"running out of GPU memory"`, a pure keyword search misses the doc titled `"Fixing CUDA VRAM Exhaustion"` because the exact words `"GPU"` and `"memory"` never appear.

Modern production search solves both problems by combining **BM25 lexical scoring**, **dense Bi-Encoder retrieval**, and **Cross-Encoder reranking**. In this lesson, you will build BM25 and Word2Vec Skip-gram with Negative Sampling from scratch, understand BIO tagging for NER, and see how two-stage retrieval works in practice.

---

## 2. Watch It Break (Minimal Example)

```python
# Why naive TF-IDF fails on long documents and repeated spam:
# Doc A (10 words):   "CUDA error" mentioned 2 times.
# Doc B (1000 words): "CUDA error" mentioned 20 times (a noisy log dump).
#
# Raw TF-IDF gives Doc B 10x the term frequency score of Doc A,
# even though Doc A is a crisp 10-word runbook and Doc B is a log dump!
#
# Similarly, a dense Bi-Encoder given "ERR-4092" has no learned semantic
# neighborhood for an arbitrary error code and ranks generic error docs higher.
```

BM25 fixes the TF-IDF failure with two knobs: **$k_1$ (term saturation)** and **$b$ (document length normalization)**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. BM25 Formula Decoded With Concrete Numbers

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

Let's unpack every piece:
1. **$\text{IDF}(t)$ (Inverse Document Frequency):** Rare terms matter more than common ones.
   $$\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
   If $N = 1000$ docs and `"ERR-4092"` appears in $\text{df} = 1$ doc, $\text{IDF} \approx 6.5$. If `"the"` appears in $900$ docs, $\text{IDF} \approx 0.10$.
2. **$k_1$ (Term Frequency Saturation, default $k_1 = 1.5$):**
   Suppose $|d| = \text{avgdl}$ (average doc length). Then the TF factor is $\frac{\text{tf} \cdot 2.5}{\text{tf} + 1.5}$:
   - $\text{tf} = 1 \implies 2.5 / 2.5 = 1.00$
   - $\text{tf} = 5 \implies 12.5 / 6.5 = 1.92$
   - $\text{tf} = 100 \implies 250 / 101.5 = 2.46$ (saturates at $k_1 + 1 = 2.5$!)
   Repeating a keyword 100 times barely beats mentioning it 5 times.
3. **$b$ (Length Normalization, default $b = 0.75$):**
   If a doc is $2\times$ longer than average ($|d|/\text{avgdl} = 2$), the denominator penalty grows to $k_1(1 - 0.75 + 0.75 \cdot 2) = 1.5 \cdot 1.75 = 2.625$, penalizing bloated docs. Setting $b = 0$ disables length normalization.

### B. Word2Vec: Skip-gram with Negative Sampling (SGNS)

Before Transformers, Word2Vec proved that predicting surrounding context words forces a lookup table $W_{\text{in}} \in \mathbb{R}^{V \times d}$ to encode geometry (`king - man + woman ≈ queen`).

Instead of computing a slow Softmax over $V = 100{,}000$ words at every step, SGNS turns it into binary logistic regression:
- Pick center word $c$ and true neighbor $w_{\text{pos}}$ (label $1$).
- Sample $k \approx 5$ random noise words $w_{\text{neg}}$ (label $0$).
- Update $v_c$ and $u_w$ via:
  $$\mathcal{L} = -\log \sigma(v_c \cdot u_{\text{pos}}) - \sum_{i=1}^{k} \log \sigma(-v_c \cdot u_{\text{neg}_i})$$

### C. Applied NLP: NER (BIO Tagging) & Two-Stage Retrieval

**Named Entity Recognition (NER)** labels spans using **BIO** tags so adjacent entities never merge:
```text
Tokens: ["OpenAI", "released", "GPT-4", "in", "San",   "Francisco"]
Tags:   ["B-ORG",  "O",        "B-MOD", "O",  "B-LOC", "I-LOC"    ]
```
`B-` marks the **Beginning** of an entity, `I-` marks **Inside** (continuation), and `O` marks **Outside**.

**Two-Stage Retrieval (Bi-Encoder vs. Cross-Encoder):**
```text
1,000,000 Docs
   │
   ├──► BM25 (Inverted Index, ~5 ms) ─────────┐
   │                                          ├──► RRF Fusion ──► Top 100 Candidates
   └──► Bi-Encoder (HNSW Vector Index, ~10 ms)┘                        │
                                                                       ▼
                                                        Cross-Encoder Reranker (~80 ms)
                                                        (Joint self-attention on [q; doc])
                                                                       │
                                                                       ▼
                                                                 Top 5 Results
```
- **Bi-Encoder:** Encodes $q$ and $d$ *independently* into vectors $e_q, e_d \in \mathbb{R}^d$. Precompute $e_d$ offline; at query time only do fast dot products.
- **Cross-Encoder:** Feeds `[CLS] query [SEP] doc [SEP]` together into a Transformer so every query token attends to every doc token. Far more accurate, but **cannot precompute**—running it over 1M docs would take hours!

---

## 4. Code Walkthrough

1. **`implementations/bm25_from_scratch.py`**:
   - `tokenize(text)` uses `r"[a-z0-9]+(?:-[a-z0-9]+)*"` so hyphenated codes like `err-4092` and `sku-991a` stay intact as single tokens.
   - `BM25Retriever.fit(documents)` builds an inverted index `self.postings[term] = [(doc_id, tf), ...]` so queries only touch documents containing at least one query term.
   - `BM25Retriever.score_query(query)` computes the exact $k_1$ saturation and $b$ length-normalized score per posting.
2. **`implementations/word2vec_and_hybrid_ir.py`**:
   - `SkipGramNegativeSampling.train_pair()` implements the exact SGNS forward loss and SGD gradient updates (`err_pos = p_pos - 1.0`, `err_neg = p_neg`) on `W_in` and `W_out`.
   - `reciprocal_rank_fusion(rankings, k=60)` merges BM25 and Bi-Encoder rankings without needing to calibrate their incompatible score scales (`score = sum 1 / (60 + rank)`).
   - `bio_tag_example()` converts `(start, end)` entity spans into `B-`/`I-`/`O` tag sequences.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Never ship pure dense search without lexical fallback** if users search product SKUs, error codes, legal citations, or person names.
- **Use RRF (`1 / (60 + rank)`)** as your first hybrid fusion baseline—it requires zero hyperparameter tuning across BM25 and cosine score scales.

### Common Interview Traps
1. **Running a Cross-Encoder on the full corpus:** Cross-Encoders scale as $O(N_{\text{docs}})$ forward passes per query. Always put BM25 + Bi-Encoder in Stage 1 and Cross-Encoder on Top-50/100 in Stage 2.
2. **Why BM25 beats raw TF-IDF:** TF-IDF grows linearly with term frequency and lacks document-length normalization $b$, letting long noisy documents dominate.

### Practice Plan
```powershell
python 06_nlp_and_sequence_models\02_lexical_ir_and_applied_nlp\implementations\bm25_from_scratch.py
python 06_nlp_and_sequence_models\02_lexical_ir_and_applied_nlp\implementations\word2vec_and_hybrid_ir.py
```
Then complete `exercises/ex_01_bm25_vs_dense.py` and run:
```powershell
python 06_nlp_and_sequence_models\02_lexical_ir_and_applied_nlp\exercises\verify_ex_01.py
```
