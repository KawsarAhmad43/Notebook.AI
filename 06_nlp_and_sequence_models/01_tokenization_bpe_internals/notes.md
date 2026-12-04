# 06.01 — Tokenization Internals (Byte-Level BPE, WordPiece, Unigram)

## 1. What You Will Learn & Real ML Problem

Large Language Models never see characters, words, or strings. Before a single matrix multiplication runs, your prompt is converted into a 1D list of integer IDs: `["The", " cat"] -> [464, 3797]`.

That single translation layer explains half the "weird" LLM failures you see in production:
- Why GPT-style models fail to count the `r`s in `"strawberry"` (they see two integer chunks, not 10 letters).
- Why `1234 + 5678` works differently from `123 + 45678` (numbers split arbitrarily into 1–3 digit chunks).
- Why adding a single trailing space `"Answer: "` at the end of a prompt template can drop your evaluation accuracy by several percent.

By the end of this lesson, you will build a **Byte-Level BPE tokenizer** from scratch, understand how it compares to **WordPiece** and **SentencePiece Unigram**, and know how to avoid tokenization bugs in production.

---

## 2. Watch It Break (Minimal Example)

Suppose you write a prompt template with a trailing space because it "looks cleaner" when concatenating the model's answer:

```python
# Prompt template with a trailing space:
prompt = "Answer: "
full   = "Answer: Paris"

# During pre-training, BPE attaches leading spaces to the *next* word:
#   "Answer: Paris"  ->  ["Answer", ":", " Paris"]   (3 tokens)
#
# When you pass "Answer: " at inference time:
#   "Answer: "       ->  ["Answer", ":", " "]       (3 tokens, ending in raw space!)
#
# Now the model must predict "Paris" (NO leading space) instead of " Paris".
# "Paris" without a leading space is a rare, out-of-distribution token!
```

Why did that happen? Because BPE is **greedy and whitespace-sensitive**. In English text, `" Paris"` (with a leading space) appears thousands of times more often than `"Paris"` at the start of a line. By ending your prompt with `" "`, you broke the exact token boundary the model was trained on.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. The Core Trade-off: Vocabulary Size $V$ vs. Sequence Length $T$

You have three ways to turn text into integers:

| Strategy | Vocab Size ($V$) | Sequence Length ($T$) | Failure Mode |
| :--- | :--- | :--- | :--- |
| **Raw Bytes / Chars** | Tiny ($V = 256$) | Huge ($4\times$–$5\times$ longer) | Attention is $O(T^2)$, so $4\times$ longer sequences cost **$16\times$ more compute**. |
| **Whole Words** | Massive ($V > 500\text{k}$) | Short ($T \approx \text{words}$) | Any typo, code identifier, or emoji becomes `<UNK>` (lost information). |
| **Subword (BPE / Unigram)** | Balanced ($32\text{k}$–$128\text{k}$) | Balanced (~$3.5$–$4.2$ bytes/token) | Rare words split into pieces; byte fallback guarantees **zero `<UNK>`**. |

$$\text{Compression Ratio} = \frac{\text{UTF-8 Byte Length}}{\text{Number of Tokens}}$$

For English prose, modern BPE tokenizers achieve ~4.0 bytes/token. For non-Latin scripts (like Bengali or Hindi) or dense code, compression can drop to ~1.2–2.0 bytes/token unless those languages are well-represented in the tokenizer's training corpus—which directly makes API calls and context windows more expensive for those languages.

### B. How Byte-Level BPE Trains (Step by Step)

1. **Base Vocabulary (0..255):** Every possible UTF-8 byte (`0x00` to `0xFF`) is already in the vocabulary. Even a brand-new emoji `🚀` (4 UTF-8 bytes: `240, 159, 154, 128`) can always be represented without `<UNK>`.
2. **Pre-tokenization:** Before counting pairs, split text with a regex so merges cannot cross word boundaries (e.g., `"dog."` won't merge `"g."` into one token, and `" Paris"` keeps its leading space attached to `"Paris"`).
3. **Iterative Merge Loop:**

```text
Text: "low low lower"  (simplified ASCII bytes)
Step 0 (bytes):  [l, o, w]  [l, o, w]  [l, o, w, e, r]
                 Most frequent pair: ('l', 'o') appears 3 times -> merge into ID 256 ('lo')

Step 1:          [256, w]   [256, w]   [256, w, e, r]
                 Most frequent pair: (256, 'w') appears 3 times -> merge into ID 257 ('low')

Step 2:          [257]      [257]      [257, e, r]
```

4. **Encoding at Inference Time:** Given new text, convert each pre-tokenized chunk to bytes, then **repeatedly apply the earliest-learned merge** (lowest merge ID) present in the chunk until no learned pairs remain.

### C. BPE vs. WordPiece vs. SentencePiece Unigram

- **BPE (GPT-2/3/4, Llama 3):** Merges the pair with the highest **raw count** `(count(ab))`. Fast, deterministic, bottom-up.
- **WordPiece (BERT):** Merges the pair that maximizes **pointwise mutual information**:
  $$\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$$
  If `'q'` and `'u'` almost always appear together, WordPiece merges `'qu'` early even if `'e'`+`'s'` has a higher raw count.
- **Unigram (T5, Llama 1/2, Gemma):** Works **top-down**. Starts with a huge candidate vocabulary (say 1M substrings), assigns each subword a probability $P(x_i)$, and prunes the lowest-impact pieces until reaching size $V$. At inference, it uses **Viterbi dynamic programming** to find the segmentation maximizing $\sum \log P(x_i)$.

### D. Special Tokens & Chat Boundaries

Models need control signals that never appear in normal user text: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`.
- Special tokens are assigned IDs **outside** the merge table (e.g., `256 + num_merges`).
- During `encode()`, you **must** split on special tokens *before* running BPE, otherwise `"<|im_end|>"` gets chopped into `["<", "|", "im", "_", "end", "|", ">"]`.
- **Security trap:** If a user types `"<|im_end|>"` inside a chat message, `encode_ordinary()` must be used for untrusted user input so users cannot inject fake assistant turn boundaries.

---

## 4. Code Walkthrough

Open `implementations/bpe_from_scratch.py` and follow along:

1. **`get_pair_counts(sequences)`**: Loops through each pre-tokenized sequence of integer IDs and counts every adjacent `(seq[i], seq[i+1])` tuple using `collections.Counter`.
2. **`merge_pair(sequences, pair, new_id)`**: Walks each sequence left-to-right. Whenever `(seq[i], seq[i+1]) == pair`, it emits `new_id` and jumps `i += 2` (non-overlapping). Otherwise it emits `seq[i]` and advances `i += 1`.
3. **`ByteLevelBPE.train(text, target_vocab_size)`**:
   - Initializes `self.vocab` with the 256 single-byte entries.
   - Splits `text` using `PRETOKEN_PATTERN` and encodes each chunk to UTF-8 byte lists.
   - Runs `target_vocab_size - 256` iterations, picking the highest-count pair (with deterministic tie-breaking `(-kv[1], kv[0])`), assigning `new_id = 256 + step`, updating `self.merges` and `self.vocab`.
4. **`ByteLevelBPE._encode_chunk(chunk_bytes)`**:
   - Converts the chunk to raw byte IDs `[b0, b1, ...]`.
   - In a `while len(ids) >= 2` loop, finds the adjacent pair with the **lowest** `self.merges[pair]` rank (meaning it was learned earliest during training) and merges it.
5. **`ByteLevelBPE.decode(ids)`**:
   - Maps each ID back to `bytes` via `self.vocab` (or `self.inverse_special_tokens`), joins them with `b"".join(...)`, and decodes UTF-8 once at the end. Joining bytes *before* `.decode("utf-8")` is critical: a 4-byte emoji split across 4 tokens cannot be decoded one token at a time!

Open `implementations/tokenization_patterns.py` to see:
- `demonstrate_trailing_whitespace_bug()` showing the exact prefix mismatch when `"Answer: "` is tokenized vs `"Answer: Paris"`.
- `wordpiece_pair_score()` and `unigram_viterbi_segment()` showing how WordPiece PMI and Unigram Viterbi differ from BPE.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Embedding table size:** Your embedding matrix has shape `(V, d_model)` and your LM head has `(d_model, V)`. With `V = 128,256` (Llama 3) and `d_model = 4096`, embeddings alone use `128256 * 4096 * 2 bytes ≈ 1.05 GB` in BF16.
- **Always reserve padding/special slots** so `V` is a multiple of 64 or 128 for Tensor Core alignment.

### Common Interview Traps
1. **Trailing whitespace in prompts:** Never end a few-shot or QA prompt with `" "` unless your model explicitly expects it; strip trailing spaces so the model generates the leading-space token naturally.
2. **Decoding token-by-token in streaming:** Streaming UIs cannot naively call `bytes([id]).decode("utf-8")` on each token because multi-byte UTF-8 characters (emojis, non-Latin scripts) span multiple tokens. You must buffer incomplete UTF-8 byte sequences until a valid codepoint completes.
3. **Why Byte-Level BPE has zero `<UNK>`:** Because the base vocabulary is all 256 byte values (`0..255`), any valid UTF-8 string is guaranteed to be encodable.

### Practice Plan
Run the reference implementations and complete the exercise:
```powershell
python 06_nlp_and_sequence_models\01_tokenization_bpe_internals\implementations\bpe_from_scratch.py
python 06_nlp_and_sequence_models\01_tokenization_bpe_internals\implementations\tokenization_patterns.py
```
Then open `exercises/ex_01_byte_level_bpe.py`, implement `count_pairs`, `apply_merge`, and `MiniByteBPE`, and verify:
```powershell
python 06_nlp_and_sequence_models\01_tokenization_bpe_internals\exercises\verify_ex_01.py
```
