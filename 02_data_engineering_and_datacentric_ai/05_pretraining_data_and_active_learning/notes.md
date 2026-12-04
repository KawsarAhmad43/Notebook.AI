# 02.05 — Web-Scale Curation, MinHash Dedup & Active Learning

## 1. What You Will Learn & Real ML Problem

Modern LLM breakthroughs (FineWeb, Llama-3, Dolma) came heavily from **data curation**, not architecture tweaks. Raw web scrapes like CommonCrawl are full of SEO spam, boilerplate cookie banners, personally identifiable information (PII), and millions of near-duplicate pages (e.g., the same article scraped with different sidebar timestamps).

Training on duplicated text causes **memorization**, wastes compute, and silently inflates benchmark scores if test prompts appear in train. Yet:
- **Exact hashing** (`sha256(doc)`) misses a duplicate where a single word or date changed.
- **Pairwise Jaccard similarity** across $N = 10\text{M}$ documents requires $N(N-1)/2 \approx 5 \times 10^{13}$ comparisons—which would take months.

Meanwhile, for supervised fine-tuning or classification with a tight labeling budget (say, 500 human labels out of 100k examples), random sampling wastes most of your budget on easy examples the model already gets right.

In this lesson, you will learn **heuristic quality & PII filtering**, **$O(N)$ MinHash + LSH near-duplicate removal**, and **Active Learning (uncertainty + diversity sampling)**.

---

## 2. Watch It Break (Minimal Example)

Here is why naive deduplication fails on real web text:

```python
docs = [
    "Breaking news: AI model achieves 95% accuracy on benchmark. Copyright 2025.",
    "Breaking news: AI model achieves 95% accuracy on benchmark. Copyright 2026.",
]

# BUG: Exact hash treats these 95%-identical documents as completely unique!
unique_docs = list({hash(d): d for d in docs}.values())
print(len(unique_docs))  # -> 2 (failed to deduplicate!)

# And fixing it with pairwise Jaccard(d_i, d_j) is O(N^2):
# At N = 1,000,000 docs, that is 500 BILLION comparisons.
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Heuristic Quality Filtering & PII Scrubbing

Before expensive deduplication, cheap linear-time rules remove obvious garbage:
1. **Length & word-count filters:** Drop documents with `< 30` words or average word length `> 20` (minified JS/base64 blobs).
2. **Repetition / boilerplate ratio:** If the same 3-gram repeats excessively or >30% of lines end in `...`, drop it.
3. **PII Scrubbing:** Replace emails, phone numbers, and IP addresses with `<EMAIL>`, `<PHONE>`, `<IP>` tokens so models don't memorize private user data.

### B. MinHash + Locality-Sensitive Hashing (LSH) in $O(N)$

```text
Document A ──> 3-word Shingles ──> MinHash (K=128 ints) ──> Split into b=16 bands (r=8 rows)
                                                                |
   Band 0: [h0..h7]   ──hash──> Bucket "B0_9a3f"  <── collision = Candidate Pair!
   Band 1: [h8..h15]  ──hash──> Bucket "B1_12c0"
   ...
   Band 15:[h120..127]──hash──> Bucket "B15_7e11"
```

1. **Shingling:** Convert a document into a set of overlapping $k$-word n-grams (e.g., $k=3$ or $k=5$).
2. **MinHash Theorem:** For a random hash function $h$, the probability that two sets $A$ and $B$ have the exact same minimum hash value equals their Jaccard similarity:
   $$\Pr\big[\min_{x \in A} h(x) = \min_{y \in B} h(y)\big] = \frac{|A \cap B|}{|A \cup B|} = \text{Jaccard}(A, B)$$
   Using $K = 128$ independent hash functions compresses any document into a fixed **128-integer signature**.
3. **LSH Banding ($b$ bands $\times$ $r$ rows):** Split the 128 integers into $b = 16$ bands of $r = 8$ integers each. Hash each band into a bucket. Two documents become a **candidate pair** if they collide in **at least 1 band**.
4. **The S-Curve Guarantee:** The probability of becoming a candidate pair at Jaccard similarity $s$ is:
   $$P(\text{candidate} \mid s) = 1 - (1 - s^r)^b$$
   **Concrete numbers** ($b = 16, r = 8$):
   - Near-duplicate ($s = 0.85$): $1 - (1 - 0.85^8)^{16} \approx \mathbf{99.1\%}$ caught!
   - Unrelated ($s = 0.20$): $1 - (1 - 0.20^8)^{16} \approx \mathbf{0.004\%}$ false candidates!
5. **Exact Verification:** Only check exact Jaccard similarity on the tiny set of candidate pairs, then drop duplicates via connected components / Union-Find.

### C. Active Learning (Data Flywheel)

When you have a small labeling budget $B$, score every unlabeled example with your current model and pick the most informative ones:
- **Binary Uncertainty / Entropy Sampling:**
  $$H(p) = -\big(p \log_2 p + (1 - p) \log_2 (1 - p)\big)$$
  Maximum entropy ($H = 1.0$) occurs at $p = 0.50$ (maximum confusion); confident predictions ($p = 0.99$ or $0.01$) have $H \approx 0.08$.
- **Diversity / Core-Set Guard:** Pure uncertainty sampling can pick 500 near-identical borderline examples. Always deduplicate or cluster first, then pick high-entropy examples across distinct clusters.

---

## 4. Code Walkthrough

### 1. `implementations/minhash_lsh_active_learning.py` (Pure Python, Zero Dependencies)
- `quality_filter_and_scrub_pii()`: Filters short/spammy documents and scrubs email/IP PII with regexes.
- `word_shingles()` & `compute_minhash_signature()`: Builds 3-word shingles and computes a $K$-hash signature using fast 64-bit modular hashing (`(a * h + b) % PRIME`).
- `lsh_deduplicate()`: Groups documents into LSH bands ($b=16, r=8$), verifies exact Jaccard $\ge 0.85$ only on candidate pairs, and removes duplicates in near-linear time.
- `active_learning_select()`: Ranks unlabeled candidates by Shannon entropy $H(p)$ to select the highest-value examples for human labeling.

### 2. `implementations/dedup_benchmark_scale.py` (Scale Benchmark)
- Generates **10,000 noisy text documents** (with injected near-duplicates at >85% Jaccard similarity) and runs the MinHash LSH deduplicator, reporting runtime, candidate pairs checked vs $O(N^2)$ total pairs, and duplicate removal rate.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **Choosing $(b, r)$:** Increasing $b$ (more bands, fewer rows per band) lowers the similarity threshold—catching looser paraphrases at the cost of more candidate pairs to verify. Increasing $r$ raises the threshold (stricter near-duplicates, faster runtime).
- **Exact Dedup vs. MinHash LSH vs. Semantic Dedup:** Run **exact URL/hash dedup** first (cheapest), then **MinHash LSH** (catches template/boilerplate clones at billion-doc scale), and optionally **embedding-based clustering** (SemDeDup) on high-value subsets.

### Common Interview Traps
1. **Skipping deduplication before train/eval split:** If a document appears 10 times in CommonCrawl and lands in both train and validation, your perplexity/benchmark score is artificially inflated by memorization.
2. **Pure uncertainty sampling without diversity:** Selecting the top-$B$ highest-entropy points often selects $B$ copies of the same noisy outlier. Pair uncertainty with deduplication or k-means diversity.

### Practice Plan
1. Run the MinHash LSH + PII + Active Learning walkthrough:
   ```bash
   python 02_data_engineering_and_datacentric_ai/05_pretraining_data_and_active_learning/implementations/minhash_lsh_active_learning.py
   ```
2. Run the 10,000-document scale benchmark:
   ```bash
   python 02_data_engineering_and_datacentric_ai/05_pretraining_data_and_active_learning/implementations/dedup_benchmark_scale.py
   ```
3. Complete the exercise in `exercises/ex_01_minhash_lsh.py` and verify it:
   ```bash
   python 02_data_engineering_and_datacentric_ai/05_pretraining_data_and_active_learning/exercises/verify_ex_01.py
   ```
