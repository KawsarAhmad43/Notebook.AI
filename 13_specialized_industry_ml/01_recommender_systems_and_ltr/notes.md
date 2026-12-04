# 13.01 — Recommender Systems, Two-Tower Retrieval & Search Ranking

## 1. What You Will Learn & Real ML Problem

Imagine you run recommendations for a video platform with **50 million active videos** and **100 million daily users**. When a user opens the home feed, you have **50 milliseconds** to pick the top 20 videos they will actually watch.

If you try to run a big neural network (with user history, video metadata, device type, and time of day) on all 50 million videos for a single request, you would need 50 million forward passes per user visit. Even at 10 microseconds per item, that is **500 seconds** per page load—completely impossible.

On the other hand, if you only use a tiny linear model, it will miss subtle feature interactions (like "this user watches short coding tutorials on mobile at 11 PM, but long documentaries on TV on Sunday").

In this lesson, you will learn how YouTube, TikTok, Meta, and Amazon solve this using a **4-stage funnel**, **Two-Tower Neural Retrieval**, **DLRM-style Heavy Ranking**, **Learning-to-Rank (NDCG@K)**, and **Position Bias correction**.

---

## 2. Watch It Break (Minimal Example)

Suppose you train a click-prediction ranker directly on logged feed data without correcting for **where** each item was shown. Look at what happens:

```python
# Logged feed data: users only click items they actually look at.
# Examination probability (propensity) drops sharply down the page:
propensity = {1: 0.90, 2: 0.60, 3: 0.40, 4: 0.25}

# Item A is mediocre (true relevance = 0.30), but was shown at Rank 1.
# Item B is great (true relevance = 0.70), but was buried at Rank 4.
observed_ctr_A = propensity[1] * 0.30  # 0.270
observed_ctr_B = propensity[4] * 0.70  # 0.175

# A naive ranker trained on raw clicks concludes:
assert observed_ctr_A > observed_ctr_B  # 0.270 > 0.175 -> ranks A above B!
```

**Why it broke:** Raw clicks confound **relevance** with **position**. Because users rarely scroll to Rank 4, Item B received fewer clicks even though users who actually saw it liked it more than twice as much (`0.70` vs `0.30`). Training on raw clicks locks in a self-reinforcing feedback loop where mediocre items at the top stay at the top forever.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. The 4-Stage Recommender Funnel

To score 50 million items in 50 ms, production systems split the job into four progressively smaller, smarter stages:

```text
  50,000,000 items (Full Catalog)
         |
         v  [Stage 1: Candidate Generation / Retrieval]  (~5 ms)
            Two-Tower Neural Net + Approximate Nearest Neighbor (FAISS/ScaNN)
            Picks ~1,000 candidates using fast dot products.
         |
         v  [Stage 2: Pre-Ranking]  (~5 ms)
            Lightweight distilled model / small dot-product scorer.
            Narrows 1,000 -> ~200 items.
         |
         v  [Stage 3: Heavy Ranking]  (~25 ms)
            DLRM / DeepFM / Cross-Network with full user-item cross features.
            Scores 200 items accurately -> predicts P(click), P(watch_time).
         |
         v  [Stage 4: Re-Ranking]  (~5 ms)
            Business rules, diversity (MMR), freshness, deduplication, ad slots.
            Outputs final top 20 items to the user.
```

### B. Collaborative Filtering, ALS, and BPR

Before deep learning, recommendations relied on **Matrix Factorization**: represent each user `u` as a vector `p_u` of shape `(D,)` and each item `i` as a vector `q_i` of shape `(D,)`, so predicted affinity is `dot(p_u, q_i)`.

- **ALS (Alternating Least Squares):** Used for explicit ratings or weighted implicit confidence. Freeze item vectors `Q` and solve closed-form least squares for user vectors `P`, then freeze `P` and solve for `Q`.
- **BPR (Bayesian Personalized Ranking):** Most real-world data is **implicit feedback** (clicks, watches—you never observe "explicit dislike", only "clicked" vs "not clicked"). BPR trains on triplets `(user u, positive item i+, negative item i-)` so the positive scores higher than the negative:

```text
diff = dot(p_u, q_pos) - dot(p_u, q_neg)
L_BPR = -log(sigmoid(diff)) = log(1 + exp(-diff))
```

If `dot(u, pos) = 2.0` and `dot(u, neg) = 0.5`, then `diff = 1.5` and `L_BPR = log(1 + exp(-1.5)) = 0.201`. If the negative scores higher (`diff = -2.0`), loss jumps to `2.127`, pushing `p_u` toward `q_pos` and away from `q_neg`.

### C. Two-Tower Retrieval & In-Batch Negatives

Matrix factorization only uses IDs—it fails completely on **cold-start** items (a brand-new video with zero clicks). **Two-Tower Retrieval** fixes this by replacing ID lookup tables with two separate neural networks:

```text
  User Features (ID, history, country)       Item Features (ID, title, tags, creator)
                 |                                              |
                 v                                              v
           [User Tower MLP]                               [Item Tower MLP]
                 |                                              |
                 v                                              v
        u = L2_norm(out)  (B, D)                       v = L2_norm(out)  (B, D)
                 \                                              /
                  \---------> Cosine Similarity = u @ v.T <----/
                                     (B, B) matrix
```

Because the two towers never mix inside the hidden layers, we can **precompute** `v` for all 50 million items offline and index them in an ANN (Approximate Nearest Neighbor) index like FAISS or ScaNN. At serving time, we only run the User Tower **once** to get `u` and query the ANN index in ~5 ms.

**In-Batch Negatives (InfoNCE):** Given a batch of `B` positive pairs `(u_i, v_i)`, we compute the `(B, B)` similarity matrix `logits = (U @ V.T) / tau`, where `tau` (temperature, e.g., `0.07` to `0.2`) sharpens the distribution. The diagonal `(i, i)` is the positive pair; all `B - 1` off-diagonal items in the batch act as free negatives:

```text
L_InfoNCE = CrossEntropy(logits, labels=[0, 1, ..., B-1])
```

**Watch out for Sampling Bias (log-Q correction):** Popular items appear in batches far more often, so they get pushed down as negatives too aggressively. Subtracting `log P(item_j)` from column `j` of `logits` (`logits[:, j] -= log(Q_j)`) corrects this popularity bias.

### D. DLRM / DeepFM for Stage-3 Heavy Ranking

A Two-Tower model compresses the entire user and entire item into single `D`-dimensional vectors before they ever interact. That bottleneck loses fine-grained cross signals (e.g., `user_device == "TV"` AND `video_length > 40min`).

In Stage 3, we only have ~200 candidates, so we can afford **early feature interaction**. **DLRM (Deep Learning Recommendation Model)** embeds every sparse categorical field (`user_id`, `item_id`, `category`, `device`) into `(B, D)`, passes dense numerical features through a Bottom MLP to `(B, D)`, stacks all `F` vectors into `(B, F, D)`, and computes **all pairwise dot products** `(B, F, D) @ (B, D, F) -> (B, F, F)`. The upper triangle (`F*(F-1)/2` scalar interactions) is concatenated with the dense vector and fed to a Top MLP.

### E. Learning-to-Rank (LTR) & NDCG@K

Rankers are trained in one of three paradigms:
1. **Pointwise:** Predict `P(click)` per `(user, item)` independently (binary cross-entropy). Fast, well-calibrated probabilities, ignores relative ordering.
2. **Pairwise:** Predict which of two items `(i, j)` should rank higher (BPR, RankNet, LambdaRank).
3. **Listwise:** Optimize the full permutation's metric directly (ListNet, Softmax Cross-Entropy over a slate).

To evaluate ranking quality at the top of the page, we use **NDCG@K (Normalized Discounted Cumulative Gain)**:

```text
DCG@K  = sum_{i=0}^{K-1} (2^{rel_i} - 1) / log2(i + 2)
NDCG@K = DCG@K / IDCG@K
```

Concrete example: suppose `K = 3`, relevant items are `{10, 20}`, and our model outputs `[10, 99, 20]`.
- Binary relevances: `[1, 0, 1]`.
- `DCG@3 = (2^1 - 1)/log2(2) + 0 + (2^1 - 1)/log2(4) = 1.0 + 0.5 = 1.5`.
- Ideal ordering puts both relevant items first: `[1, 1, 0]`.
- `IDCG@3 = 1.0/log2(2) + 1.0/log2(3) = 1.0 + 0.6309 = 1.6309`.
- `NDCG@3 = 1.5 / 1.6309 = 0.9197`.

### F. Position Bias & Inverse Propensity Scoring (IPS)

In Section 2, Item A at Rank 1 had `CTR = 0.270` (`propensity = 0.90`) and Item B at Rank 4 had `CTR = 0.175` (`propensity = 0.25`). Dividing each observed click by its rank propensity `p_k` (estimated via small randomized swap experiments):

```text
IPS_A = 0.270 / 0.90 = 0.30
IPS_B = 0.175 / 0.25 = 0.70
```

IPS recovers the exact true relevance ordering (`B > A`).

---

## 4. Code Walkthrough

1. **`implementations/two_tower_bpr_scratch.py` (Pure Python):**
   - `dcg_at_k` & `ndcg_at_k`: Exact implementation of the `log2(idx + 2)` discount and ideal-ordering normalization.
   - `bpr_step`: Numerically stable pairwise BPR loss and SGD update using branched `exp` so large negative differences never overflow.
   - `PurePythonTwoTower.train_in_batch_step`: Computes `(B, B)` cosine similarity logits divided by `temperature`, applies stable log-sum-exp softmax, and updates user/item embeddings.
   - `demonstrate_position_bias`: Reproduces the Rank 1 vs Rank 4 IPS calculation.

2. **`implementations/two_tower_pytorch.py` (Production PyTorch):**
   - `UserTower` & `ItemTower`: Concatenate ID embeddings with dense features, project via MLP, and return `F.normalize(out, p=2, dim=-1)` of shape `(B, D)`.
   - `in_batch_infonce_loss`: Computes `(user_vecs @ item_vecs.T) / temperature`, applies optional `item_log_probs` (log-Q correction), and runs `F.cross_entropy` against `torch.arange(B)`.
   - `DLRMRanker`: Stacks `dense_repr` and sparse field embeddings into `(B, F, D)`, computes `torch.bmm` pairwise dot products, extracts `torch.triu_indices(..., offset=1)`, and feeds the Top MLP.
   - `evaluate_retrieval`: Masks out training-seen items (`-1e9`), takes `torch.topk(..., k=10)`, and computes `Recall@10` and `NDCG@10`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **Retrieval vs Ranking:** Never put cross-features (like `user_age * item_price`) inside a Two-Tower model—that breaks the ability to precompute item vectors for ANN search. Save cross-features for Stage 3 (DLRM/DeepFM).
- **Cold-Start:** Use content features (text/image embeddings, category, creator ID) in the Item Tower and session/context features in the User Tower so new users and new items still get meaningful embeddings without historical ID interactions.
- **Calibration:** Stage 3 rankers often need well-calibrated `P(click)` or `P(conversion)` (for ad auctions or multi-objective blending like `w1 * P(click) + w2 * E[watch_time]`). Pointwise BCE + calibration (isotonic/Platt) is standard here, whereas Stage 1 retrieval only cares about relative ordering.

### Common Interview Traps
1. **Training on raw clicks without position/selection bias correction:** Always mention propensity weighting (IPS) or adding `position` as a feature during training and setting it to a constant (or dropping it) at serving time.
2. **Offline-Online Metric Mismatch:** Optimizing offline AUC/NDCG on clicks alone can hurt long-term retention (clickbait!). Production teams pair click models with watch-time, satisfaction surveys, and negative signals (skip/hide), then validate via online A/B tests.
3. **In-batch negatives without log-Q correction:** Popular items get penalized too hard because they appear as negatives in almost every batch.

### Practice Plan
1. Run the pure-Python demo:
   ```powershell
   python 13_specialized_industry_ml/01_recommender_systems_and_ltr/implementations/two_tower_bpr_scratch.py
   ```
2. Complete all 6 functions in `exercises/ex_01_two_tower_ltr.py` (`l2_normalize`, `dcg_at_k`, `ndcg_at_k`, `bpr_pair_loss`, `in_batch_softmax_loss`, `retrieve_top_k`).
3. Verify your solution:
   ```powershell
   python 13_specialized_industry_ml/01_recommender_systems_and_ltr/exercises/verify_ex_01.py
   ```
