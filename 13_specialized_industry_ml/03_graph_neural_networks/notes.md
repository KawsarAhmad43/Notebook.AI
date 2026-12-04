# 13.03 — Graph Neural Networks (GCN, GraphSAGE, GAT)

## 1. What You Will Learn & Real ML Problem

Imagine you work on payment fraud at Stripe or PayPal. A fraudster creates 15 new accounts using slightly different names, normal-looking transaction amounts, and clean email domains. If you inspect **each account in isolation** as a row in a tabular dataset (XGBoost / MLP), every single account looks legitimate.

Now look at the **relationships (edges)** between accounts: 12 of those 15 accounts logged in from the same device fingerprint or transferred money to each other in a tight ring. Flat tabular models are blind to that topology unless you hand-engineer brittle SQL aggregations.

In this lesson, you will learn how **Graph Neural Networks (GNNs)** pass messages along edges to turn neighborhood structure into learned embeddings—comparing **GCN**, **GraphSAGE**, and **GAT**, understanding **over-smoothing** and **heterogeneous graphs**, and seeing why billion-edge production systems require **neighbor sampling**.

---

## 2. Watch It Break (Minimal Example)

Suppose you have a 3-node line graph `0 -- 1 -- 2` where node `0` is a known fraudster (`feat = [1.0]`), and nodes `1` and `2` look clean (`feat = [0.0]`):

```python
# Tabular-only model sees each node's own feature vector independently:
feats = [[1.0], [0.0], [0.0]]  # only node 0 has a fraud flag

# Node 1 is directly connected to Node 0, and Node 2 is 2 hops away.
# Tabular classifier predicts on feats[1] = [0.0] and feats[2] = [0.0]:
# It treats Node 1 and Node 2 identically to completely isolated clean users!

# Even worse: if you try full-batch GCN on a 100-million-node graph:
# A_norm @ X requires storing the full (100M x 100M) adjacency or full-graph
# activations in GPU VRAM -> immediate Out-Of-Memory (OOM) crash!
```

**Why it broke:** Two separate failures happen here:
1. Tabular models ignore **graph topology** (who connects to whom).
2. Naive full-batch GCNs try to load the entire graph into GPU memory at once, which crashes on real-world graphs with millions or billions of edges.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. The Message-Passing Blueprint

Every GNN layer updates each node `v` by collecting ("aggregating") vectors from its neighbors `N(v)` and combining them with `v`'s own vector:

```text
  Neighbors N(v) = {u1, u2, u3}
     h_u1^(l)   h_u2^(l)   h_u3^(l)
        \         |         /
         v        v        v
       [  AGGREGATE(neighbors)  ]
                  |
                  v  m_v^(l)
       [ UPDATE(h_v^(l), m_v^(l)) ]  --->  h_v^(l+1) = sigma(W * ...)
```

The general update equation is:

```text
h_v^(l+1) = sigma( W * AGG({ h_u^(l) : u in N(v) U {v} }) )
```

One GNN layer sees **1-hop** neighbors. Two GNN layers see **2-hop** neighbors (friends of friends).

### B. GCN vs GraphSAGE vs GAT

1. **GCN (Graph Convolutional Network):**
   Adds self-loops (`A_hat = A + I`) and normalizes symmetrically by node degrees (`deg_hat[i] = len(N(i)) + 1`):
   ```text
   H^(l+1) = sigma( D^{-1/2} A_hat D^{-1/2} H^(l) W )
   ```
   *Concrete example:* If node `0` (degree 1, `deg_hat=2`) connects to hub node `1` (degree 2, `deg_hat=3`), the edge weight is `1 / sqrt(2 * 3) = 0.408`. Dividing by `sqrt(deg_i * deg_j)` prevents high-degree hubs from exploding activation magnitudes.
   *Limitation:* **Transductive** and **full-batch**—hard to scale to billion-edge graphs or unseen nodes without recomputing the full matrix.

2. **GraphSAGE (Sample and Aggregate):**
   Instead of normalizing the whole graph, GraphSAGE **samples** a fixed number `k` of neighbors per hop (e.g., `k=10` at hop 1, `k=5` at hop 2) and **concatenates** the node's own vector with its sampled neighbor mean:
   ```text
   h_v^(l+1) = sigma( W * [ h_v^(l) || mean_{u in S(v)} h_u^(l) ] )
   ```
   *Why industry loves it:*
   - **Mini-batchable:** Each target node only pulls `10 * 5 = 50` nodes instead of the whole graph.
   - **Inductive:** Can score brand-new accounts/transactions immediately using their features and edges without retraining.

3. **GAT (Graph Attention Network):**
   Not all neighbors are equally informative (e.g., a shared device is stronger fraud signal than a random P2P transfer). GAT learns **attention weights** `alpha_{ij}` over neighbors:
   ```text
   e_{ij}     = LeakyReLU( a_self^T (W h_i) + a_neigh^T (W h_j) )
   alpha_{ij} = softmax_j( e_{ij} )   over j in N(i) U {i}
   h_i^(l+1)  = sigma( sum_j alpha_{ij} W h_j )
   ```

### C. Over-Smoothing & Heterogeneous Graphs

- **Over-Smoothing:** If you stack 10 or 30 GNN layers, every node's receptive field covers almost the entire connected component. Repeated averaging acts like a low-pass filter, and **all node embeddings converge to nearly the same vector** (average pairwise cosine similarity -> `1.0`). In practice, most production GNNs use **2 to 3 layers** plus residual/skip connections.
- **Heterogeneous Graphs:** Real industry graphs have multiple node types (`User`, `Device`, `Merchant`, `Card`) and edge types (`USES_DEVICE`, `PAID_AT`). **Hetero-GNNs (R-GCN, HGT)** learn a separate weight matrix `W_r` per relation type `r` before aggregating across relations.

---

## 4. Code Walkthrough

1. **`implementations/gnn_fraud_scratch.py` (Pure Python):**
   - `build_fraud_ring_graph`: Creates 120 nodes (40 fraudsters, 80 legitimate) with noisy 4-dim tabular features and dense intra-class fraud-ring edges.
   - `gcn_propagate`: Computes `D^{-1/2} (A + I) D^{-1/2} X` explicitly node-by-node.
   - `graphsage_concat_features`: Concatenates `[h_v || mean(N(v))]` (defaulting to zeros for isolated nodes), then trains a logistic classifier on 2-hop GraphSAGE features vs tabular-only features.
   - `average_pairwise_cosine`: Shows cosine similarity climbing toward `1.0` as GCN propagation steps increase from `0` to `30` (over-smoothing).

2. **`implementations/gnn_pytorch.py` (Production PyTorch):**
   - `GCNLayer`: Implements `adj_norm @ self.linear(x)` for `(N, in_dim) -> (N, out_dim)`.
   - `GraphSAGELayer` & `sample_neighbors`: Concatenates `x` and `adj_row_norm @ x` into `(N, 2 * in_dim)` and projects via `nn.Linear`; `sample_neighbors` caps per-node fan-out at `k`.
   - `GATLayer`: Computes decomposed attention logits `e_self + e_neigh`, applies `LeakyReLU`, masks non-edges with `-1e9`, and applies `F.softmax(e, dim=-1) @ h`.
   - `__main__`: Trains a 2-layer `GraphSAGEClassifier` vs a `Tabular MLP` on the synthetic fraud ring.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **Depth:** Stick to **2–3 GNN layers**. If you need longer-range context, add **skip/residual connections** or **Jumping Knowledge (JK-Net)** rather than stacking 10 layers.
- **Scale:** Use **GraphSAGE neighbor sampling** (or PinSAGE random-walk sampling) for any graph above ~1M edges. Full-batch GCN will OOM.
- **Feature Engineering Still Matters:** GNNs amplify good node/edge features; combining GBDT tabular features + GNN graph embeddings often beats either alone.

### Common Interview Traps
1. **Training full-batch GCN on billion-edge graphs:** Always explain mini-batch neighbor sampling (`O(k^L)` nodes per target) and **neighborhood explosion** (why `k` must stay small, e.g., `[15, 10]`, for `L=2`).
2. **Transductive Leakage:** In node classification, if you compute normalization statistics or edge-based features using **test-set labels** or future edges (in temporal transaction graphs, using tomorrow's edges to predict today's fraud!), you leak the future. Always filter edges by timestamp `<= t`.
3. **Ignoring Cold-Start / Isolated Nodes:** Always handle degree-0 nodes cleanly (default neighbor mean to zero vector or rely on self-loop `h_v`).

### Practice Plan
1. Run the pure-Python fraud ring & over-smoothing demo:
   ```powershell
   python 13_specialized_industry_ml/03_graph_neural_networks/implementations/gnn_fraud_scratch.py
   ```
2. Complete all 5 functions in `exercises/ex_01_gnn_message_passing.py`.
3. Run the automated verification suite:
   ```powershell
   python 13_specialized_industry_ml/03_graph_neural_networks/exercises/verify_ex_01.py
   ```
