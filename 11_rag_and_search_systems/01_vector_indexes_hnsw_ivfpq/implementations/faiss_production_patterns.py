"""
Production Vector DB & FAISS Patterns: Flat, HNSW, IVF-PQ, and Index Tuning.

Uses FAISS + NumPy when available, and falls back cleanly to our pure-Python
from-scratch engine so you can run and inspect every pattern anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

try:
    import faiss  # type: ignore
    import numpy as np  # type: ignore

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

from vector_indexes_scratch import (
    FlatIndex,
    HNSWIndex,
    IVFPQIndex,
    generate_clustered_vectors,
    l2_normalize,
    recall_at_k,
)


@dataclass
class IndexBudget:
    num_vectors: int
    dim: int
    hnsw_m: int = 32
    pq_subspaces: int = 64
    pq_bits: int = 8

    def raw_float32_gb(self) -> float:
        return (self.num_vectors * self.dim * 4) / (1024 ** 3)

    def hnsw_float32_gb(self) -> float:
        # Vectors + ~2*M edges per node (4 bytes per neighbor ID)
        vec_bytes = self.num_vectors * self.dim * 4
        graph_bytes = self.num_vectors * (2 * self.hnsw_m) * 4
        return (vec_bytes + graph_bytes) / (1024 ** 3)

    def ivf_pq_gb(self) -> float:
        # RAM_PQ = N * M_subspaces * (bits / 8) + 8-byte IDs
        pq_bytes = self.num_vectors * self.pq_subspaces * (self.pq_bits / 8)
        id_bytes = self.num_vectors * 8
        return (pq_bytes + id_bytes) / (1024 ** 3)

    def binary_1bit_gb(self) -> float:
        # 1 bit per dimension
        return (self.num_vectors * (self.dim / 8)) / (1024 ** 3)


def recommend_faiss_factory(num_vectors: int, dim: int, ram_limit_gb: float) -> str:
    """
    Rule-of-thumb FAISS index_factory selector used in production search systems.
    """
    budget = IndexBudget(num_vectors=num_vectors, dim=dim)
    if num_vectors < 50_000:
        return "Flat"
    if budget.hnsw_float32_gb() <= ram_limit_gb:
        return "HNSW32,Flat"
    nlist = int(4 * math.sqrt(num_vectors))
    # Ensure dim is divisible by M_sub
    m_sub = 64 if dim % 64 == 0 else (32 if dim % 32 == 0 else 16)
    if budget.ivf_pq_gb() <= ram_limit_gb:
        return f"IVF{nlist},PQ{m_sub}"
    return f"IVF{nlist},PQ{m_sub}x4fs"  # 4-bit fast-scan PQ


def run_production_demo() -> None:
    print(f"FAISS installed: {HAS_FAISS}")
    n_docs, dim, k = 1000, 32, 10

    if HAS_FAISS:
        rng = np.random.default_rng(42)
        docs = rng.standard_normal((n_docs, dim)).astype("float32")
        faiss.normalize_L2(docs)
        queries = rng.standard_normal((20, dim)).astype("float32")
        faiss.normalize_L2(queries)

        # 1. Exact Inner Product (== Cosine on L2-normalized vectors)
        flat = faiss.IndexFlatIP(dim)
        flat.add(docs)
        _, exact_ids = flat.search(queries, k)

        # 2. HNSW
        hnsw = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 64
        hnsw.hnsw.efSearch = 32
        hnsw.add(docs)
        _, hnsw_ids = hnsw.search(queries, k)

        # 3. IVF-PQ (requires training!)
        quantizer = faiss.IndexFlatIP(dim)
        ivfpq = faiss.IndexIVFPQ(quantizer, dim, 16, 8, 8)
        ivfpq.train(docs)
        ivfpq.add(docs)
        ivfpq.nprobe = 4
        _, pq_ids = ivfpq.search(queries, k)

        hnsw_rec = np.mean([len(set(h) & set(e)) / k for h, e in zip(hnsw_ids, exact_ids)])
        pq_rec = np.mean([len(set(p) & set(e)) / k for p, e in zip(pq_ids, exact_ids)])
        print(f"FAISS HNSW Recall@{k}:   {hnsw_rec:.3f}")
        print(f"FAISS IVF-PQ Recall@{k}: {pq_rec:.3f}")
    else:
        docs = generate_clustered_vectors(n=n_docs, dim=dim, n_clusters=16, seed=42)
        queries = generate_clustered_vectors(n=20, dim=dim, n_clusters=16, seed=101)

        flat = FlatIndex(dim)
        flat.add(docs)
        hnsw = HNSWIndex(dim, m=8, ef_construction=40, ef_search=32)
        hnsw.add(docs)
        ivfpq = IVFPQIndex(dim, nlist=16, m_sub=8, bits=4, nprobe=4)
        ivfpq.train(docs[:400])
        ivfpq.add(docs)

        exact_res = [flat.search(q, k) for q in queries]
        hnsw_rec = sum(recall_at_k(hnsw.search(q, k), exact_res[i], k) for i, q in enumerate(queries)) / len(queries)
        pq_rec = sum(recall_at_k(ivfpq.search(q, k), exact_res[i], k) for i, q in enumerate(queries)) / len(queries)
        print(f"Fallback HNSW Recall@{k}:   {hnsw_rec:.3f}")
        print(f"Fallback IVF-PQ Recall@{k}: {pq_rec:.3f}")

    # Capacity planning table for 100M x 1536-dim embeddings
    budget = IndexBudget(num_vectors=100_000_000, dim=1536, hnsw_m=32, pq_subspaces=64, pq_bits=8)
    print("\nCapacity Planning (100M docs, 1536-dim):")
    print(f"  Raw float32 : {budget.raw_float32_gb():.1f} GB")
    print(f"  HNSW (M=32) : {budget.hnsw_float32_gb():.1f} GB")
    print(f"  IVF-PQ (64B): {budget.ivf_pq_gb():.2f} GB")
    print(f"  Binary (1b) : {budget.binary_1bit_gb():.2f} GB")
    print(f"  Recommended for 32 GB RAM server: {recommend_faiss_factory(100_000_000, 1536, 32.0)}")


if __name__ == "__main__":
    run_production_demo()
