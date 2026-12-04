"""
From-Scratch Vector Index Implementations: Flat, HNSW, and IVF-PQ.

Pure Python (standard library only) so you can trace every single distance
calculation, graph hop, Voronoi cell probe, and Product Quantization lookup
table without C++ bindings hiding the mechanics.
"""

from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


Vector = List[float]


# ---------------------------------------------------------------------------
# 1. Distance & Normalization Primitives
# ---------------------------------------------------------------------------

def l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def l2_normalize(v: Sequence[float]) -> Vector:
    norm = l2_norm(v)
    if norm == 0.0:
        return [0.0 for _ in v]
    return [x / norm for x in v]


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_distance_sq(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = l2_norm(a), l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot_product(a, b) / (na * nb)


# ---------------------------------------------------------------------------
# 2. Exact Brute-Force Index (Flat)
# ---------------------------------------------------------------------------

class FlatIndex:
    """Exact O(N * D) brute-force search using squared L2 distance."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors: List[Vector] = []

    def add(self, vecs: Sequence[Vector]) -> None:
        for v in vecs:
            if len(v) != self.dim:
                raise ValueError(f"Expected dim {self.dim}, got {len(v)}")
            self.vectors.append(list(v))

    def search(self, query: Vector, k: int = 10) -> List[Tuple[int, float]]:
        scored = [
            (l2_distance_sq(query, v), idx)
            for idx, v in enumerate(self.vectors)
        ]
        scored.sort(key=lambda pair: pair[0])
        return [(idx, dist) for dist, idx in scored[:k]]

    def ram_bytes(self) -> int:
        # float32 = 4 bytes per scalar
        return len(self.vectors) * self.dim * 4


# ---------------------------------------------------------------------------
# 3. HNSW (Hierarchical Navigable Small World)
# ---------------------------------------------------------------------------

class HNSWIndex:
    """
    Minimal, faithful HNSW index.

    - M: max bi-directional links per node on upper layers (2*M on layer 0).
    - ef_construction: beam width during index build.
    - ef_search: beam width during query time.
    - m_l: level multiplier = 1 / ln(M).
    """

    def __init__(
        self,
        dim: int,
        m: int = 8,
        ef_construction: int = 40,
        ef_search: int = 32,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.m = m
        self.m_max0 = m * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.m_l = 1.0 / math.log(max(m, 2))
        self.rng = random.Random(seed)

        self.vectors: List[Vector] = []
        self.levels: List[int] = []
        # layers[level][node_id] -> list of neighbor node_ids
        self.layers: List[Dict[int, List[int]]] = []
        self.entry_point: Optional[int] = None
        self.max_level: int = -1

    def _sample_level(self) -> int:
        u = max(self.rng.random(), 1e-12)
        return int(-math.log(u) * self.m_l)

    def _search_layer(
        self, query: Vector, entry_id: int, ef: int, level: int
    ) -> List[Tuple[float, int]]:
        """Greedy beam search on a single graph layer. Returns sorted (dist, id)."""
        visited: Set[int] = {entry_id}
        entry_dist = l2_distance_sq(query, self.vectors[entry_id])

        # min-heap of candidates to explore: (dist, node_id)
        candidates: List[Tuple[float, int]] = [(entry_dist, entry_id)]
        # max-heap (negated dist) of best ef results found so far
        best: List[Tuple[float, int]] = [(-entry_dist, entry_id)]

        while candidates:
            curr_dist, curr_id = heapq.heappop(candidates)
            worst_best_dist = -best[0][0]
            if curr_dist > worst_best_dist and len(best) >= ef:
                break

            neighbors = self.layers[level].get(curr_id, [])
            for nb_id in neighbors:
                if nb_id in visited:
                    continue
                visited.add(nb_id)
                d = l2_distance_sq(query, self.vectors[nb_id])
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, nb_id))
                    heapq.heappush(best, (-d, nb_id))
                    if len(best) > ef:
                        heapq.heappop(best)

        results = [(-neg_d, nid) for neg_d, nid in best]
        results.sort(key=lambda x: x[0])
        return results

    def _greedy_descent_single(
        self, query: Vector, entry_id: int, level: int
    ) -> int:
        """Fast 1-best greedy walk on upper layers."""
        curr = entry_id
        curr_dist = l2_distance_sq(query, self.vectors[curr])
        improved = True
        while improved:
            improved = False
            for nb in self.layers[level].get(curr, []):
                d = l2_distance_sq(query, self.vectors[nb])
                if d < curr_dist:
                    curr = nb
                    curr_dist = d
                    improved = True
        return curr

    def add_one(self, vec: Vector) -> int:
        if len(vec) != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {len(vec)}")
        node_id = len(self.vectors)
        self.vectors.append(list(vec))
        node_level = self._sample_level()
        self.levels.append(node_level)

        while len(self.layers) <= node_level:
            self.layers.append({})

        for lv in range(node_level + 1):
            self.layers[lv][node_id] = []

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_level = node_level
            return node_id

        curr_entry = self.entry_point
        # Phase 1: greedy descent from top layer down to node_level + 1
        for lv in range(self.max_level, node_level, -1):
            curr_entry = self._greedy_descent_single(vec, curr_entry, lv)

        # Phase 2: beam search & bi-directional linking on layers [min(node_level, max_level) .. 0]
        top_connect = min(node_level, self.max_level)
        for lv in range(top_connect, -1, -1):
            candidates = self._search_layer(vec, curr_entry, self.ef_construction, lv)
            max_links = self.m_max0 if lv == 0 else self.m
            selected = [nid for _, nid in candidates[:max_links]]

            self.layers[lv][node_id] = selected
            for nb_id in selected:
                nb_links = self.layers[lv][nb_id]
                nb_links.append(node_id)
                if len(nb_links) > max_links:
                    # Prune back to closest max_links neighbors
                    nb_vec = self.vectors[nb_id]
                    nb_links.sort(key=lambda x: l2_distance_sq(nb_vec, self.vectors[x]))
                    self.layers[lv][nb_id] = nb_links[:max_links]

            if candidates:
                curr_entry = candidates[0][1]

        if node_level > self.max_level:
            self.max_level = node_level
            self.entry_point = node_id

        return node_id

    def add(self, vecs: Sequence[Vector]) -> None:
        for v in vecs:
            self.add_one(v)

    def search(
        self, query: Vector, k: int = 10, ef_search: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        if self.entry_point is None:
            return []
        ef = max(ef_search or self.ef_search, k)
        curr_entry = self.entry_point
        for lv in range(self.max_level, 0, -1):
            curr_entry = self._greedy_descent_single(query, curr_entry, lv)
        candidates = self._search_layer(query, curr_entry, ef, level=0)
        return [(nid, dist) for dist, nid in candidates[:k]]

    def ram_bytes(self) -> int:
        # Raw float32 vectors + adjacency lists (int32 = 4 bytes per edge)
        vec_bytes = len(self.vectors) * self.dim * 4
        edge_count = sum(
            len(nbs) for layer in self.layers for nbs in layer.values()
        )
        return vec_bytes + edge_count * 4


# ---------------------------------------------------------------------------
# 4. IVF-PQ (Inverted File + Product Quantization)
# ---------------------------------------------------------------------------

def _kmeans(
    points: Sequence[Vector], k: int, iters: int = 12, seed: int = 42
) -> List[Vector]:
    """Simple k-means clustering for coarse Voronoi cells and PQ codebooks."""
    rng = random.Random(seed)
    n = len(points)
    k = min(k, n)
    dim = len(points[0])
    centroids = [list(p) for p in rng.sample(list(points), k)]

    for _ in range(iters):
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p in points:
            best_c = min(range(k), key=lambda c: l2_distance_sq(p, centroids[c]))
            counts[best_c] += 1
            for d in range(dim):
                sums[best_c][d] += p[d]
        for c in range(k):
            if counts[c] > 0:
                centroids[c] = [s / counts[c] for s in sums[c]]
    return centroids


class IVFPQIndex:
    """
    Inverted File with Product Quantization (IVF-PQ).

    1. Coarse quantizer partitions space into `nlist` Voronoi cells.
    2. Residual vectors (x - coarse_centroid) are split into `m_sub` subspaces.
    3. Each subspace is quantized to `k_sub = 2^bits` centroids (default 256 for 8-bit).
    4. Search probes `nprobe` cells and computes Asymmetric Distance Computation (ADC)
       using an O(m_sub * k_sub) lookup table per probed cell.
    """

    def __init__(
        self,
        dim: int,
        nlist: int = 16,
        m_sub: int = 4,
        bits: int = 8,
        nprobe: int = 4,
        seed: int = 42,
    ) -> None:
        if dim % m_sub != 0:
            raise ValueError(f"dim ({dim}) must be divisible by m_sub ({m_sub})")
        self.dim = dim
        self.nlist = nlist
        self.m_sub = m_sub
        self.sub_dim = dim // m_sub
        self.bits = bits
        self.k_sub = 1 << bits  # e.g. 256 for 8-bit codes
        self.nprobe = nprobe
        self.seed = seed

        self.coarse_centroids: List[Vector] = []
        # codebooks[subspace_idx][centroid_idx] -> sub-vector of length sub_dim
        self.codebooks: List[List[Vector]] = []
        # inverted_lists[cell_id] -> list of (doc_id, pq_codes_tuple)
        self.inverted_lists: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
        self.num_vectors = 0

    def train(self, train_vecs: Sequence[Vector]) -> None:
        self.coarse_centroids = _kmeans(
            train_vecs, self.nlist, iters=10, seed=self.seed
        )
        # Compute residuals: r = x - coarse_centroid(x)
        residuals: List[Vector] = []
        for v in train_vecs:
            cid = min(
                range(len(self.coarse_centroids)),
                key=lambda c: l2_distance_sq(v, self.coarse_centroids[c]),
            )
            cvec = self.coarse_centroids[cid]
            residuals.append([v[d] - cvec[d] for d in range(self.dim)])

        # Train one codebook per subspace
        self.codebooks = []
        for m in range(self.m_sub):
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub_vecs = [r[start:end] for r in residuals]
            cb = _kmeans(sub_vecs, self.k_sub, iters=8, seed=self.seed + m + 1)
            self.codebooks.append(cb)

        self.inverted_lists = {c: [] for c in range(len(self.coarse_centroids))}

    def add(self, vecs: Sequence[Vector]) -> None:
        if not self.coarse_centroids:
            raise RuntimeError("Call train() before add().")
        for v in vecs:
            doc_id = self.num_vectors
            self.num_vectors += 1

            cid = min(
                range(len(self.coarse_centroids)),
                key=lambda c: l2_distance_sq(v, self.coarse_centroids[c]),
            )
            cvec = self.coarse_centroids[cid]
            res = [v[d] - cvec[d] for d in range(self.dim)]

            codes: List[int] = []
            for m in range(self.m_sub):
                start = m * self.sub_dim
                sub_r = res[start : start + self.sub_dim]
                cb = self.codebooks[m]
                best_code = min(
                    range(len(cb)), key=lambda k: l2_distance_sq(sub_r, cb[k])
                )
                codes.append(best_code)

            self.inverted_lists[cid].append((doc_id, tuple(codes)))

    def search(
        self, query: Vector, k: int = 10, nprobe: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        probe_count = min(nprobe or self.nprobe, len(self.coarse_centroids))
        # Step 1: find nearest `nprobe` Voronoi cells
        cell_dists = [
            (l2_distance_sq(query, c), cid)
            for cid, c in enumerate(self.coarse_centroids)
        ]
        cell_dists.sort(key=lambda x: x[0])
        probed_cells = [cid for _, cid in cell_dists[:probe_count]]

        # Step 2: Asymmetric Distance Computation (ADC)
        results: List[Tuple[float, int]] = []
        for cid in probed_cells:
            cvec = self.coarse_centroids[cid]
            q_res = [query[d] - cvec[d] for d in range(self.dim)]

            # Precompute lookup table: dist_table[m][code] = ||q_res_m - codebook[m][code]||^2
            dist_table: List[List[float]] = []
            for m in range(self.m_sub):
                start = m * self.sub_dim
                q_sub = q_res[start : start + self.sub_dim]
                dist_table.append(
                    [l2_distance_sq(q_sub, centroid) for centroid in self.codebooks[m]]
                )

            for doc_id, codes in self.inverted_lists[cid]:
                approx_dist = 0.0
                for m, code in enumerate(codes):
                    approx_dist += dist_table[m][code]
                results.append((approx_dist, doc_id))

        results.sort(key=lambda x: x[0])
        return [(doc_id, dist) for dist, doc_id in results[:k]]

    def ram_bytes(self) -> int:
        # RAM_PQ = N * M_subspaces * (bits / 8)
        return int(self.num_vectors * self.m_sub * (self.bits / 8))


# ---------------------------------------------------------------------------
# 5. Scalar (int8) & Binary (1-bit) Quantization Helpers
# ---------------------------------------------------------------------------

def binary_quantize(v: Sequence[float]) -> int:
    """1-bit quantization: pack sign(v[i] >= 0) into a Python integer bitmask."""
    mask = 0
    for i, val in enumerate(v):
        if val >= 0.0:
            mask |= (1 << i)
    return mask


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def ram_pq_bytes(num_vectors: int, m_subspaces: int, bits: int = 8) -> int:
    """Exact formula: RAM_PQ = N * M_subspaces * (bits / 8)."""
    return int(num_vectors * m_subspaces * (bits / 8))


# ---------------------------------------------------------------------------
# 6. Synthetic Clustered Benchmark (Flat vs HNSW vs IVF-PQ)
# ---------------------------------------------------------------------------

def generate_clustered_vectors(
    n: int = 1200, dim: int = 32, n_clusters: int = 16, seed: int = 42
) -> List[Vector]:
    rng = random.Random(seed)
    centers = [
        l2_normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        for _ in range(n_clusters)
    ]
    vecs: List[Vector] = []
    for i in range(n):
        c = centers[i % n_clusters]
        noisy = [c[d] + rng.gauss(0.0, 0.18) for d in range(dim)]
        vecs.append(l2_normalize(noisy))
    return vecs


def recall_at_k(
    approx: List[Tuple[int, float]], exact: List[Tuple[int, float]], k: int = 10
) -> float:
    exact_ids = {doc_id for doc_id, _ in exact[:k]}
    approx_ids = {doc_id for doc_id, _ in approx[:k]}
    return len(exact_ids & approx_ids) / max(len(exact_ids), 1)


def run_benchmark() -> None:
    n_docs, dim, n_queries, k = 1200, 32, 30, 10
    docs = generate_clustered_vectors(n=n_docs, dim=dim, n_clusters=16, seed=7)
    queries = generate_clustered_vectors(n=n_queries, dim=dim, n_clusters=16, seed=99)

    flat = FlatIndex(dim)
    flat.add(docs)

    hnsw = HNSWIndex(dim, m=8, ef_construction=40, ef_search=32)
    hnsw.add(docs)

    ivfpq = IVFPQIndex(dim, nlist=16, m_sub=8, bits=4, nprobe=4)
    ivfpq.train(docs[:400])
    ivfpq.add(docs)

    exact_results = [flat.search(q, k=k) for q in queries]

    print(f"Benchmark: N={n_docs}, D={dim}, K={k}, Queries={n_queries}")
    print("-" * 68)
    print(f"{'Index':<14} | {'Recall@10':<10} | {'Avg ms/q':<10} | {'RAM (KB)':<10}")
    print("-" * 68)

    for name, index in [("Flat", flat), ("HNSW", hnsw), ("IVF-PQ", ivfpq)]:
        t0 = time.perf_counter()
        recalls = []
        for qi, q in enumerate(queries):
            res = index.search(q, k=k)
            recalls.append(recall_at_k(res, exact_results[qi], k=k))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_queries
        avg_recall = sum(recalls) / len(recalls)
        ram_kb = index.ram_bytes() / 1024.0
        print(f"{name:<14} | {avg_recall:<10.3f} | {elapsed_ms:<10.3f} | {ram_kb:<10.2f}")

    # Scale projection for 100M docs x 1536-dim
    raw_gb = (100_000_000 * 1536 * 4) / (1024 ** 3)
    pq_gb = ram_pq_bytes(100_000_000, m_subspaces=64, bits=8) / (1024 ** 3)
    bin_gb = ram_pq_bytes(100_000_000, m_subspaces=1536, bits=1) / (1024 ** 3)
    print("-" * 68)
    print(f"100M x 1536-dim RAM projection:")
    print(f"  Raw float32 : {raw_gb:.1f} GB")
    print(f"  PQ (M=64,8b): {pq_gb:.2f} GB")
    print(f"  Binary (1b) : {bin_gb:.2f} GB")


if __name__ == "__main__":
    run_benchmark()
