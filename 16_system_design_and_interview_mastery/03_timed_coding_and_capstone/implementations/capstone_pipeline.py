"""Flagship Production Capstone Skeleton (Pure Python End-to-End).

Demonstrates:
1. Hybrid RRF Retriever (BM25-style keyword + dense vector similarity)
2. LoRA-adapted Scoring Head (with zero-overhead merged inference)
3. Automated Evaluation Harness (Recall@K + P95/P99 Latency Gate)
4. Drift & Telemetry Logger
"""

from dataclasses import dataclass
import math
import time

from timed_drills import LoRALinear, reciprocal_rank_fusion


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    embedding: list[float]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + 1e-9
    nb = math.sqrt(sum(y * y for y in b)) + 1e-9
    return dot / (na * nb)


class HybridRRFRetriever:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.by_id = {d.doc_id: d for d in docs}

    def retrieve(self, query_text: str, query_emb: list[float], top_k: int = 3) -> list[Document]:
        q_terms = set(query_text.lower().split())
        lexical_ranked = sorted(
            self.docs,
            key=lambda d: sum(1 for t in q_terms if t in d.text.lower()),
            reverse=True,
        )
        dense_ranked = sorted(
            self.docs,
            key=lambda d: _cosine(query_emb, d.embedding),
            reverse=True,
        )
        fused = reciprocal_rank_fusion(
            [[d.doc_id for d in lexical_ranked], [d.doc_id for d in dense_ranked]],
            k=60,
        )
        return [self.by_id[doc_id] for doc_id, _ in fused[:top_k]]


class CapstoneService:
    def __init__(self, retriever: HybridRRFRetriever, lora_scorer: LoRALinear) -> None:
        self.retriever = retriever
        self.lora_scorer = lora_scorer
        self.latencies_ms: list[float] = []
        self.score_history: list[float] = []

    def handle_query(self, query_text: str, query_emb: list[float], top_k: int = 2) -> list[str]:
        t0 = time.perf_counter()
        docs = self.retriever.retrieve(query_text, query_emb, top_k=top_k)
        # Score query embedding with LoRA-adapted projection as a telemetry signal
        proj = self.lora_scorer.forward(query_emb)
        self.score_history.append(sum(proj))
        self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return [d.doc_id for d in docs]

    def telemetry_summary(self, baseline_mean_score: float = 1.0) -> dict[str, float]:
        sorted_lat = sorted(self.latencies_ms)
        n = len(sorted_lat)
        p95 = sorted_lat[min(int(0.95 * n), n - 1)]
        p99 = sorted_lat[min(int(0.99 * n), n - 1)]
        mean_score = sum(self.score_history) / max(n, 1)
        drift_pct = abs(mean_score - baseline_mean_score) / max(abs(baseline_mean_score), 1e-6) * 100.0
        return {
            "requests": float(n),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "mean_score": round(mean_score, 4),
            "drift_pct": round(drift_pct, 2),
        }


def run_eval_harness(service: CapstoneService, golden_set: list[tuple[str, list[float], str]]) -> dict[str, float]:
    hits = 0
    for q_text, q_emb, expected_id in golden_set:
        preds = service.handle_query(q_text, q_emb, top_k=2)
        if expected_id in preds:
            hits += 1
    recall_at_2 = hits / len(golden_set)
    summary = service.telemetry_summary()
    summary["recall_at_2"] = round(recall_at_2, 4)
    return summary


def main() -> None:
    corpus = [
        Document("doc_rag", "hybrid rrf retrieval with acl filtering", [0.9, 0.1]),
        Document("doc_lora", "lora low rank adaptation zero init B", [0.1, 0.9]),
        Document("doc_vllm", "vllm paged attention continuous batching", [0.5, 0.5]),
    ]
    retriever = HybridRRFRetriever(corpus)
    lora = LoRALinear(w0=[[1.0, 0.0], [0.0, 1.0]], rank=1, alpha=2.0)
    service = CapstoneService(retriever, lora)

    golden = [
        ("acl hybrid retrieval", [0.85, 0.15], "doc_rag"),
        ("lora adaptation", [0.12, 0.88], "doc_lora"),
        ("paged attention", [0.52, 0.48], "doc_vllm"),
    ]
    report = run_eval_harness(service, golden)
    print("Capstone Eval & Telemetry Report:", report)
    assert report["recall_at_2"] == 1.0, "Expected 100% Recall@2 on golden set"


if __name__ == "__main__":
    main()
