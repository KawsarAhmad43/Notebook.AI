"""
From-Scratch GraphRAG: Entity-Relation Extraction, Community Clustering
(Leiden-style Label Propagation), Hierarchical Summaries, and Multi-Hop Traversal.

Pure Python (standard library only).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple


@dataclass
class Triple:
    subject: str
    relation: str
    obj: str
    doc_id: str


@dataclass
class Community:
    community_id: int
    entities: List[str]
    summary: str


class MiniGraphRAG:
    """
    Lightweight GraphRAG engine:
      1. Indexes (subject, relation, object, doc_id) triples into a directed/undirected graph.
      2. Clusters entities into communities via iterative label propagation.
      3. Generates community summaries for global sensemaking queries.
      4. Supports multi-hop BFS traversal + local doc fusion for cross-doc synthesis.
    """

    def __init__(self) -> None:
        self.triples: List[Triple] = []
        self.adj: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        self.doc_texts: Dict[str, str] = {}
        self.entity_to_docs: Dict[str, Set[str]] = defaultdict(set)
        self.communities: Dict[int, Community] = {}

    def add_document(
        self, doc_id: str, text: str, triples: Sequence[Tuple[str, str, str]]
    ) -> None:
        self.doc_texts[doc_id] = text
        for s, r, o in triples:
            t = Triple(subject=s, relation=r, obj=o, doc_id=doc_id)
            self.triples.append(t)
            # Store bidirectional traversal links with direction tag
            self.adj[s].append((r, o, doc_id))
            self.adj[o].append((f"inv:{r}", s, doc_id))
            self.entity_to_docs[s].add(doc_id)
            self.entity_to_docs[o].add(doc_id)

    def detect_communities(self, max_iters: int = 10) -> Dict[int, Community]:
        """
        Label propagation clustering (lightweight proxy for Leiden modularity
        clustering) to group densely connected entities into communities.
        """
        entities = sorted(self.adj.keys())
        labels: Dict[str, int] = {ent: idx for idx, ent in enumerate(entities)}

        for _ in range(max_iters):
            changed = False
            for ent in entities:
                nb_labels = [labels[nb] for _, nb, _ in self.adj[ent]]
                if not nb_labels:
                    continue
                # Deterministic tie-breaking by smallest label ID
                counts = Counter(nb_labels)
                best_label = min(
                    counts.keys(), key=lambda lb: (-counts[lb], lb)
                )
                if best_label != labels[ent]:
                    labels[ent] = best_label
                    changed = True
            if not changed:
                break

        grouped: Dict[int, List[str]] = defaultdict(list)
        for ent, lb in labels.items():
            grouped[lb].append(ent)

        self.communities = {}
        for cid, (_, members) in enumerate(sorted(grouped.items())):
            member_set = set(members)
            facts = [
                f"{t.subject} --[{t.relation}]--> {t.obj} ({t.doc_id})"
                for t in self.triples
                if t.subject in member_set and t.obj in member_set
            ]
            summary = (
                f"Community {cid} ({len(members)} entities: {', '.join(sorted(members))}). "
                f"Key relations: {'; '.join(facts[:5])}"
            )
            self.communities[cid] = Community(
                community_id=cid, entities=sorted(members), summary=summary
            )
        return self.communities

    def multi_hop_traverse(
        self, start_entities: Sequence[str], max_hops: int = 2
    ) -> Tuple[List[Triple], Set[str]]:
        """
        BFS from seed entities up to `max_hops`, returning connecting edges
        and all supporting source document IDs.
        """
        visited_entities: Set[str] = set()
        supporting_docs: Set[str] = set()
        queue: deque[Tuple[str, int]] = deque()

        for ent in start_entities:
            if ent in self.adj:
                visited_entities.add(ent)
                supporting_docs.update(self.entity_to_docs[ent])
                queue.append((ent, 0))

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for _, nb, doc_id in self.adj[curr]:
                supporting_docs.add(doc_id)
                if nb not in visited_entities:
                    visited_entities.add(nb)
                    queue.append((nb, depth + 1))

        relevant_triples = [
            t
            for t in self.triples
            if t.subject in visited_entities and t.obj in visited_entities
        ]
        return relevant_triples, supporting_docs

    def answer_global_synthesis(self, query_keywords: Sequence[str]) -> str:
        """Map-reduce over hierarchical community summaries."""
        kws = {k.lower() for k in query_keywords}
        matched = []
        for comm in self.communities.values():
            text_l = comm.summary.lower()
            if any(k in text_l for k in kws):
                matched.append(comm.summary)
        return "\n".join(matched) if matched else "No matching community summaries."


def run_graphrag_demo() -> None:
    rag = MiniGraphRAG()
    # Notice: No single document connects ServiceA -> RedisCluster -> FailoverPolicy!
    rag.add_document(
        "doc_arch_01",
        "ServiceA stores user session state in AuthDB and caches tokens in RedisCluster.",
        [
            ("ServiceA", "writes_to", "AuthDB"),
            ("ServiceA", "caches_in", "RedisCluster"),
        ],
    )
    rag.add_document(
        "doc_infra_02",
        "RedisCluster runs in eu-west-1 and depends on FailoverPolicy_v3 for quorum.",
        [
            ("RedisCluster", "hosted_in", "eu-west-1"),
            ("RedisCluster", "governed_by", "FailoverPolicy_v3"),
        ],
    )
    rag.add_document(
        "doc_sec_03",
        "FailoverPolicy_v3 requires TLS_1_3_Rotation every 24 hours.",
        [("FailoverPolicy_v3", "enforces", "TLS_1_3_Rotation")],
    )

    communities = rag.detect_communities()
    print(f"Detected {len(communities)} community(ies):")
    for c in communities.values():
        print(" ", c.summary)

    # 3-hop synthesis query: "What security rotation does ServiceA indirectly depend on?"
    triples, docs = rag.multi_hop_traverse(["ServiceA"], max_hops=3)
    print(f"\nMulti-hop from ServiceA found {len(docs)} docs: {sorted(docs)}")
    for t in triples:
        print(f"  {t.subject} --[{t.relation}]--> {t.obj} (from {t.doc_id})")


if __name__ == "__main__":
    run_graphrag_demo()
