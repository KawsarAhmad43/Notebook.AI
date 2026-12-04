"""
Exercise 11.3.1: Entity-Relation GraphRAG & ColPali Patch MaxSim.

Complete the 3 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Sequence, Set, Tuple


Triple = Tuple[str, str, str, str]  # (subject, relation, object, doc_id)


def build_adjacency_graph(
    triples: Sequence[Triple],
) -> Dict[str, List[Tuple[str, str, str]]]:
    """
    TODO 1: Build a bidirectional adjacency list from (subject, relation, obj, doc_id).
    For each triple (s, r, o, doc_id):
      - adj[s].append((r, o, doc_id))
      - adj[o].append((f"inv:{r}", s, doc_id))
    Return the adjacency dict.
    """
    raise NotImplementedError("Implement build_adjacency_graph")


def multi_hop_entity_search(
    adj: Dict[str, List[Tuple[str, str, str]]],
    start_entities: Sequence[str],
    max_hops: int = 2,
) -> Tuple[Set[str], Set[str]]:
    """
    TODO 2: Run BFS up to `max_hops` starting from `start_entities`.
    Return (visited_entities, supporting_doc_ids).

    Hint:
      - Initialize queue with (ent, 0) for each ent in start_entities if ent in adj.
      - Track visited_entities and supporting_doc_ids.
      - Only expand neighbors when depth < max_hops.
      - Always add doc_id of traversed edges to supporting_doc_ids.
    """
    raise NotImplementedError("Implement multi_hop_entity_search")


def colpali_maxsim_score(
    query_tokens: Sequence[Sequence[float]],
    page_patches: Sequence[Sequence[float]],
) -> float:
    """
    TODO 3: Compute ColPali patch-level late interaction score:
        Score(q, page) = sum_{i in q_toks} max_{j in page_patches} <q_i, p_j>
    Return 0.0 if either sequence is empty.
    """
    raise NotImplementedError("Implement colpali_maxsim_score")
