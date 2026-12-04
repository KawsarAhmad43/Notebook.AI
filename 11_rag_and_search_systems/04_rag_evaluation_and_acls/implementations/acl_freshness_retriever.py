"""
Production Enterprise RAG: ACL Pre-Filtering & Incremental Freshness Pipeline.

Demonstrates:
  1. Why post-filtering ACLs AFTER top-k search fails (returns 0 results or leaks).
  2. How metadata pre-filtering enforces RBAC before scoring/top-k selection.
  3. Incremental indexing with SHA-256 content hashing and deletion sync.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _content_hash(text: str, allowed_roles: Sequence[str]) -> str:
    payload = f"{text}||roles={','.join(sorted(allowed_roles))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class UserPrincipal:
    user_id: str
    roles: Set[str]


@dataclass
class IndexedDoc:
    doc_id: str
    text: str
    allowed_roles: Set[str]
    content_hash: str
    tf: Counter[str] = field(default_factory=Counter)


class SecureFreshRetriever:
    """
    Enterprise retriever with:
      - Pre-filtered RBAC/ACL enforcement (zero unauthorized doc scoring/leakage)
      - SHA-256 incremental upsert + deletion sync
    """

    def __init__(self) -> None:
        self.docs: Dict[str, IndexedDoc] = {}
        self.stats = {"inserted": 0, "updated": 0, "skipped_unchanged": 0, "deleted": 0}

    def sync_corpus(
        self, incoming_docs: Sequence[Tuple[str, str, Sequence[str]]]
    ) -> Dict[str, int]:
        """
        Incremental sync:
          - Skip unchanged docs (matching SHA-256 hash)
          - Re-index modified or new docs
          - Tombstone/delete docs missing from incoming snapshot
        """
        batch_stats = {"inserted": 0, "updated": 0, "skipped_unchanged": 0, "deleted": 0}
        incoming_ids: Set[str] = set()

        for doc_id, text, roles in incoming_docs:
            incoming_ids.add(doc_id)
            h = _content_hash(text, roles)
            existing = self.docs.get(doc_id)

            if existing is not None and existing.content_hash == h:
                batch_stats["skipped_unchanged"] += 1
                continue

            tf = Counter(_tokenize(text))
            self.docs[doc_id] = IndexedDoc(
                doc_id=doc_id,
                text=text,
                allowed_roles=set(roles),
                content_hash=h,
                tf=tf,
            )
            if existing is None:
                batch_stats["inserted"] += 1
            else:
                batch_stats["updated"] += 1

        # Deletion sync
        to_delete = [did for did in self.docs if did not in incoming_ids]
        for did in to_delete:
            del self.docs[did]
            batch_stats["deleted"] += 1

        for k, v in batch_stats.items():
            self.stats[k] += v
        return batch_stats

    def _score_doc(self, q_toks: Sequence[str], doc: IndexedDoc) -> float:
        if not q_toks:
            return 0.0
        # Cosine-like TF overlap for crisp deterministic ranking
        hits = sum(doc.tf.get(t, 0) for t in q_toks)
        norm = math.sqrt(sum(c * c for c in doc.tf.values())) or 1.0
        return hits / norm

    def broken_post_filter_search(
        self, query: str, user: UserPrincipal, top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        ANTI-PATTERN: Searches ALL docs globally, takes top_k, THEN filters ACLs.
        If top_k are all restricted, returns [] even when authorized docs exist!
        """
        q_toks = _tokenize(query)
        all_scored = [
            (self._score_doc(q_toks, d), d.doc_id) for d in self.docs.values()
        ]
        all_scored.sort(key=lambda x: x[0], reverse=True)
        top_global = all_scored[:top_k]
        # Post-filter:
        return [
            (did, sc)
            for sc, did in top_global
            if sc > 0.0 and (self.docs[did].allowed_roles & user.roles)
        ]

    def pre_filtered_search(
        self, query: str, user: UserPrincipal, top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        SECURE PATTERN: Applies ACL predicate BEFORE top-k scoring/selection.
        """
        q_toks = _tokenize(query)
        authorized_scored = []
        for d in self.docs.values():
            if not (d.allowed_roles & user.roles):
                continue  # Pre-filter: never even score unauthorized documents
            sc = self._score_doc(q_toks, d)
            if sc > 0.0:
                authorized_scored.append((sc, d.doc_id))
        authorized_scored.sort(key=lambda x: x[0], reverse=True)
        return [(did, sc) for sc, did in authorized_scored[:top_k]]


def run_acl_and_freshness_demo() -> None:
    retriever = SecureFreshRetriever()
    v1_docs = [
        ("exec_bonus_1", "Q4 executive compensation bonus plan details", ["exec"]),
        ("exec_bonus_2", "Q4 executive equity bonus refresh schedule", ["exec"]),
        ("exec_bonus_3", "Q4 executive cash bonus payout dates", ["exec"]),
        ("eng_bonus_1", "Engineering Q4 performance bonus rubric and guidelines", ["eng", "exec"]),
    ]
    print("Initial sync:", retriever.sync_corpus(v1_docs))

    eng_user = UserPrincipal(user_id="alice", roles={"eng"})
    query = "Q4 bonus plan"

    post_res = retriever.broken_post_filter_search(query, eng_user, top_k=3)
    pre_res = retriever.pre_filtered_search(query, eng_user, top_k=3)
    print(f"\nQuery='{query}' for role='eng':")
    print(f"  Broken Post-Filter (top_k=3): {post_res}  <-- EMPTY!")
    print(f"  Secure Pre-Filter  (top_k=3): {pre_res}")

    # Incremental update: edit eng_bonus_1, delete exec_bonus_3, keep others unchanged
    v2_docs = [
        ("exec_bonus_1", "Q4 executive compensation bonus plan details", ["exec"]),
        ("exec_bonus_2", "Q4 executive equity bonus refresh schedule", ["exec"]),
        ("eng_bonus_1", "Updated Engineering Q4 bonus rubric with L5 bands", ["eng", "exec"]),
    ]
    print("\nIncremental sync v2:", retriever.sync_corpus(v2_docs))


if __name__ == "__main__":
    run_acl_and_freshness_demo()
