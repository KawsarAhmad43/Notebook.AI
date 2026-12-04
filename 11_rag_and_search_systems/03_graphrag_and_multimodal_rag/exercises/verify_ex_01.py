"""
Automated verification for Exercise 11.3.1 (ex_01_graphrag_multihop.py).
Run: python verify_ex_01.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_graphrag_multihop as ex  # noqa: E402


def test_graphrag_multihop_synthesis() -> None:
    triples = [
        ("GatewayAPI", "routes_to", "BillingService", "doc_1"),
        ("BillingService", "reads_from", "LedgerDB", "doc_2"),
        ("LedgerDB", "encrypted_by", "KMS_Key_Prod", "doc_3"),
        ("UnrelatedApp", "uses", "DevBucket", "doc_4"),
    ]
    adj = ex.build_adjacency_graph(triples)
    assert "GatewayAPI" in adj and "KMS_Key_Prod" in adj

    # 1-hop from GatewayAPI should only see BillingService (doc_1)
    ents_1, docs_1 = ex.multi_hop_entity_search(adj, ["GatewayAPI"], max_hops=1)
    assert "BillingService" in ents_1 and "KMS_Key_Prod" not in ents_1
    assert docs_1 == {"doc_1"}

    # 3-hop cross-document synthesis reaches KMS_Key_Prod via doc_1 -> doc_2 -> doc_3!
    ents_3, docs_3 = ex.multi_hop_entity_search(adj, ["GatewayAPI"], max_hops=3)
    assert "KMS_Key_Prod" in ents_3
    assert "UnrelatedApp" not in ents_3
    assert docs_3 == {"doc_1", "doc_2", "doc_3"}
    print("[PASS] build_adjacency_graph & multi_hop_entity_search (3-hop synthesis)")


def test_colpali_maxsim() -> None:
    q = [[1.0, 0.0], [0.0, 1.0]]
    p_good = [[0.95, 0.05], [0.05, 0.95], [0.1, 0.1]]
    p_bad = [[0.2, 0.2], [0.3, 0.1]]
    s_good = ex.colpali_maxsim_score(q, p_good)
    s_bad = ex.colpali_maxsim_score(q, p_bad)
    assert math.isclose(s_good, 1.9, abs_tol=1e-6)
    assert s_good > s_bad
    print("[PASS] colpali_maxsim_score")


if __name__ == "__main__":
    test_graphrag_multihop_synthesis()
    test_colpali_maxsim()
    print("\nAll 11.03 exercises passed!")
