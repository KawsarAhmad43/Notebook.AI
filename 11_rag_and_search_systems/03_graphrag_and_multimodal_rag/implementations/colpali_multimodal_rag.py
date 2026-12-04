"""
Multimodal Visual Document Retrieval (ColPali Patch-Level Late Interaction).

Shows why naive OCR text extraction breaks multi-column financial tables,
and how ColPali embeds PDF page images into patch grids and scores queries via:
    Score(q, page) = sum_{i in q_toks} max_{j in page_patches} <q_i, p_j>
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def _normalize(v: Sequence[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0.0 else list(v)


def colpali_page_score(
    query_token_vecs: Sequence[Sequence[float]],
    page_patch_vecs: Sequence[Sequence[float]],
) -> float:
    """
    ColPali MaxSim over VLM visual patches:
        Score(q, page) = sum_{i in q_toks} max_{j in page_patches} <q_i, p_j>
    """
    if not query_token_vecs or not page_patch_vecs:
        return 0.0
    total = 0.0
    for q_vec in query_token_vecs:
        best_patch = max(
            sum(a * b for a, b in zip(q_vec, p_vec))
            for p_vec in page_patch_vecs
        )
        total += best_patch
    return total


@dataclass
class VisualPage:
    page_id: str
    description: str
    # Grid of H_p * W_p visual patch embeddings, each of dim D
    patch_embeddings: List[List[float]]


def demonstrate_ocr_failure_vs_colpali() -> None:
    # 1. Naive OCR flattens a 2-column table row-by-row across columns,
    #    corrupting which metric belongs to which year!
    visual_table = [
        ("Q3 Revenue", "$4.2B", "Q3 OpEx", "$1.1B"),
        ("Q4 Revenue", "$5.8B", "Q4 OpEx", "$1.4B"),
    ]
    naive_ocr = "Q3 Revenue Q3 OpEx $4.2B $1.1B Q4 Revenue Q4 OpEx $5.8B $1.4B"
    print("Naive OCR flattened string (column alignment lost!):")
    print(" ", naive_ocr)

    # 2. ColPali keeps spatial patches on the page image (dim=4 concept space:
    #    [revenue, opex, q4_marker, chart_visual])
    page_p1 = VisualPage(
        page_id="10K_page_12_exec_summary",
        description="Executive text overview without quarterly table",
        patch_embeddings=[
            _normalize([0.7, 0.2, 0.1, 0.0]),
            _normalize([0.3, 0.3, 0.2, 0.5]),
        ],
    )
    page_p2 = VisualPage(
        page_id="10K_page_47_financial_table",
        description="2-column Q3/Q4 Revenue & OpEx visual table",
        patch_embeddings=[
            _normalize([0.95, 0.05, 0.90, 0.10]),  # patch over "Q4 Revenue $5.8B"
            _normalize([0.05, 0.95, 0.90, 0.10]),  # patch over "Q4 OpEx $1.4B"
            _normalize([0.20, 0.20, 0.10, 0.95]),  # patch over bar chart
        ],
    )

    # Query: "What was Q4 Revenue?" -> 2 token embeddings: [Q4, Revenue]
    q_tokens = [
        _normalize([0.1, 0.1, 0.98, 0.0]),  # "Q4"
        _normalize([0.98, 0.0, 0.1, 0.0]),  # "Revenue"
    ]

    scores = [
        (colpali_page_score(q_tokens, p.patch_embeddings), p.page_id)
        for p in (page_p1, page_p2)
    ]
    scores.sort(key=lambda x: x[0], reverse=True)
    print("\nColPali MaxSim Page Retrieval Scores:")
    for sc, pid in scores:
        print(f"  {pid:<30} -> MaxSim = {sc:.4f}")


if __name__ == "__main__":
    demonstrate_ocr_failure_vs_colpali()
