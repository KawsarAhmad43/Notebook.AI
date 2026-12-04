# 11.03 — GraphRAG & Multimodal Visual Document Retrieval (ColPali)

## 1. What You Will Learn & Real ML Problem

Standard chunk-based RAG fails in two major enterprise scenarios:
1. **Multi-hop & Global Synthesis:** Suppose `doc_1` says *"ServiceA caches tokens in RedisCluster"*, `doc_2` says *"RedisCluster is governed by FailoverPolicy_v3"*, and `doc_3` says *"FailoverPolicy_v3 requires TLS_1_3_Rotation every 24h"*. If an architect asks *"What key rotation policy does ServiceA indirectly depend on?"*, top-5 vector search for `"ServiceA key rotation"` retrieves `doc_1` and misses `doc_2` and `doc_3` because neither mentions `ServiceA`! Similarly, *"What are the top 5 systemic risks across all 1,000 incident reports?"* cannot be answered by 5 isolated chunks.
2. **Tables, Charts & Schematics in PDFs:** Financial 10-Ks, legal contracts, and engineering schematics pack critical numbers into multi-column tables and diagrams. Running naive OCR + text chunking scrambles columns into meaningless soup.

In this lesson, you will build **GraphRAG** (entity-relation graphs, community clustering, and multi-hop traversal) and **ColPali** (patch-level visual document retrieval directly over PDF page images).

---

## 2. Watch It Break (Minimal Example)

Here is how naive OCR destroys a 2-column financial table before an embedding model ever sees it:

```python
# Visual PDF layout:
# | Q3 Revenue | $4.2B |   | Q3 OpEx | $1.1B |
# | Q4 Revenue | $5.8B |   | Q4 OpEx | $1.4B |

# Naive OCR reads left-to-right across column boundaries:
naive_ocr_text = "Q3 Revenue Q3 OpEx $4.2B $1.1B Q4 Revenue Q4 OpEx $5.8B $1.4B"

# A chunker splits mid-sentence, and the LLM cannot tell if $4.2B is Revenue or OpEx!
chunk = naive_ocr_text[20:55]  # "$4.2B $1.1B Q4 Revenue Q4 OpEx $5.8"
print("Corrupted chunk:", chunk)
```

**Why it breaks:**
- **OCR loses 2D spatial layout:** Row-major text extraction merges unrelated columns and destroys bounding-box alignment between headers (`Q4 Revenue`) and values (`$5.8B`).
- **Chunk RAG loses global graph structure:** Vector similarity only matches local text overlap; it cannot traverse `A -> B -> C` across separate documents.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. GraphRAG: Entities, Communities & Multi-Hop Traversal

```
Raw Docs ──> LLM Entity/Relation Extractor ──> Knowledge Graph (Nodes & Edges)
                                                     |
                    +--------------------------------+--------------------------------+
                    v                                                                 v
       Leiden Community Clustering                                          Multi-Hop BFS Traversal
  (Dense clusters -> Hierarchical Summaries)                           (Start Entity -> 2..3 hops -> Docs)
                    |                                                                 |
                    +------------------> Global Map-Reduce / Local Fusion <-----------+
```

1. **Entity-Relation Extraction:** An LLM extracts `(subject, relation, object, doc_id)` triples from each document.
2. **Community Clustering (Leiden / Label Propagation):** Algorithms like Leiden group densely connected entities into hierarchical communities (e.g., all nodes around `PaymentInfra` vs `AuthInfra`). An LLM summarizes each community offline.
3. **Two Query Modes:**
   - **Global Search:** For broad synthesis (*"Summarize all reliability risks"*), map-reduce over the precomputed community summaries instead of scanning 10,000 chunks.
   - **Local / Multi-Hop Search:** Extract seed entities from the query (`ServiceA`), run BFS `2–3` hops in the graph to gather connected triples (`ServiceA -> RedisCluster -> FailoverPolicy_v3 -> TLS_1_3_Rotation`), and fuse those supporting documents with vector search.

### B. Multimodal RAG: ColPali Patch-Level Late Interaction

Instead of running brittle OCR + layout parsers, **ColPali** feeds each PDF page **directly as an image** into a Vision-Language Model (VLM, e.g., PaliGemma):

1. **Page Image to Patch Grid:** The VLM slices a PDF page image into a `32 x 32 = 1024` grid of visual patches and projects each patch into a `128`-dim embedding: tensor shape `(1024, 128)`.
2. **Query to Token Embeddings:** The text query (`T` tokens, say `T = 6`) is projected into the same `128`-dim space: tensor shape `(6, 128)`.
3. **MaxSim Late Interaction:** Score each page with the exact ColBERT MaxSim formula over visual patches:
   `Score(q, page) = sum_{i in q_toks} max_{j in page_patches} <q_i, p_j>`

Concrete intuition:
- Query token `"Q4"` (`i=0`) finds its highest dot product (`0.98`) on the visual patch containing the `"Q4"` column header.
- Query token `"Revenue"` (`i=1`) finds its highest dot product (`0.96`) on the patch containing `"Revenue $5.8B"`.
- Summing those maxima (`0.98 + 0.96 = 1.94`) retrieves the exact financial table page **without ever running OCR**! Then you pass that top-ranked page image directly to a multimodal LLM (GPT-4o / Gemini / Claude) to read the exact cell.

---

## 4. Code Walkthrough

1. **`implementations/graphrag_scratch.py`**
   - `MiniGraphRAG.add_document()`: Indexes `(subject, relation, object)` triples into a bidirectional adjacency list `self.adj` and tracks `entity_to_docs`.
   - `detect_communities()`: Runs iterative label propagation (a clean proxy for Leiden clustering) and builds a summary string per community.
   - `multi_hop_traverse()`: Performs BFS up to `max_hops`, collecting all connecting triples and `supporting_docs` across document boundaries.

2. **`implementations/colpali_multimodal_rag.py`**
   - `colpali_page_score()`: Computes `sum_i max_j <q_i, p_j>` between query token vectors `(T, D)` and page patch vectors `(P, D)`.
   - `demonstrate_ocr_failure_vs_colpali()`: Contrasts a scrambled 2-column OCR string against ColPali patch scoring that ranks the financial table page above an executive text summary.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **When NOT to use GraphRAG:** GraphRAG is expensive at index time (requiring LLM calls on every chunk to extract triples + summarize communities). If 90% of your queries are single-document fact lookups, stick to Hybrid BM25 + Dense + Reranker (11.02). Use GraphRAG specifically for **cross-doc multi-hop** or **corpus-wide thematic synthesis**.
- **ColPali Storage & Speed:** `1,024` patches x `128` dims x `2 bytes (fp16)` = `262 KB` per PDF page (or `~32 KB` with 2-bit/binary quantization). For 1M pages, that is `32 GB–262 GB`—fast with PLAID/Qdrant multi-vector indexes, and eliminates fragile OCR pipelines entirely.

### Common Interview Traps
1. **Expecting naive OCR to preserve multi-column tables:** Always mention layout-aware PDF parsers (Docling/Marker) or VLM patch retrieval (ColPali) when asked about financial/legal PDFs.
2. **Unbounded multi-hop graph traversal:** On dense graphs, 4+ hops explodes to the entire graph ("supernode" problem like `USA` or `Python`). Always cap `max_hops <= 2 or 3` and filter high-degree hub nodes or rank edges by relevance.

### Practice Plan
```powershell
python 11_rag_and_search_systems/03_graphrag_and_multimodal_rag/implementations/graphrag_scratch.py
python 11_rag_and_search_systems/03_graphrag_and_multimodal_rag/implementations/colpali_multimodal_rag.py
# Complete TODOs in exercises/ex_01_graphrag_multihop.py, then verify:
python 11_rag_and_search_systems/03_graphrag_and_multimodal_rag/exercises/verify_ex_01.py
```
