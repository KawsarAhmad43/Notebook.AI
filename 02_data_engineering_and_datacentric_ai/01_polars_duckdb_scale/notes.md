# 02.01 — Columnar Auditing & Multi-GB Pipelines (Polars & DuckDB)

## First-Principles Intuition
Pandas copies aggressively and OOMs. Apache Arrow columnar engines with lazy plans process 10GB-100GB on a single machine.

## Core Internals
- Arrow columnar buffers vs row storage; predicate and projection pushdown.
- Polars LazyFrame query optimization and DuckDB SQL-on-Parquet.
- Systematic auditing: duplicate entity IDs, skew, heavy tails, label noise.

## Key Equations & Mental Checks
- `Memory ~ sum(col_bytes) * selectivity_ratio`

## Industry Context
Standard workstation stack at modern data/ML teams before spinning up distributed Spark.

## Common Interview Traps
- Calling .collect() or converting to Pandas prematurely before filtering/aggregating.

## Implementation Targets
- Memory-bounded Polars + DuckDB EDA pipeline over a 5M-row Parquet transaction dataset.

## Exercises
- Ex 02.1.1: Audit and aggregate a 5M-row Parquet file under strict memory limits using DuckDB and Polars.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
