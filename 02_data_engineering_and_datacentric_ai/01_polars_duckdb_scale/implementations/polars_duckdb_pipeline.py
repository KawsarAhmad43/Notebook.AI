"""Production-standard memory-bounded Polars + DuckDB Parquet audit pipeline.

Requires:
    pip install polars duckdb numpy pyarrow

Usage:
    python polars_duckdb_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
import time

try:
    import duckdb
    import numpy as np
    import polars as pl
except ImportError as exc:
    raise SystemExit(
        "Missing optional production dependencies. Install them with:\n"
        "  pip install polars duckdb numpy pyarrow\n"
        f"Original error: {exc}"
    ) from exc


def generate_transactions_parquet(path: Path, num_rows: int = 5_000_000, chunk_size: int = 500_000) -> None:
    """Generate a multi-million-row Parquet dataset in bounded-memory chunks."""
    if path.exists():
        print(f"[gen] Reusing existing Parquet file: {path}")
        return

    rng = np.random.default_rng(42)
    countries = np.array(["US", "UK", "DE", "CA", "BR"])
    frames: list[pl.DataFrame] = []

    print(f"[gen] Generating {num_rows:,} rows -> {path} ...")
    for start in range(0, num_rows, chunk_size):
        n = min(chunk_size, num_rows - start)
        tx_id = np.arange(start, start + n, dtype=np.int64)
        # Inject ~0.1% duplicate transaction IDs to catch in the audit
        dup_mask = rng.random(n) < 0.001
        tx_id[dup_mask] = 1

        amount = rng.lognormal(mean=3.2, sigma=1.1, size=n).astype(np.float64)
        country = countries[rng.integers(0, len(countries), size=n)]
        is_fraud = (rng.random(n) < 0.012).astype(np.int8)

        frames.append(
            pl.DataFrame(
                {
                    "tx_id": tx_id,
                    "user_id": rng.integers(1, 200_000, size=n, dtype=np.int64),
                    "country": country,
                    "amount": amount,
                    "is_fraud": is_fraud,
                    "padding_notes": pl.Series([f"merchant_meta_{i % 50}" for i in range(n)]),
                }
            )
        )

    # Write with 100k row groups so predicate pushdown can prune efficiently
    pl.concat(frames).write_parquet(path, row_group_size=100_000)
    print(f"[gen] Wrote {path.stat().st_size / (1024 * 1024):.1f} MB Parquet.")


def run_polars_lazy_audit(path: Path) -> None:
    """Audit using Polars LazyFrame with projection + predicate pushdown."""
    t0 = time.perf_counter()
    lazy_plan = (
        pl.scan_parquet(path)
        .filter(pl.col("country") == "US")
        .select(["tx_id", "amount", "is_fraud"])
        .group_by("is_fraud")
        .agg(
            [
                pl.len().alias("row_count"),
                pl.col("tx_id").n_unique().alias("unique_tx_ids"),
                pl.col("amount").median().alias("p50_amount"),
                pl.col("amount").quantile(0.99).alias("p99_amount"),
                pl.col("amount").max().alias("max_amount"),
            ]
        )
    )
    print("\n--- Polars Optimized Query Plan ---")
    print(lazy_plan.explain())

    result = lazy_plan.collect(streaming=True)
    dt = time.perf_counter() - t0
    print(f"--- Polars Result ({dt:.2f}s) ---")
    print(result)


def run_duckdb_audit(path: Path) -> None:
    """Audit directly on Parquet using DuckDB with a strict 512MB RAM cap."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='512MB';")
    con.execute("PRAGMA threads=4;")

    query = f"""
    SELECT
        country,
        COUNT(*) AS total_rows,
        COUNT(*) - COUNT(DISTINCT tx_id) AS duplicate_tx_ids,
        ROUND(AVG(is_fraud) * 100, 3) AS fraud_pct,
        ROUND(APPROX_QUANTILE(amount, 0.50), 2) AS p50_amount,
        ROUND(APPROX_QUANTILE(amount, 0.99), 2) AS p99_amount
    FROM read_parquet('{path.as_posix()}')
    GROUP BY country
    ORDER BY total_rows DESC;
    """
    df = con.execute(query).fetchdf()
    dt = time.perf_counter() - t0
    print(f"\n--- DuckDB SQL-on-Parquet Audit ({dt:.2f}s) ---")
    print(df)


if __name__ == "__main__":
    parquet_path = Path(__file__).parent / "transactions_5m.parquet"
    generate_transactions_parquet(parquet_path, num_rows=5_000_000)
    run_polars_lazy_audit(parquet_path)
    run_duckdb_audit(parquet_path)
