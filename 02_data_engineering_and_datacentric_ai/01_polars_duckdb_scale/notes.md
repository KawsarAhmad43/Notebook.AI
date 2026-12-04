# 02.01 — Columnar Auditing & Multi-GB Pipelines (Polars & DuckDB)

## 1. What You Will Learn & Real ML Problem

Imagine you are training a fraud model on a **5-million-row** (or 20 GB) transaction Parquet file with 40 columns (`transaction_id`, `user_id`, `merchant_id`, `amount`, `country`, `device_fp`, `is_fraud`, and 33 raw metadata strings). Your laptop has 16 GB of RAM, and for your current experiment you only need two columns (`amount` and `is_fraud`) for transactions where `country == "US"` and `amount > 100`.

If you reach for `pandas.read_parquet("txns.parquet")`, Pandas eagerly reads **all 40 columns** and **all 5 million rows** into memory first, allocates Python string objects for every text column, and then copies the DataFrame again when you filter it. On a 20 GB file, your Python process is killed by the OS before you compute a single mean.

In this lesson, you will learn how **columnar memory layouts** (Apache Arrow), **projection and predicate pushdown**, and **lazy query engines** (Polars & DuckDB) let a single workstation audit and aggregate 10 GB–100 GB datasets without blowing up RAM.

---

## 2. Watch It Break (Minimal Example)

Here is the classic 6-line Pandas anti-pattern that crashes production EDA jobs:

```python
import pandas as pd

# 1. Eagerly loads ALL 40 columns and ALL 5M rows into RAM
df = pd.read_parquet("transactions_5m.parquet")
# 2. Allocates a second giant copy just to filter
us_high = df[(df["country"] == "US") & (df["amount"] > 100.0)]
# 3. Only uses 2 columns at the very end!
print(us_high.groupby("is_fraud")["amount"].mean())
```

**Why it fails:**
1. **No projection pushdown:** Even though you only use `country`, `amount`, and `is_fraud`, Pandas deserializes all 37 unused columns (including heavy string columns).
2. **No predicate pushdown:** Parquet files are split into **row groups** with min/max statistics in the footer. Pandas ignores those stats and decompresses every row group.
3. **Eager materialization + copies:** Each `[...]` filter allocates new buffers. Peak RAM easily reaches **3x–5x** the uncompressed dataset size.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Row Storage vs. Columnar (Arrow) Storage

In row-oriented storage (like Python `list[dict]` or CSV), all fields of row 0 sit next to each other in memory, followed by row 1. To sum `amount`, the CPU has to jump over `user_id`, `country`, and `device_fp` on every single row—thrashing the CPU cache.

In **columnar storage** (Apache Arrow), every column is stored as a contiguous typed buffer (`float64`, `int64`, `uint8` bitmask for nulls):

```text
ROW STORAGE (list[dict] / CSV) — cache misses when scanning 1 column:
  Row 0: [tx_id=1 | user=42 | country="US" | amount=120.5 | is_fraud=0]
  Row 1: [tx_id=2 | user=99 | country="UK" | amount= 15.0 | is_fraud=0]
  Row 2: [tx_id=3 | user=17 | country="US" | amount=990.0 | is_fraud=1]

COLUMNAR STORAGE (Apache Arrow) — SIMD-friendly contiguous buffers:
  tx_id   : [  1,   2,   3]            (contiguous int64)
  user    : [ 42,  99,  17]            (contiguous int64)
  amount  : [120.5, 15.0, 990.0]       (contiguous float64)
  validity: [1, 1, 1]                  (1 bit per value for NULLs)
```

### B. Projection Pushdown & Predicate Pushdown

When you write a lazy query in Polars or SQL in DuckDB, the query optimizer rewrites your plan **before** reading a single byte from disk:

1. **Projection Pushdown:** Only the columns referenced anywhere in your query (`country`, `amount`, `is_fraud`) are decoded from the Parquet file. The other 37 columns are never touched.
2. **Predicate Pushdown (Row-Group Pruning):** A Parquet file is divided into Row Groups (say, 100,000 rows each). The Parquet footer stores `min(amount)` and `max(amount)` for every row group. If your filter is `amount > 1000` and Row Group 3 has `max(amount) == 450`, the engine **skips Row Group 3 completely** without decompressing it.

```text
Parquet File (5M rows = 50 Row Groups x 100k rows, 40 cols)
  |
  +--> [Projection Pushdown] Read ONLY 3/40 cols (7.5% of columns)
  |
  +--> [Predicate Pushdown]  Check Row Group min/max metadata:
         RG 0: max(amount)= 80   --> SKIP (0 bytes read)
         RG 1: max(amount)=520   --> READ & filter
         RG 2: max(amount)= 95   --> SKIP (0 bytes read)
         ...
```

### C. The Memory Budget Formula

You can estimate peak working memory before running any pipeline:

$$\text{Memory} \approx \left(\sum_{c \in \text{used cols}} \text{bytes}(c)\right) \times \text{selectivity\_ratio}$$

**Concrete numbers:**
- **Dataset:** 5,000,000 rows, 40 columns (avg 8 bytes/col after encoding) = **1,600 MB** raw.
- **Naive Pandas:** Loads 40 cols * 5M rows * 8B + string overhead + filter copy $\approx$ **3,500–5,000 MB**.
- **Lazy Polars / DuckDB:** Reads 3 cols * 8B = 24B/row. With 10% row-group selectivity (`selectivity_ratio = 0.10`), active data is $5\text{M} \times 24\text{B} \times 0.10 \approx$ **12 MB**!

### D. Systematic ML Data Auditing

Fast pipelines are useless if your data is silently broken. Every ML audit should check four things before modeling:
1. **Duplicate entity IDs:** Does `transaction_id` repeat? If yes, your row count is inflated and train/val splits may leak.
2. **Heavy tails & skew:** Compare `p50` (median) vs `p99` and `max`. Transaction amounts often span 5 orders of magnitude; linear models and unscaled neural nets will explode without log/quantile transforms.
3. **Null rates per column:** A feature that is 98% null in production but 2% null in dev indicates an upstream logging bug.
4. **Label noise / class balance:** Check positive rate (`mean(is_fraud)`) per country or time bucket to catch missing labels.

---

## 4. Code Walkthrough

We provide two complementary scripts in `implementations/`:

### 1. `implementations/columnar_audit_scratch.py` (Pure Python, Zero Dependencies)
Demonstrates the exact mechanics under the hood using Python's standard library (`array.array`, `tracemalloc`):
- `RowGroup` stores columnar `array('d')` / `array('q')` buffers plus precomputed `min`/`max` statistics per column.
- `ColumnarTable.query(columns, min_amount, country_filter)` implements **projection pushdown** (only touches requested column arrays) and **predicate pushdown** (skips entire `RowGroup`s whose `max_amount < min_amount`).
- `audit_columnar_table(...)` computes duplicate ID counts, null counts, and `p50`/`p95`/`p99` quantiles in a single pass, and benchmarks memory against a naive `list[dict]` row representation using `tracemalloc`.

### 2. `implementations/polars_duckdb_pipeline.py` (Production Pattern)
Demonstrates the industry stack (`polars` + `duckdb`):
- Generates a synthetic 5,000,000-row Parquet transaction dataset (configurable row count for quick local runs).
- Runs a **Polars `LazyFrame`** audit using `.scan_parquet()`, `.filter()`, `.select()`, and `.collect(streaming=True)` so only required columns and matching row groups enter RAM.
- Runs a **DuckDB** SQL-on-Parquet audit with `PRAGMA memory_limit='512MB'` computing exact duplicate counts, `APPROX_QUANTILE`, and fraud rates by country directly from disk.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **Polars vs. DuckDB:** Use **Polars** when building Pythonic feature engineering pipelines with complex expressions, window functions, and Arrow zero-copy handoff to PyTorch/XGBoost. Use **DuckDB** when you have complex multi-table SQL joins, ad-hoc BI/auditing queries, or want out-of-core disk spilling (`temp_directory`) on datasets larger than RAM.
- **When to move to Spark / Ray Data:** Only when a single NVMe workstation (64–128 GB RAM) cannot finish the job in your SLA (typically >200 GB–1 TB). Distributed overhead is huge; a single machine with DuckDB/Polars routinely beats a 10-node Spark cluster on <50 GB data.

### Common Interview Traps
1. **Calling `.collect()` or `.to_pandas()` too early:** Doing `pl.scan_parquet(...).collect().filter(...)` destroys lazy optimization—you just forced Polars to materialize the entire table before filtering.
2. **Row-group size misconfiguration:** Writing Parquet with 1 giant row group disables predicate pushdown; writing 10,000 tiny row groups destroys compression and creates metadata overhead. Aim for **100k–1M rows (64–128 MB) per row group**.
3. **Confusing `COUNT(*)` with `COUNT(DISTINCT entity_id)`:** Always audit primary key uniqueness before joining tables; a 1-to-many join on duplicate keys silently multiplies your dataset size.

### Practice Plan
1. Run the from-scratch columnar engine and memory benchmark:
   ```bash
   python 02_data_engineering_and_datacentric_ai/01_polars_duckdb_scale/implementations/columnar_audit_scratch.py
   ```
2. (Optional, if `polars` and `duckdb` are installed) Run the production 5M-row pipeline:
   ```bash
   python 02_data_engineering_and_datacentric_ai/01_polars_duckdb_scale/implementations/polars_duckdb_pipeline.py
   ```
3. Complete the exercise in `exercises/ex_01_columnar_audit.py` and verify it:
   ```bash
   python 02_data_engineering_and_datacentric_ai/01_polars_duckdb_scale/exercises/verify_ex_01.py
   ```
