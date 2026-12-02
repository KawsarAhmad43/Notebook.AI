# Phase 02: Data Engineering, Leakage Forensics & Data-Centric AI

> Audit multi-GB data with Polars/DuckDB, eliminate all leakage, handle missingness/imbalance, engineer OOF/ASOF features, and curate web-scale data.

## Topics / Chapters

### [02.01 — Columnar Auditing & Multi-GB Pipelines (Polars & DuckDB)](./01_polars_duckdb_scale/index.html)
- **Intuition:** Pandas copies aggressively and OOMs. Apache Arrow columnar engines with lazy plans process 10GB-100GB on a single machine.
- **Industry:** Standard workstation stack at modern data/ML teams before spinning up distributed Spark.
- **Exercises:** 1 tasks in `./01_polars_duckdb_scale/exercises/`

### [02.02 — Data Leakage Forensics (Preprocessing, Temporal, Group, Proxy)](./02_data_leakage_forensics/index.html)
- **Intuition:** A 99% offline score that collapses to 52% in production almost always traces to target or future leakage.
- **Industry:** Catching hidden leakage in code review is a hallmark of senior ML engineers.
- **Exercises:** 1 tasks in `./02_data_leakage_forensics/exercises/`

### [02.03 — Missingness (MCAR/MAR/MNAR), Outliers & Extreme Imbalance](./03_missingness_outliers_imbalance/index.html)
- **Intuition:** Mean imputation destroys variance and MNAR signal; naive SMOTE leaks and ruins probability calibration.
- **Industry:** Fraud, ads CTR, anomaly detection, and medical screening operate at 0.01%-2% positive rates.
- **Exercises:** 1 tasks in `./03_missingness_outliers_imbalance/exercises/`

### [02.04 — OOF Target Encoding, Point-in-Time ASOF Joins & Temporal Features](./04_feature_engineering_craft/index.html)
- **Intuition:** Raw IDs and timestamps need point-in-time historical statistics and smoothed encodings to unlock strong tabular performance.
- **Industry:** Clean point-in-time features often beat complex deep models on structured enterprise problems.
- **Exercises:** 1 tasks in `./04_feature_engineering_craft/exercises/`

### [02.05 — Web-Scale Curation, MinHash Dedup & Active Learning](./05_pretraining_data_and_active_learning/index.html)
- **Intuition:** Data quality beats architecture tweaks: FineWeb/Llama-3 gains came heavily from aggressive deduplication, filtering, and data mixtures.
- **Industry:** Every frontier LLM and robotics team runs dedicated Data-Centric pipelines.
- **Exercises:** 1 tasks in `./05_pretraining_data_and_active_learning/exercises/`
