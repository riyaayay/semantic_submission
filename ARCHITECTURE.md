# Complete System Architecture — Business Entity Resolution & AWS Lakehouse

This document maps every stage of the end-to-end pipeline—from raw TSV ingestion and GPU-accelerated entity resolution to Kimball star-schema Parquet generation, S3/Glue/Athena warehousing, and automated Lambda quality gates—directly to the exact files, classes, and functions in this repository.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    %% Stage 1: Raw Inputs
    RAW["Raw Test TSVs<br/>dataset/test/test_source1.tsv (1.73M S1)<br/>dataset/test/test_source2.tsv & test_source3.tsv (9.97M Targets)"]
    TRAIN["Raw Train TSVs (Offline Training)<br/>dataset/train/train_source{1,2,3}.tsv<br/>dataset/train/train_ground_truth.tsv"]

    %% Stage 2: Normalization & Blocking
    RAW -->|"predict.py: run_inference()"| PREP["Text & Script Normalization<br/>blocking.py: extract_record_features()<br/>translit.py: indic_to_latin(), _fold_to_devanagari()<br/>blocking.py: _clean_text(), phonetic_skeleton()"]
    PREP -->|"Country loop (France, US, India)"| BLK["Multi-Path Inverted-Index Blocking<br/>blocking.py: MultiPathBlocker<br/>- build_index_for_country()<br/>- query_s1_for_country()"]
    PREP -->|"v9 / v10 semantic retrieval"| SEM_BLK["Multilingual Embedding Top-K Retrieval<br/>v8_pipeline.py: semantic_candidates()<br/>semantic.py: load_model(), embed(), topk_search()<br/>models/semantic_minilm/"]

    BLK --> MERGE_CAND["Candidate Merge & Indexing<br/>v8_pipeline.py: pair_arrays()<br/>-> (s_ids, t_ids, ia, ib)"]
    SEM_BLK --> MERGE_CAND

    %% Stage 3: GPU Feature Engineering & Scoring
    MERGE_CAND -->|"np.memmap (X_country)"| FEAT["GPU Pairwise Feature Engine (50 features)<br/>v8_pipeline.py: features_into(), semantic_features_into()<br/>gpu_features.py: build_country_vocab(), encode_bank(),<br/>features_v8(), pair_features_v8(), add_group_features()<br/>gpu_strings.py: encode_strings(), build_peq(), lcs_length(), levenshtein()<br/>semantic.py: pair_cosine()"]

    FEAT -->|"XGBoost CUDA booster"| XGB["Pairwise Scorer & Self-Training<br/>v8_pipeline.py: predict() [v8_predict]<br/>v8_pipeline.py: self_train()<br/>models/xgboost_matcher_v10.json / v9"]

    XGB -->|"v10 only (France, US)"| JUDGE["Set-Level Adjudication Network<br/>judge.py: topm_groups(), tt_edge_features(),<br/>load_judge(), SetJudge, BiasedEncoderLayer<br/>v8_pipeline.py: judge_scores()<br/>models/judge_v10.pt (488,784 params)"]

    %% Stage 4: Decision & Output TSVs
    XGB -->|"v9 (India)"| DEC["1-to-Many Exclusive Assignment<br/>decision.py: _exclusive()<br/>assign_threshold() / assign_expected_f()"]
    JUDGE --> DEC

    DEC -->|"Checkpoints & TSVs"| OUT_TSV["Inference Deliverables<br/>output/matching_results.tsv<br/>output/candidate_pairs.tsv<br/>assemble_matches_lowmem.py (merges v10 FR/US + v9 IN)"]

    %% Training Sub-flow
    TRAIN -->|"train_matcher.py: train_v7() / CLI"| TR_PIPE["Offline Training Pipeline<br/>v8_pipeline.py: train_v8(), train_booster(),<br/>_train_judge_stage()<br/>judge.py: train_judge(), rlcd_loss()"]
    TR_PIPE -.->|"Produces weights & configs"| XGB
    TR_PIPE -.-> JUDGE

    %% Stage 5: Lakehouse ETL
    OUT_TSV -->|"Option A: Local Polars + PyArrow"| ETL_LOC["Local Star-Schema ETL<br/>export_lakehouse.py: build_star_schema()<br/>_extract_s1_features(), _extract_target_features(),<br/>_write_partitioned()"]
    OUT_TSV -->|"Option B: AWS Glue PySpark"| ETL_GLUE["Cloud PySpark ETL (Glue 4.0)<br/>deploy/glue_etl_job.py:<br/>clean_name(), phonetic_skeleton(), write_gold()"]

    ETL_LOC --> GOLD["Partitioned Snappy Parquet (1.06 GB)<br/>dim_canonical_entity / dim_target_record /<br/>fact_entity_summary / fact_resolution_links<br/>(Hive-partitioned by country)"]
    ETL_GLUE -->|"Writes directly to S3"| S3

    %% Stage 6: S3, Glue Catalog & Athena
    GOLD -->|"deploy/s3_upload.py: upload_all()<br/>or deploy/aws_deploy.ps1"| S3["Amazon S3 Lakehouse<br/>s3://riya-entity-lakehouse-2026/lakehouse_gold/"]
    S3 -->|"sql/athena_warehouse_ddl.sql<br/>& Glue Crawler"| CAT["AWS Glue Data Catalog<br/>DB: entity_resolution_dw (4 external tables)<br/>deploy/bootstrap_aws_pipeline.py: create_glue_crawler()"]
    CAT --> ATHENA["Amazon Athena Serverless SQL<br/>sql/athena_warehouse_ddl.sql (Queries 1-4)<br/>aws_results/query1_quality_gate.csv<br/>aws_results/query2_executive_rollup.csv"]

    %% Stage 7: Automated Quality Gate & Optional Redshift
    EV["EventBridge Daily Schedule / S3 Event<br/>bootstrap_aws_pipeline.py: create_eventbridge_rule()"] -->|"Invokes"| LMB["AWS Lambda Quality Gate (5 Checks)<br/>deploy/lambda_quality_gate/handler.py:<br/>lambda_handler(), run_query(), wait_for_query(), fetch_rows()"]
    LMB -->|"Executes SQL against"| ATHENA
    LMB -->|"Writes JSON PASS/FAIL"| LMB_OUT["S3 & Committed Report<br/>s3://.../athena-results/quality-gate-latest.json<br/>aws_results/lambda_quality_gate.json"]

    CAT -.->|"Optional cross-engine check"| RS["Amazon Redshift Serverless<br/>deploy/redshift_verify.py: main(), run_sql(), save_csv()"]
```

---

## 2. Stage-by-Stage Code Reference

### Stage 1: Raw Input Ingestion & Run Orchestration
- **Inputs:**
  - `dataset/test/test_source1.tsv` — 1,732,544 deduplicated Source-1 entities (`entity_id`, `country`, `business_name`, `business_address`).
  - `dataset/test/test_source2.tsv` & `dataset/test/test_source3.tsv` — 9,969,589 noisy Source-2/Source-3 vendor records.
- **Orchestrator:** [`code/business_entity_resolution/src/predict.py`](code/business_entity_resolution/src/predict.py) → `run_inference()`.
  - Loads model config (`models/config_v10.pkl` or `models/config_v9.pkl`), XGBoost booster (`models/xgboost_matcher_v10.json`), optional source tensors (`v10_source.pt` / `v9_source.pt`), and v10 judge weights (`models/judge_v10.pt`).
  - Computes a deterministic SHA-256 fingerprint over model weights, config, and source modules via `compute_run_fingerprint()` so stale country checkpoints are invalidated automatically; resumes valid per-country checkpoints (`matches_<country>.pkl`, `cands_<country>.pkl`) via `load_checkpoint()`.
  - Reads S1, S2, and S3 TSVs via Polars (`pl.read_csv`), concatenates S2 + S3 into `df_targets_full`, and processes each country (`France`, `US`, `India`) in isolation.

### Stage 2: Normalization, Multi-Path Blocking & Semantic Retrieval
- **Text & Address Normalization:**
  - [`code/business_entity_resolution/src/blocking.py`](code/business_entity_resolution/src/blocking.py) → `extract_record_features(df, is_s1)`:
    - Calls `_transliterate()` (delegating to [`translit.py`](code/business_entity_resolution/src/translit.py) → `_fold_to_devanagari()`, `indic_to_latin()` to fold 9 Indic Unicode blocks into Latin).
    - Calls `_clean_text()` (accent stripping, punctuation removal, dotted-acronym joining) and `phonetic_skeleton()` (consonant skeleton key).
    - Extracts `postal_code` and `house_num` for address-based blocking keys.
  - *(Legacy/CPU feature path also uses [`normalizer.py`](code/business_entity_resolution/src/normalizer.py) → `strip_accents()`, `normalize_business_name()`, `extract_postal_code()`, `normalize_address()`.)*
- **Inverted-Index Blocking:**
  - [`blocking.py`](code/business_entity_resolution/src/blocking.py) → `MultiPathBlocker`:
    - `build_index_for_country(prep_targets)`: builds inverted lists over name prefixes (8-char, 5-char), first 2 words, salient tokens, phonetic skeleton prefixes, postal+house anchors, and India-gated address bigrams (using `refine_tokens()` to split over-common hub keys by address tokens).
    - `query_s1_for_country(prep_s1)`: retrieves up to `max_per_s1` ranked candidate target IDs per S1 entity.
- **Multilingual Semantic Retrieval (v9/v10):**
  - [`v8_pipeline.py`](code/business_entity_resolution/src/v8_pipeline.py) → `semantic_candidates(prep_s1, prep_targets)` calls [`semantic.py`](code/business_entity_resolution/src/semantic.py) (`load_model()` loading `models/semantic_minilm/`, `embed()`, and `topk_search()`) to add the top-10 target records by name-embedding cosine similarity to `cands_map`.
  - `v8_pipeline.py` → `pair_arrays(cands_map)` converts candidate sets into flat integer index arrays `(s_ids, t_ids, ia, ib)`.

### Stage 3: GPU Pairwise Feature Engineering, Scoring & Set Adjudication
- **Memmap Feature Matrix:**
  - `predict.py: run_inference()` allocates a disk-backed `np.memmap` (`X_country`, shape `(n_pairs, len(feature_names))`) in `tempdir` to keep host RAM bounded across 22M–64M pairs per country.
- **GPU Feature Computation (50 features in v9/v10):**
  - [`v8_pipeline.py`](code/business_entity_resolution/src/v8_pipeline.py) → `features_into()` delegates to [`gpu_features.py`](code/business_entity_resolution/src/gpu_features.py):
    - `build_country_vocab(prep_targets)`: fits label-free per-country token/char-trigram IDF and legal-form position statistics.
    - `encode_bank(prep, vocab, ...)`: packs strings and token tables into `RecordBank` tensors on GPU.
    - `features_v8()` → `pair_features_v8()` + `add_group_features()`: computes bit-parallel LCS and Levenshtein similarities via [`gpu_strings.py`](code/business_entity_resolution/src/gpu_strings.py) (`encode_strings()`, `build_peq()`, `lcs_length()`, `levenshtein()`), TF-IDF/trigram cosines, soft token alignment (`_soft()`), and within-S1 group gap features.
  - `v8_pipeline.py` → `semantic_features_into()` calls `semantic.py: pair_cosine()` to populate name/address embedding cosines and best-candidate gaps.
- **Pairwise XGBoost Scoring & Unsupervised Domain Adaptation:**
  - `v8_pipeline.py` → `predict(model, X_country)` (`v8_predict`) runs chunked CUDA inference (`device="cuda"`).
  - `v8_pipeline.py` → `self_train(model, v8_source, X_country, scores_all)` adapts the booster to the target country using high-confidence pseudo-labels (`p >= 0.97` or `p <= 0.03`) combined with labelled source data, then re-scores `X_country`.
- **Set-Level Adjudication Network (v10):**
  - [`judge.py`](code/business_entity_resolution/src/judge.py) → `topm_groups()` selects each S1 entity's top-32 candidates; `tt_edge_features()` computes 13 target-to-target consistency edge features; `load_judge()` loads `models/judge_v10.pt` (`SetJudge`, `BiasedEncoderLayer`, 488,784 parameters).
  - `v8_pipeline.py` → `judge_scores()` runs batched inference to produce calibrated evidential Beta match probabilities (`beta_mean()`).

### Stage 4: Exclusive Assignment & TSV Output Assembly
- **Mutual-Exclusivity Decision Rule:**
  - [`decision.py`](code/business_entity_resolution/src/decision.py) → `assign_threshold()` or `assign_expected_f()` calls `_exclusive(pairs, scores)` to guarantee every S2/S3 `target_id` is assigned to at most one S1 entity (its highest-scoring match), then filters by `tau` or expected-$F_\beta$ (`best_expected_f_set()`).
- **Outputs & Multi-Version Assembly:**
  - `predict.py: run_inference()` saves `matches_<country>.pkl` / `cands_<country>.pkl` and writes `output/matching_results.tsv` and `output/candidate_pairs.tsv`.
  - [`assemble_matches_lowmem.py`](code/business_entity_resolution/src/assemble_matches_lowmem.py) streams a base `matching_results.tsv` (v9 India) and replaces `France` and `US` rows from v10 country checkpoints.

### Stage 5: Kimball Star-Schema Parquet ETL (Local or Glue PySpark)
Transforms raw `test_source{1,2,3}.tsv`, `output/matching_results.tsv`, and `output/candidate_pairs.tsv` into 4 Snappy-compressed, `country`-partitioned Parquet tables (`1.06 GB` total):
- `dim_canonical_entity` (1,732,544 S1 rows, 311.7 MB)
- `dim_target_record` (9,969,589 S2+S3 rows, 641.6 MB)
- `fact_entity_summary` (1,732,544 per-S1 telemetry rows, 20.3 MB)
- `fact_resolution_links` (5,799,165 resolved 1-to-many links, 84.3 MB)

Two equivalent implementations exist:
1. **Local Polars/PyArrow:** [`code/business_entity_resolution/src/export_lakehouse.py`](code/business_entity_resolution/src/export_lakehouse.py) → `build_star_schema()`, `_extract_s1_features()`, `_extract_target_features()`, `_write_partitioned()` (`pyarrow.parquet.write_to_dataset(..., partition_cols=["country"], compression="snappy")`).
2. **AWS Glue 4.0 PySpark:** [`deploy/glue_etl_job.py`](deploy/glue_etl_job.py) → reads TSVs from `s3://riya-entity-lakehouse-2026/raw-input/`, applies `clean_name()` and `phonetic_skeleton()`, and writes Parquet directly to `s3://riya-entity-lakehouse-2026/lakehouse_gold/` via `write_gold()` (recorded run: 3m 57s, 2 × G.1X DPUs, \$0.058 in [`aws_results/glue_job_run.json`](aws_results/glue_job_run.json)).

### Stage 6: S3 Upload, Glue Data Catalog & Amazon Athena
- **S3 Upload:** [`deploy/s3_upload.py`](deploy/s3_upload.py) → `upload_all()` (`create_bucket_if_not_exists()`, `collect_files()`) uploads `output/lakehouse_gold/` to `s3://riya-entity-lakehouse-2026/lakehouse_gold/`. (PowerShell/Bash wrappers also exist in [`deploy/aws_deploy.ps1`](deploy/aws_deploy.ps1) and [`deploy/aws_deploy.sh`](deploy/aws_deploy.sh).)
- **Catalog & DDL:** [`sql/athena_warehouse_ddl.sql`](sql/athena_warehouse_ddl.sql) creates database `entity_resolution_dw`, registers all 4 Hive-partitioned external Parquet tables in the AWS Glue Data Catalog, runs `MSCK REPAIR TABLE`, and defines verification queries (`Query 1`–`Query 4`).
- **Pipeline Bootstrap:** [`deploy/bootstrap_aws_pipeline.py`](deploy/bootstrap_aws_pipeline.py) provisions the Glue job (`create_glue_job()`), Glue crawler (`create_glue_crawler()`), Lambda function (`deploy_lambda()`), and EventBridge daily schedule (`create_eventbridge_rule()`).

### Stage 7: Automated Lambda Quality Gate & Optional Redshift Verification
- **Lambda Quality Gate:** [`deploy/lambda_quality_gate/handler.py`](deploy/lambda_quality_gate/handler.py) → `lambda_handler()` (triggered on demand or by EventBridge daily at 02:00 UTC) executes 5 Athena checks via `run_query()`, `wait_for_query()`, and `fetch_rows()`:
  1. `check_mutual_exclusivity()` — 0 duplicate `target_id` assignments per country.
  2. `check_row_count()` on `dim_canonical_entity` — exact match to `1,732,544`.
  3. `check_row_count()` on `dim_target_record` — exact match to `9,969,589`.
  4. `check_referential_integrity()` — 0 orphan `entity_id` rows in `fact_resolution_links`.
  5. `check_cross_table_checksum()` — `SUM(matched_target_count)` in `fact_entity_summary` equals `COUNT(*)` in `fact_resolution_links` (`5,799,165`).
  - Writes the JSON report to `s3://riya-entity-lakehouse-2026/athena-results/quality-gate-latest.json` (live PASS output committed in [`aws_results/lambda_quality_gate.json`](aws_results/lambda_quality_gate.json)).
- **Optional Redshift Serverless Comparison:** [`deploy/redshift_verify.py`](deploy/redshift_verify.py) → `main()`, `run_sql()`, `save_csv()` creates an external schema over `entity_resolution_dw` and executes Queries 1 and 2 via the Redshift Data API for runtime comparison.
