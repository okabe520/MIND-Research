# Experimental Results

| Directory | Records |
|---|---|
| `01_fullbert/` | Five-epoch Full-BERT metrics and update trace |
| `02_dynamic_k/` | Frozen fixed/dynamic K and structural allocation comparisons |
| `03_head_analysis/` | Ranking-signal decomposition and interest redundancy |
| `04_simplified_training/` | Independent category-pooling metrics and representation analysis |
| `05_scoring_methods/` | Per-exposure metrics for fixed-checkpoint scoring interventions |
| `06_efficiency/` | Cached/BERT-pipeline timings and both 27-workload sweeps |
| `07_empty_history/` | Population mixtures, empty-history and minority-category analyses |

Metric arrays use columns `[AUC, MRR, nDCG@5, nDCG@10]`. Rows represent complete internal-validation exposures. `python run.py verify` compares per-exposure aggregates with run summaries. Source/input fingerprints in result records identify the files used by each run; new analyses create separate protocol and result files.
