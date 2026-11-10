# Empty-history population fallback

Dependency: signal protocol + full coverage population500 cached scores. Order: freeze protocol, evaluate grid, statistics, baseline/minority diagnostics. The reported fallback uses the training-reference M500 population score ONLY for H=0; it is not click popularity. Same validation used for exploratory selection and analysis; intervals are conditional, not selection-adjusted.

**Source stages:** `analysis/freeze_shrink_protocol`, `analysis/evaluate_shrink_grid`, `analysis/shrink_statistics`, `analysis/shrink_baselines_minority`.

**Plan command:** `python run.py replay analysis/freeze_shrink_protocol` (does not execute).

**Configuration:** [results/07_empty_history/protocol.json](../../results/07_empty_history/protocol.json), [results/07_empty_history/selection.json](../../results/07_empty_history/selection.json).

**Evidence:** [results](../../results/07_empty_history).

**External assets:** `fullbert_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
