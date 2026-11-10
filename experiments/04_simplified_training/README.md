# Independently trained category pooling

Use `python run.py training-bundle --model simplified --out outputs/simplified_bundle` for a NEW training bundle. The simplified category head is not MINER K=1 and is not inference-only removal of heads. Analysis order: audit, inference, statistics.

**Source stages:** `simplified/worker`, `analysis/simple_analysis_audit`, `analysis/simple_analysis_inference`, `analysis/simple_analysis_statistics`.

**Plan command:** `python run.py replay simplified/worker` (does not execute).

**Configuration:** [results/04_simplified_training/config.json](../../results/04_simplified_training/config.json), [results/04_simplified_training/analysis/protocol.json](../../results/04_simplified_training/analysis/protocol.json).

**Evidence:** [results](../../results/04_simplified_training).

**External assets:** `simplified_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
