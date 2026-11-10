# Cached, end-to-end and27-workload benchmarks

Run the quality gate first, then timing, then the warm reliability extension. Final grid: final_study init, quality, bench, verify; study_synthesis generates summaries. Cached 2.57x, cold including BERT about1.09x and the workload grid describe DIFFERENT scopes; never combine their denominators. Original profiler CUDA trace was empty; that attribution remains unverified. GPU benchmarks were not rerun during consolidation.

**Source stages:** `analysis/inference_bench_quality`, `analysis/inference_bench_timing`, `analysis/inference_bench_warm_extension`, `analysis/final_study`, `analysis/study_synthesis`.

**Plan command:** `python run.py replay analysis/inference_bench_quality` (does not execute).

**Configuration:** [results/06_efficiency/protocol.json](../../results/06_efficiency/protocol.json), [results/06_efficiency/final_grid/protocol.json](../../results/06_efficiency/final_grid/protocol.json).

**Evidence:** [results](../../results/06_efficiency).

**External assets:** `fullbert_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
