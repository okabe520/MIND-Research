# Inference Efficiency

`src/analysis/inference_bench_*` measures cached ranking and paired BERT-pipeline timings. `final_study.py` evaluates history lengths 5/20/50, candidate counts 5/20/100 and batch sizes 1/16/64. `study_synthesis.py` combines both full sweeps. Category pooling uses the same checkpoint as weighted MINER.

```powershell
python run.py replay analysis/inference_bench_quality
python run.py replay analysis/inference_bench_timing
python run.py replay analysis/final_study init
```

`replay` prints commands; add `--execute` to run a stage.

Settings/results: [results/06_efficiency/protocol.json](../../results/06_efficiency/protocol.json), [results/06_efficiency/benchmark_summary.json](../../results/06_efficiency/benchmark_summary.json), [results/06_efficiency/final_grid/grid_summary.json](../../results/06_efficiency/final_grid/grid_summary.json).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
