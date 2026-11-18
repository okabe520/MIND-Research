# Fixed-Checkpoint Scoring

`tools/evaluate.py` and `src/analysis/inference_bench_common.py` score full MINER, category-only pooling, uniform averaging and shared-content attention using one Full-BERT checkpoint. This is distinct from independent category-pooling training. Shared attention uses a single load-time averaged context code; `python run.py evaluate --methods shared,shared_reference` compares it with the original calculation.

```powershell
python run.py compare --device cpu --limit 8
```

`replay` prints commands; add `--execute` to run a stage.

Settings/results: [results/03_head_analysis/protocol.json](../../results/03_head_analysis/protocol.json), [results/05_scoring_methods/metrics.npz](../../results/05_scoring_methods/metrics.npz), [results/05_scoring_methods/shared_metrics.npz](../../results/05_scoring_methods/shared_metrics.npz).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
