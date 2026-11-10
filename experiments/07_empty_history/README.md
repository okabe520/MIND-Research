# Empty-History Population Fallback

`src/analysis/evaluate_shrink_grid.py` substitutes the population500 score only for H=0; other exposures keep the original scores. `freeze_shrink_protocol`, `shrink_statistics` and `shrink_baselines_minority` define and analyse the fixed mixture grid. Population scores use training-reference histories, not validation click popularity.

```powershell
python run.py replay analysis/freeze_shrink_protocol
python run.py replay analysis/evaluate_shrink_grid
```

`replay` prints commands; add `--execute` to run a stage.

Settings/results: [results/07_empty_history/protocol.json](../../results/07_empty_history/protocol.json), [results/07_empty_history/selection.json](../../results/07_empty_history/selection.json), [results/07_empty_history/main_summary.json](../../results/07_empty_history/main_summary.json).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
