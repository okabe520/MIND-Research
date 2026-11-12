# Reproduction Matrix

The [main README](../README.md) contains the complete ordered commands. Paths below use the default `assets/` root; `MINER_ASSET_ROOT` changes that root. Committed `results/` files are historical references. Fresh execution means newly generated outputs, not a check of those references.

| Scientific conclusion / stage | Required inputs | Command or README sequence | Generated result | Original reference / comparison criterion | Current verification |
|---|---|---|---|---|---|
| Setup and basic model behavior | Fresh Python environment; no data | `python run.py doctor`; `verify`; `smoke` | Console readiness/record/synthetic checks | These three commands do not reproduce training | Fresh CPU installation and synthetic smoke executed; recorded-result verification executed |
| Original-data preparation | Both original compressed MIND ZIPs; public BERT/GloVe | `python run.py prepare --device cuda` (or `--skip-frozen`) | `preparation.json`, records/mappings/tokens/negative groups; optional frozen vectors | 126,695 train / 30,270 validation exposures; same-positive/label-zero negative policy | CPU training inputs and full frozen CUDA feature preparation executed from original ZIPs and freshly downloaded public resources |
| Full-BERT ranking quality | Prepared training inputs; CUDA | README 5: bundle -> startup -> encode -> evaluate | Local checkpoints/epoch predictions; `outputs/fullbert-evaluation/summary.json` | AUC/MRR/nDCG5/nDCG10: 0.677487/0.317101/0.345460/0.404907; report new run's actual metrics | Generated inputs accepted by Full-BERT bundle; two real optimizer updates, checkpoint save and resume executed; full five-epoch retraining not rerun |
| Frozen Dynamic K | Prepared frozen CLS and groups | README 6: `replay frozen/formal_train --execute --allow-long-run` | `assets/frozen/summary.json` | Three-seed nDCG10: fixed32 about 0.302776; adaptive about 0.297241; compare the complete fixed/adaptive matrix | Source/entry/dependency inspection; long matrix not rerun |
| Structural allocation / reconstruction | Frozen features and groups | README 7: structural prepare -> train -> analyze | `assets/structural/analysis.json`, `comparison_matrix.csv` | Fixed/adaptive/shuffled controls; separate architecture and allocation effects | Source/entry/dependency inspection; long matrix not rerun |
| Multi-interest and ranking-signal findings | Local Full-BERT initial/epoch states, predictions and trained vectors | README 8: error audit + signal/trajectory/coverage sequence | `assets/signal/{logit_summary,trajectory_summary,coverage_summary,coverage_shared_summary}.json` | Redundancy and shared/head-specific contributions; paired scoring contrasts | Missing trajectory entry added; full GPU analysis sequence not rerun |
| Independently trained simplified model | Prepared inputs; its own training; Full-BERT signal coverage for comparison | README 9 | `assets/simplification/main_results.json` | Simplified nDCG10 about 0.391157 versus original category intervention about 0.403934 | Simplified bundle created successfully from the regenerated inputs; training/analysis paths inspected; five-epoch simplified training not rerun |
| Fixed-checkpoint simplification | Local Full-BERT selected state and trained cache | `python run.py compare --device cuda --out outputs/scoring-comparison` | `summary.json`, `scores.npz`, `metrics.npz` | nDCG10 full/category/shared about 0.404907/0.403934/0.404850 | Source and synthetic scoring checked; full newly trained comparison not rerun |
| Cached and pipeline efficiency | Trained cache; full signal coverage; idle CUDA | README 11: benchmark sequence then two-sweep workload grid | `assets/inference_benchmark/benchmark_summary.json`; `assets/final_study/grid_summary.json` | Same methodology and ranking comparison; timings depend on hardware and load | Source/dependency inspection; timing benchmarks not rerun |
| Empty-history population fallback | Signal protocol, training-user references and coverage scores | README 12 | `assets/shrinkage/main_summary.json` | Empty-only nDCG10 about 0.406622 vs 0.404907; broad blending can harm longer histories; exploratory | Source/dependency inspection; complete grid not rerun |
| Training convergence | Local Full-BERT logs/epoch validation | `python run.py convergence --out outputs/convergence` | Summary, CSV and curves | Completed updates and loss/validation trends; no new training | New direct log-analysis entry provided; complete fresh-training curve not generated |
| Bounded continuation | Final resumable Full-BERT checkpoint, optimizer/RNG; prepared inputs | README 13.2: continuation prepare -> run -> analyze | `assets/continuation/analysis_summary.json`, `metrics.csv`, curves | Original 500-update final nDCG10 about 0.403303; no observed gain; new result need not match exactly | Original source made portable; no continuation training started |

## Interpretation

A successful `verify` reads the recorded reference results; it says nothing about whether the current machine has MIND or trained a model. `smoke` uses synthetic tensors. Preparation, training, checkpoint encoding, and analysis generate new artifacts in distinct stages.

A practical reproduction compares configurations, task/split, full exposures, and qualitative/metric differences, rather than exact checkpoint bytes or timings. Exact equality is still useful inside a fixed-checkpoint equation check; it is not imposed across independent training runs. Changing the selected epoch in a new run is legitimate; analysis must use that epoch's checkpoint and predictions.

Complete end-to-end retraining of all experiments has not been executed in the current validation pass. Expensive runs remain to be executed locally using the README. No new scientific result is claimed from the repair checks.

## Execution notes

Executed on Windows, November 12, 2026:

- Isolated checkout and fresh Python 3.11 environment; requirements plus Torch 2.5.1 CPU installed. Synthetic smoke and recorded-result checks passed without inherited project inputs.
- Original MIND ZIPs were the only reused data. BERT/GloVe were downloaded again; temporal records, categories, token arrays, five negative-group arrays, and all frozen CLS vectors were generated in a new asset root.
- The generated inputs passed preparation and were accepted by both Full-BERT and simplified training-bundle commands. The simplified bundle was created without starting its training.
- Full-BERT executed two real optimizer updates, saved its initial and updated states, and resumed from step 2 under the same bounded limit. It remained at step 2 and exited as `verification_complete`. No formal five-epoch training started.
- The CUDA checks used the installed pinned Torch 2.5.1+cu121 package; a separate fresh CUDA wheel installation was not tested. No old intermediate data, trained checkpoint, or prediction cache was used.
- README replay commands and source paths were checked. All long matrices, five-epoch retraining, complete new-model evaluations, and efficiency benchmarks remain unexecuted. Their verification status is static, not a claim of reproduced scientific results.
