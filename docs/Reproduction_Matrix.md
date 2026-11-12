# Reproduction Matrix

The [main README](../README.md) contains the complete ordered commands. Paths below use the default `assets/` root; `MINER_ASSET_ROOT` changes that root. Committed `results/` files provide reference values for the experiment outputs below.

| Scientific conclusion / stage | Required inputs | Command or README sequence | Generated result | Original reference / comparison criterion |
|---|---|---|---|---|
| Setup and basic model behavior | Fresh Python environment; no data | `python run.py doctor`; `verify`; `smoke` | Console readiness/record/synthetic checks | These three commands do not reproduce training |
| Original-data preparation | Both original compressed MIND ZIPs; public BERT/GloVe | `python run.py prepare --device cuda` (or `--skip-frozen`) | `preparation.json`, records/mappings/tokens/negative groups; optional frozen vectors | 126,695 train / 30,270 validation exposures; same-positive/label-zero negative policy |
| Full-BERT ranking quality | Prepared training inputs; CUDA | README 5: bundle -> startup -> encode -> evaluate | Local checkpoints/epoch predictions; `outputs/fullbert-evaluation/summary.json` | AUC/MRR/nDCG5/nDCG10: 0.677487/0.317101/0.345460/0.404907; report new run's actual metrics |
| Frozen Dynamic K | Prepared frozen CLS and groups | README 6: `replay frozen/formal_train --execute --allow-long-run` | `assets/frozen/summary.json` | Three-seed nDCG10: fixed32 about 0.302776; adaptive about 0.297241; compare the complete fixed/adaptive matrix |
| Structural allocation / reconstruction | Frozen features and groups | README 7: structural prepare -> train -> analyze | `assets/structural/analysis.json`, `comparison_matrix.csv` | Fixed/adaptive/shuffled controls; separate architecture and allocation effects |
| Multi-interest and ranking-signal findings | Local Full-BERT initial/epoch states, predictions and trained vectors | README 8: error audit + signal/trajectory/coverage sequence | `assets/signal/{logit_summary,trajectory_summary,coverage_summary,coverage_shared_summary}.json` | Redundancy and shared/head-specific contributions; paired scoring contrasts |
| Independently trained simplified model | Prepared inputs; its own training; Full-BERT signal coverage for comparison | README 9 | `assets/simplification/main_results.json` | Simplified nDCG10 about 0.391157 versus original category intervention about 0.403934 |
| Fixed-checkpoint simplification | Local Full-BERT selected state and trained cache | `python run.py compare --device cuda --out outputs/scoring-comparison` | `summary.json`, `scores.npz`, `metrics.npz` | nDCG10 full/category/shared about 0.404907/0.403934/0.404850 |
| Cached and pipeline efficiency | Trained cache; full signal coverage; idle CUDA | README 11: benchmark sequence then two-sweep workload grid | `assets/inference_benchmark/benchmark_summary.json`; `assets/final_study/grid_summary.json` | Same methodology and ranking comparison; timings depend on hardware and load |
| Empty-history population fallback | Signal protocol, training-user references and coverage scores | README 12 | `assets/shrinkage/main_summary.json` | Empty-only nDCG10 about 0.406622 vs 0.404907; broad blending can harm longer histories; exploratory |
| Training convergence | Local Full-BERT logs/epoch validation | `python run.py convergence --out outputs/convergence` | Summary, CSV and curves | Completed updates and loss/validation trends; no new training |
| Bounded continuation | Final resumable Full-BERT checkpoint, optimizer/RNG; prepared inputs | README 13.2: continuation prepare -> run -> analyze | `assets/continuation/analysis_summary.json`, `metrics.csv`, curves | Original 500-update final nDCG10 about 0.403303; no observed gain; new result need not match exactly |

## Interpretation

A successful `verify` reads the recorded reference results; it says nothing about whether the current machine has MIND or trained a model. `smoke` uses synthetic tensors. Preparation, training, checkpoint encoding, and analysis generate new artifacts in distinct stages.

A practical reproduction compares configurations, task/split, full exposures, and qualitative/metric differences, rather than exact checkpoint bytes or timings. Exact equality is still useful inside a fixed-checkpoint equation check; it is not imposed across independent training runs. Changing the selected epoch in a new run is legitimate; analysis must use that epoch's checkpoint and predictions.
