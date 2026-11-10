# Running the Experiments

## Data

[Data preparation](../data/README.md) specifies the MIND-small ZIP files, pinned BERT revision and temporal split. `python run.py prepare` constructs the data and token arrays and performs frozen BERT encoding on CUDA.

`MINER_ASSET_ROOT` selects the input directory. `MINER_OUTPUT_ROOT` selects outputs for the main evaluation tools. Read-only inference also accepts `MINER_ASSET_OVERRIDES`, a JSON alias-to-directory map. Training and analysis replay require a writable asset directory rather than this override.

## Training

```powershell
python run.py training-bundle --model fullbert --out outputs/fullbert
powershell -ExecutionPolicy Bypass -File outputs/fullbert/Start-Training.ps1 -Python python
powershell -ExecutionPolicy Bypass -File outputs/fullbert/Start-Training.ps1 -Python python -Resume
```

Use `--model simplified` and a separate output directory for independent category-pooling training. The setup command writes the configuration and startup script without starting the worker. `--plan` lists its inputs without creating files.

The worker uses Windows, Torch 2.5.1+cu121 and BF16-capable CUDA. It checks AC power, available GPU/RAM/disk space and checkpoint integrity. [Training policy](../configs/training_policy.json) sets the wall-clock budget. New runs require a new output directory. Resume checks stored source, configuration and environment fingerprints; model-weight loading for inference does not resume optimizer or sampling state.

## Analysis Stages

Use `python run.py replay <entry> --execute [arguments]`. The executable paths are listed in [entrypoints.json](../experiments/entrypoints.json).

| Experiment | Stage order |
|---|---|
| Frozen Dynamic K | `frozen/formal_train` (pilot and configured matrix); `run.py verify` reads saved internal results |
| Structural allocation | `structural/prepare_structural`, `structural/train_structural`, `structural/analyze_structural` |
| Ranking signals | `analysis/freeze_signal_protocol`, `analysis/run_signal_ab`, `analysis/summarize_signal`; then coverage/shared/statistics stages |
| Independent pooling | `analysis/simple_analysis_audit`, `analysis/simple_analysis_inference`, `analysis/simple_analysis_statistics` |
| Four scoring methods | `run.py compare`; full population calculations use `analysis/signal_full_coverage` and `analysis/signal_coverage_shared` |
| Efficiency | `analysis/inference_bench_quality`, `analysis/inference_bench_batch_probe`, `analysis/inference_bench_timing`, `analysis/inference_bench_warm_extension`, `analysis/inference_bench_report` |
| Workload grid | `analysis/final_study init`, `quality`, two `bench` sweeps, `verify`; then `analysis/study_synthesis` |
| Population fallback | `analysis/freeze_shrink_protocol`, `analysis/evaluate_shrink_grid`, `analysis/shrink_statistics`, `analysis/shrink_baselines_minority` |

Frozen and structural training also require `--allow-long-run`. Their modules initialize CUDA and load training arrays when executed. GPU timing requires an otherwise idle GPU.

The workload grid uses `MINER_STUDY_SWEEP=1`, then `2` for a complete reverse-order sweep. Both sweeps are included in the stored summaries.

Analysis output settings are `MINER_SIGNAL_OUT`, `MINER_SHRINK_OUT`, `MINER_SIMPLE_ANALYSIS_OUT`, `MINER_INFERENCE_BENCH_OUT`, `MINER_FINAL_STUDY_OUT`, `STRUCTURAL_ROOT` and `MINER_FORMAL_ROOT`. Some diagnostic stages use the default asset alias directly. Start freeze/init stages in a fresh output directory; completed protocols and results are not overwritten. Original source snapshots referenced by checkpoint byte hashes are external assets.

## Evaluation

Internal validation contains 30,270 complete exposures dated 2019-11-14. Training uses 2019-11-09 through 13; follow-up analyses do not use official dev labels.

Metrics are macro averages over exposures: AUC, mean reciprocal rank over clicked candidates, nDCG@5 and nDCG@10. Full-BERT evaluation uses NumPy argsort tie handling. Frozen/structural evaluation uses expected random ordering within ties. A failed or undefined exposure metric is not silently dropped by the Full-BERT evaluator.

The empty-history fallback uses population scores from 500 training-reference users only when history length is zero. Its internal-validation selection and intervals are exploratory. Cached-ranking timing excludes BERT; cold-pipeline totals combine a measured shared encoder prefix with the alternative ranking branches. CUDA kernel traces are empty in the stored grid profiles, so kernel-level attribution is unavailable.
