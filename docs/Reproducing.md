# Reproduction guide

## Verified here
`python run.py verify` recomputes report metrics from the included per-impression metric arrays. `python run.py compare --device cpu --limit 8` was executed on8 actual internal-validation impressions with the matching existing best checkpoint and Full-BERT vector cache. Four methods had identical per-impression metrics to saved predictions; score differences were at most0.000042 across CPU/CUDA arithmetic. This is a smoke/equivalence check, not a fresh benchmark or complete training reproduction.

All source files are compiled without creating bytecode caches. Historical sources are compared structurally after normalizing path literals; the only additional runtime adjustment is two matching-index tensors using the input device rather than literal CUDA. This preserves CUDA execution and permits CPU verification. The original statistical formulas and model math are retained.

## Restore assets
Use [the asset instructions](../checkpoints/README.md). Keep core code and large assets separate. Optional environment variables are `MINER_ASSET_ROOT`, `MINER_OUTPUT_ROOT`, and read-only inference `MINER_ASSET_OVERRIDES`. `python run.py assets list --id <alias>` gives exact identities. A full restore can be several GiB; restore only the required chain.

## Fresh full-BERT training (not run here)
```powershell
python run.py prepare
python run.py training-bundle --model fullbert --out outputs/fullbert_bundle
# User action only, after reviewing configuration/resource checks:
powershell -ExecutionPolicy Bypass -File outputs/fullbert_bundle/Start-Training.ps1 -Python python
# Resume a checkpoint made by THAT SAME bundle:
powershell -ExecutionPolicy Bypass -File outputs/fullbert_bundle/Start-Training.ps1 -Python python -Resume
```
The bundle copies the completed engine/recovery/worker, creates new data/code fingerprints and retains LR2e-5,5epochs, effective128=32x4, regularizer0.8, warmup10%, Adam and BF16/FP32 behavior. A new run directory is mandatory. The historical Windows worker deliberately requires torch2.5.1+cu121, AC power and resource checks; other platforms require separate engineering validation. The11-hour budget is the actual completed local workflow, not the older6-hour preflight estimate. Model training never starts during bundle preparation.

For independent simplified training use `--model simplified`. Its own learned BERT and category-pooling head are retained; it is not a K=1 weighted MINER or an inference intervention. Checkpoints produced by a portable bundle may resume with that exact bundle. Original completed checkpoints remain loadable for inference, but their strict source/environment resume checks are NOT bypassed after path changes.

## Historical replay
`python run.py replay <entry-id>` prints a plan. Entry IDs are in [entrypoints.json](../experiments/entrypoints.json). To explicitly execute an analysis use `--execute`; original matrix training/preparation also requires `--allow-long-run`. Scripts execute in isolated processes so the full and simplified modules named `miner` cannot collide. Direct helper modules are marked import-only.

The experiment pages give stage order. The default asset directories are newly restored working directories; replay refuses original-location overrides. Do not restore completed OUTPUT files into a fresh stage's output directory: archived scripts intentionally refuse overwrite. Keep the archived `results/` tree read-only, generate fresh protocol/output files with the original freeze/init stages, and supply existing inputs through the restored aliases. Runtime output overrides supported by the archived helpers are `MINER_SIGNAL_OUT`, `MINER_SHRINK_OUT`, `MINER_SIMPLE_ANALYSIS_OUT`, `MINER_INFERENCE_BENCH_OUT`, `MINER_FINAL_STUDY_OUT`, `STRUCTURAL_ROOT`, and `MINER_FORMAL_ROOT` (some legacy scripts use the default alias directly; keep the entire alias in a NEW working root for those stages).

Paths embedded inside historical JSON fingerprint records describe the original machine. Do not hand-edit hashes to make a forensic audit pass. Run fresh freeze/init stages for new inference analyses. For strict retrospective source audits, restore `fullbert_sources` / `simplified_sources` unmodified snapshots as listed in the asset manifest. Fingerprint helpers resolve old metadata paths through that manifest; the two forensic source-byte checks read these original snapshots. `docs/source_provenance.json` separately verifies the adapted executable code. A path-adapted file correctly has a different byte hash; no old hash or checkpoint is rewritten. Forensic source/environment checks on historical binaries are not a portable training-resume interface.

## Stage order
| Experiment | Required order and input |
|---|---|
| Frozen Dynamic K | `run.py prepare`; replay `frozen/formal_train` (original pilot/matrix, explicitly long); `run.py verify` checks archived internal results. Full original training schedule is preserved to retain selection dependencies. |
| Structural allocation | `structural/prepare_structural`, `structural/train_structural`, `structural/analyze_structural`; restored frozen inputs. |
| Attribution | `analysis/freeze_signal_protocol`, `analysis/run_signal_ab`, `analysis/summarize_signal`, then coverage/shared/extra statistics; trained news vectors and original predictions required. |
| Simplified analysis | `analysis/simple_analysis_audit`, `analysis/simple_analysis_inference`, `analysis/simple_analysis_statistics`; both trained models required. Original-source byte checks remain a retrospective audit requirement. |
| Fixed-checkpoint interventions | `run.py compare`; or archived signal full/shared coverage. Never substitute frozen CLS for Full-BERT vectors. |
| Efficiency | `analysis/inference_bench_quality`, `analysis/inference_bench_batch_probe`, `analysis/inference_bench_timing`, `analysis/inference_bench_warm_extension`, `analysis/inference_bench_report`; CUDA required. |
| Final workload grid | `analysis/final_study init`, `quality`, `bench`, `verify`, then `analysis/study_synthesis`; use replay arguments as `python run.py replay analysis/final_study --execute init`. Run bench twice: set `$env:MINER_STUDY_SWEEP="1"` for the first, then `"2"` for the complete reverse-order sweep before synthesis. Both historical sweeps are retained in results. |
| Empty fallback | `analysis/freeze_shrink_protocol`, `analysis/evaluate_shrink_grid`, `analysis/shrink_statistics`, `analysis/shrink_baselines_minority`; signal population500 and reference protocol required. |

## Figures and scope
`python run.py figures` rebuilds9 SVGs into `figures/generated/`; optional PNG: `npm install --prefix figures`, then `node figures/render.cjs figures/generated`. Published PNG/SVG files are included. The generator preserves the original figure calculations and four-method revision. The old broad frozen-report generator is excluded because it also required unrelated official-dev analyses; its training/evaluation source and reported internal metric evidence are preserved. The archived shared DOCX is an exact copy, with its original owner-local audit hyperlinks; portable copies of both audit reports are in this folder.

Paper and community results are external references with different protocols. No numerical equivalence to the MINER paper is claimed. No long training, new CUDA timing, new official-dev evaluation, or new architecture experiment was performed for this package. The original empty CUDA profiler traces and exploratory same-validation selection limitations are retained.

Frozen/structural metrics preserve their expected-tie handling; Full-BERT metrics preserve the original NumPy-argsort tie handling. All aggregate metrics are macro averages over full impressions. These historical protocols are distinct and have not been silently harmonized.
