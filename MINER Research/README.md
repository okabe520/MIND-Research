# MINER Research

MIND-small news recommendation experiments: Full-BERT MINER, frozen-BERT Dynamic K, structural allocation, ranking-signal analysis, independent category pooling, inference efficiency, and empty-history fallback. The experiments examine what multiple interests contribute and what can be simplified at inference.

The [MINER paper](https://aclanthology.org/2022.findings-acl.29/) reports **43.90% nDCG@10** for weighted MINER on MIND-small. Our independent Full-BERT reproduction obtained **40.4907%** on the November 14 internal validation split. The dated external matrix records the November 15 scores for single-head, full 32-head and shared-query models. The paper and independent run have distinct protocols and differed in undisclosed implementation choices.

[Core matrix evidence](experiments/10_core_matrix/README.md) · [Verified baseline implementations](baseline/README.md) · [Repository overview](../README.md)

## 1. Requirements and reading order

**Supported training environment:** Windows, Python 3.11, PyTorch 2.5.1+cu121, NVIDIA CUDA with BF16 support, 6GB VRAM, approximately 16GB RAM. Connect AC power; leave at least 3.5GB GPU memory and 3GB RAM available before training. Allow **80GB free before each training job**, preferably 150-200GB for both models and analyses. Raw data/public resources need about 1.4GB; checkpoints dominate storage.

CPU-only setup supports checks, preparation, and cached evaluation. Full-BERT/simplified training and the analysis/benchmark sequences below require CUDA. Recorded laptop times: Full-BERT **7.86h**, simplified **8.05h**. Other matrices run multiple smaller GPU jobs; durations vary.

Run commands **from the MINER Research directory**, one at a time. Proceed only when the command returns without an error. Keep the same asset directory throughout. `results/` contains historical references; new outputs go into `assets/` or `outputs/`.

```text
Original ZIPs -> prepare -> training-bundle -> training -> encode-news -> evaluation/analysis
                    |-> frozen Dynamic K
                    |-> frozen K=32 checkpoint -> structural allocation
```

Follow sections 2-5 first. Frozen/structural studies are independent of Full-BERT training. Later sections state their additional prerequisites. No exact decimal or wall-clock match is required; preserve the task, split, candidate sets, and comparisons.

## 2. Clone and install

PowerShell commands from the parent directory of your clone.

```powershell
git clone https://github.com/okabe520/MIND-Research.git
Set-Location "MIND-Research/MINER Research"
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
$env:MINER_ASSET_ROOT = "$PWD\assets"
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:CUDA_CACHE_PATH = "$PWD\.cache\cuda"
$env:MPLCONFIGDIR = "$PWD\.cache\matplotlib"
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force "$PWD\.cache\temp" | Out-Null
$env:TEMP = "$PWD\.cache\temp"
$env:TMP = $env:TEMP
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -c "import sys,torch; print(sys.version); print(torch.__version__); print('CUDA:',torch.cuda.is_available()); print('BF16:',torch.cuda.is_bf16_supported())"
```

Expect Python 3.11, `2.5.1+cu121`, CUDA `True`, BF16 `True`. A compatible NVIDIA driver is required; the wheel supplies its CUDA runtime. [Official Torch installation reference](https://pytorch.org/get-started/previous-versions/).

For CPU-only work, replace the Torch installation line with `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`. To replace an already-installed CPU build with CUDA, add `--force-reinstall` to the CUDA command.

```powershell
python run.py doctor
python run.py verify
python run.py smoke
```

`doctor` reports readiness. `verify` checks committed result records; `smoke` checks synthetic tensors. **Both can succeed without MIND: neither prepares data nor reproduces training.** In a new terminal, return here, activate `.venv`, and reapply the environment variables above.

## 3. Obtain the original data

At the [official MIND page](https://msnews.github.io/), accept its research license and download **MIND-small Training Set** and **MIND-small Validation Set**. Do not choose MIND-large. Keep both ZIPs compressed.

`assets/` is ignored by Git, so it is absent after cloning. Create this raw-data folder and place the downloads there; preparation creates the other folders:

```powershell
New-Item -ItemType Directory -Force "$env:MINER_ASSET_ROOT\frozen\raw" | Out-Null
```

```text
assets/frozen/raw/MINDsmall_train.zip
assets/frozen/raw/MINDsmall_dev.zip
```

To use another location, set `$env:MINER_ASSET_ROOT = (Join-Path $PWD 'miner-assets')` before this step and use that setting in every later terminal. It replaces `assets`, not `assets/frozen`. Do not set `MINER_ASSET_OVERRIDES` for fresh reproduction.

These two ZIPs are the only project data downloaded manually. BERT/GloVe and all intermediate files are downloaded/generated by the next step; no developer-supplied cache is required.

## 4. Prepare the inputs before creating a training bundle

```powershell
python run.py prepare --device cuda
python run.py prepare --check
```

Preparation automatically downloads pinned BERT/tokenizer and Stanford GloVe 6B, then produces:

| Under the asset root | Contents |
|---|---|
| `frozen/full_data.json` | News/category mappings and temporal exposure records |
| `frozen/news_category.npy`, `category_glove.npy` | Category IDs/vectors |
| `frozen/groups_epoch0.npy` through `groups_epoch4.npy` | Seeded same-exposure positive/negative training groups |
| `fullbert_inputs/title_ids.npy`, `title_masks.npy` | BERT tokens/masks; zero PAD row |
| `frozen/bert_cls.npy`, `encoding.json` | Frozen pretrained news vectors |
| `preparation.json` | Data-preparation settings |

Completion prints `PREPARED`. The split has 126,695 training exposures (November 9-13) and 30,270 internal-validation exposures (November 14). Dev supplies news metadata, not follow-up behavior labels. Histories keep the latest 50 clicks; clicked candidates are never sampled as negatives.

CPU options: `python run.py prepare --skip-frozen` generates every Full-BERT training input without frozen vectors; check it with `prepare --check --skip-frozen`. `python run.py prepare --device cpu --encoding-batch 32` also encodes frozen vectors, more slowly. Add them later with the CUDA preparation command if needed.

If interrupted, repeat the same command: complete stages are reused and incomplete downloads/encoding are restarted. If a file is reported corrupt/incompatible, use a new asset directory or move that incomplete file explicitly. **Do not run `training-bundle` before this preparation succeeds.**

## 5. Full-BERT training and evaluation

Prerequisite: section 4's tokens, groups, BERT and category vectors. Frozen CLS vectors are not needed for this training.

```powershell
python run.py training-bundle --model fullbert --out outputs/fullbert
powershell -ExecutionPolicy Bypass -File outputs/fullbert/Start-Training.ps1 -Python "$PWD\.venv\Scripts\python.exe"
```

The first command creates code/configuration and a startup script; it does not train. The second starts five epochs with all BERT layers trainable, effective batch 128/microbatch 32, K=32, seed 20261024. Use a new bundle directory for each new run.

The training terminal may remain quiet: output is written to files. In another PowerShell window, from the repository directory:

```powershell
Get-Content outputs/fullbert/runs/new-run/status.json
Get-Content outputs/fullbert/runs/new-run/console.log -Tail 15
```

Wait for `state: completed` and `step: 7405`. A returned prompt alone does not establish completion; a resource/budget stop is described in `status.json`. The default budget is 11h (`configs/training_policy.json`).

To stop safely, run `New-Item -ItemType File -Force outputs/fullbert/runs/new-run/stop.request`. To resume after a stop/interruption:

```powershell
Remove-Item outputs/fullbert/runs/new-run/stop.request -ErrorAction SilentlyContinue
powershell -ExecutionPolicy Bypass -File outputs/fullbert/Start-Training.ps1 -Python "$PWD\.venv\Scripts\python.exe" -Resume
```

Keep the bundle, inputs, and configuration unchanged. After completion:

```powershell
python run.py encode-news --model fullbert --run-dir outputs/fullbert/runs/new-run --device cuda
python run.py evaluate --device cuda --out outputs/fullbert-evaluation
```

`best.json` chooses the best internal-validation nDCG@10 epoch. `encode-news` registers the local run in `assets/run_paths.json` and generates `assets/audit/best_news_vectors.npy`. **Trained vectors and frozen CLS vectors are different inputs.** Evaluation writes `summary.json`, `scores.npz`, and `metrics.npz`. For a quick cached check, use `evaluate --device cpu --limit 8`; omit the limit for complete validation.

Reference AUC/MRR/nDCG@5/nDCG@10: **0.677487 / 0.317101 / 0.345460 / 0.404907**. Independent training can differ. Keep the selected model and a final resumable checkpoint for evaluation and the optional Step 15.

## 6. Frozen-BERT Dynamic K

Prerequisite: section 4 **including frozen CLS vectors**; Full-BERT training is not required. This CUDA matrix runs fixed/adaptive K, regularizer controls and three seeds, with an internal learning-rate pilot.

```powershell
python run.py replay frozen/formal_train --execute --allow-long-run
python run.py replay frozen/formal_verify --execute
```

Results: `assets/frozen/summary.json`, `configuration.json`, and `runs/`. Compare with `results/02_dynamic_k/`: three-seed nDCG@10 was about **0.302776 for fixed32** and **0.297241 for Dynamic K**. Examine the whole fixed/adaptive matrix; these frozen-encoder results are not Full-BERT results.

## 7. Structural allocation and random reconstruction

Prerequisite: section 4's frozen CLS vectors and training groups, plus the Frozen-BERT K=32 model (seed 20261023) produced by section 6. Complete section 6 before running structural preparation; it uses that model to determine interest allocation. This is another multi-run CUDA experiment.

```powershell
python run.py replay structural/prepare_structural --execute --allow-long-run
python run.py replay structural/train_structural --execute --allow-long-run
python run.py replay structural/analyze_structural --execute
```

Results: `assets/structural/{allocation_record.json,analysis.json,comparison_matrix.csv}` and run outputs. Compare original/reconstruction architectures and fixed/adaptive/shuffled allocation separately, using `results/02_dynamic_k/structural/` as reference. This is a spectral/random-reconstruction study, not a faithful AirRec reproduction.

## 8. Final-model interest and ranking-signal analysis

Prerequisite: completed Full-BERT run, its selected checkpoint and predictions, and section 5's trained-vector cache. Initial and intermediate-epoch checkpoints are not required for this final-model analysis. Inference stages use CUDA; statistics use CPU.

```powershell
python run.py replay analysis/miner_post_inference --execute
python run.py replay analysis/freeze_signal_protocol --execute
python run.py replay analysis/run_signal_ab --execute
python run.py replay analysis/summarize_signal --execute
python run.py replay analysis/signal_shared_followup --execute
python run.py replay analysis/signal_full_coverage --execute
python run.py replay analysis/signal_coverage_shared --execute
```

The inference stage reuses section 5's trained-vector cache. Checkpoint-vector checks go to `assets/audit/`. Final-model signal results are `assets/signal/{ranking_summary.json,logit_summary.json,coverage_summary.json,coverage_shared_summary.json}` plus score arrays. Compare with `results/03_head_analysis/`: examine interest redundancy, shared content versus head-specific effects, and paired score interventions.

## 9. Independently trained simplified model

The training itself needs only section 4. The comparison needs the completed Full-BERT and section 8's signal outputs. This is a separate five-epoch CUDA job, not inference-only pooling.

```powershell
python run.py training-bundle --model simplified --out outputs/category
powershell -ExecutionPolicy Bypass -File outputs/category/Start-Training.ps1 -Python "$PWD\.venv\Scripts\python.exe"
python run.py encode-news --model simplified --run-dir outputs/category/runs/new-run --register-only
python run.py replay analysis/simple_analysis_audit --execute
python run.py replay analysis/simple_analysis_inference --execute
python run.py replay analysis/simple_analysis_statistics --execute
```

Wait for training completion before registration/analysis. The inference analysis automatically generates or reuses `assets/simplification/simplified_news_vectors.npy` through `encode-news`. Progress, safe stop and resume work as in section 5, using `outputs/category`. Results: `assets/simplification/{main_results.json,representation_geometry.json,attention_summary.json,epoch_comparison.json}`. Reference simplified nDCG@10 **0.391157**, versus **0.403934** for category-only scoring of the original Full-BERT. Independent simple-model training and post-training simplification are different comparisons.

## 10. Fixed-checkpoint scoring

Prerequisite: section 5's selected Full-BERT and trained vectors. No independently trained simplified model is required.

```powershell
python run.py compare --device cuda --out outputs/scoring-comparison
```

This computes full/category/uniform/shared scoring on identical exposures. Shared attention averages the 32 context codes once into a frozen 200-dimensional `shared_code`, then computes one history-logit vector per exposure; category bias and scoring are unchanged. Use `--methods shared,shared_reference` with `evaluate` to compare against the original mean-of-logits calculation (FP32 rounding may affect near ties). Outputs: `summary.json`, `scores.npz`, `metrics.npz`. For a quick CPU check add `--device cpu --limit 8` instead. Reference nDCG@10: **full 0.404907, category 0.403934, shared 0.404850**. Near-preserved quality here concerns one fixed checkpoint.

## 11. Inference efficiency and workload grid

Prerequisites: Full-BERT vectors and section 8's coverage outputs. Use an idle CUDA GPU; close GPU-heavy applications. These are inference benchmarks, not training jobs.

```powershell
python run.py replay analysis/inference_bench_quality --execute
python run.py replay analysis/inference_bench_batch_probe --execute
python run.py replay analysis/inference_bench_timing --execute
python run.py replay analysis/inference_bench_warm_extension --execute
python run.py replay analysis/inference_bench_report --execute
python run.py replay analysis/final_study --execute init
python run.py replay analysis/final_study --execute quality
$env:MINER_STUDY_SWEEP = '1'
python run.py replay analysis/final_study --execute bench
$env:MINER_STUDY_SWEEP = '2'
python run.py replay analysis/final_study --execute bench
python run.py replay analysis/final_study --execute verify
python run.py replay analysis/study_synthesis --execute
Remove-Item Env:MINER_STUDY_SWEEP -ErrorAction SilentlyContinue
```

Results: `assets/inference_benchmark/benchmark_summary.json` and `assets/final_study/{quality_subgroups.json,grid_summary.json,mechanism_and_routing.json}`. The grid covers H=5/20/50, C=5/20/100, B=1/16/64 with two sweeps. Compare cached-ranking versus shared-BERT-prefix pipeline costs; do not require identical timings or claim independently encoded pipeline trials. References: `results/06_efficiency/`.

## 12. Empty-history fallback

Prerequisite: section 8's protocol, training-user reference pool and coverage scores. Uses inference/CPU statistics, with no retraining.

```powershell
python run.py replay analysis/freeze_shrink_protocol --execute
python run.py replay analysis/evaluate_shrink_grid --execute
python run.py replay analysis/shrink_statistics --execute
python run.py replay analysis/shrink_baselines_minority --execute
```

Results: `assets/shrinkage/{selection.json,main_summary.json,normalization_comparison.json,empty_baselines.json,minority_interest.json}`. Reference empty-only fallback nDCG@10 **0.406622** versus **0.404907**, affecting 772 empty histories. Broad blending can hurt longer histories. Selection/evaluation on the same internal validation is exploratory.

## 13. Compare with the report

Use `results/01_fullbert/` through `results/07_empty_history/` as original references, keeping new outputs in the locations above. Compare the same data split, full candidate sets, scoring methods, and timing scope. Figure 4 uses final-model `logit_summary.json`; Figures 5 and 8 use model/scoring comparisons; Figures 6-7 use workload and pipeline timing summaries. Original-paper/community scores are cited references, not extra models to train. These commands regenerate the underlying numerical data; recreating the exact document artwork is separate.

## 14. Completion and troubleshooting

| Complete | Newly generated result |
|---|---|
| [ ] Data preparation | `assets/preparation.json`; all arrays in section 4 |
| [ ] Full-BERT | `outputs/fullbert-evaluation/summary.json` |
| [ ] Dynamic K / structural allocation | `assets/frozen/summary.json`; `assets/structural/analysis.json` |
| [ ] Head/signal analysis | `assets/signal/logit_summary.json`, `coverage_shared_summary.json` |
| [ ] Independent simplified model | `assets/simplification/main_results.json` |
| [ ] Fixed scoring / efficiency | `outputs/scoring-comparison/summary.json`; `assets/final_study/grid_summary.json` |
| [ ] Empty fallback | `assets/shrinkage/main_summary.json` |

Use full original candidate sets and impression-macro AUC, all-positive MRR, nDCG@5/@10. The original Full-BERT argsort and frozen/structural tie-expectation conventions are retained. Report actual metrics and broad comparisons rather than demanding identical decimals or timings.

- **Missing input / `CalledProcessError`:** read the error above the stage summary, run `python run.py doctor`, and return to the missing prerequisite. `verify`/`smoke` cannot replace preparation.
- **Wrong data path:** check the asset-root variable and the exact two compressed ZIP names under `frozen/raw`.
- **CUDA/resource failure:** use the CUDA Torch build; free GPU/RAM/disk or reconnect AC, then resume. Scripts do not close other applications.
- **Existing bundle/protocol:** resume completed prerequisites, or choose a fresh asset root and new bundle directories for another complete run. Freeze/init commands refuse overwrites.
- **Different checkpoint/cache:** use a fresh analysis directory and regenerate trained vectors; do not substitute frozen CLS or another model's cache.

The complete operational path is above. [Asset Dependencies](docs/Asset_Dependencies.md) lists producers/consumers; [Reproduction Matrix](docs/Reproduction_Matrix.md) maps experiments to commands, outputs, and reference results. [Code Provenance](docs/Code_Provenance.md) records implementation sources.

## 15. Training Convergence Check: 500-Step Continuation

This supplementary diagnostic is optional and is not needed for any preceding experiment. The original five-epoch loss had not clearly plateaued, motivating a check of whether a limited extension would materially change validation quality. Inspect the existing curves, then continue from the **final five-epoch checkpoint at update 7,405**, with its Adam and RNG state—not an earlier best-validation checkpoint.

Prerequisite: the completed, registered Full-BERT run from Step 5, its final resumable checkpoint and epoch-5 predictions, and the prepared inputs. Outputs go to a separate `assets/continuation/` directory; the baseline remains unchanged.

```powershell
python run.py convergence --out outputs/convergence
python run.py replay continuation/prepare --execute --allow-long-run
python run.py replay continuation/continue_run --execute --allow-long-run
python run.py replay continuation/analyze --execute
```

The existing experiment uses at most 500 additional updates, evaluates at 0/250/500, warms up 50 updates to 2e-6 then decays to 1e-6, and has a midpoint degradation stop and a one-hour machine budget. Use an idle CUDA GPU. It is not a required sixth epoch; reruns need a fresh continuation directory, and an interrupted continuation does not automatically restart.

New results: `assets/continuation/{execution_summary.json,analysis_summary.json,metrics.csv}` plus curves/checkpoints. Original references: `results/08_continuation/`. The recorded final nDCG@10 was about **0.403303**, versus **0.404907** before continuation: this particular extension did not improve validation quality. It does not establish that five epochs universally suffice or that further training cannot help. Compare the new run's own before/after values; exact numerical agreement is unnecessary.

## Final Held-Out Test — November 15

November 15 (MIND-small Dev) is separate from November 9–13 training and November 14 checkpoint selection. Its labels were previously evaluated in early Frozen-BERT experiments on October 24, 2026. This is an **external temporal evaluation, not an untouched blind test**.

Prerequisites: section 4's prepared data, the completed and registered Full-BERT run from section 5, the independent simplified run from section 9, and section 10's complete internal-validation scoring comparison (no `--limit`). Run these commands in order on an idle CUDA GPU:

```powershell
python run.py external-test --stage validation --validation-dir outputs/scoring-comparison
python run.py external-test --stage freeze --validation-json outputs/external_temporal_20191115/internal_validation.json
python run.py external-test --stage check
python run.py external-test --stage evaluate
```

The four fixed configurations are Full-BERT weighted MINER, independently trained category pooling, and Full-BERT with category pooling or shared-content scoring. The first command generates `internal_validation.json` automatically from section 10 and the selected simplified model's saved internal-validation predictions. The remaining commands fix the selected models, inputs, scoring rules, and validation metrics, check mappings and unlabeled inference, then encode news with each checkpoint's trained BERT and evaluates every original candidate. These stages perform no training or tuning.

Reference metrics: [recorded external temporal results](results/09_external_temporal/README.md); [interpretation and paired comparisons](docs/External_Temporal_Evaluation.md). Local `outputs/external_temporal_20191115/` contains `protocol.json`, `check.json`, candidate scores/labels/IDs/offsets (`scores.npz`), per-impression `metrics.npz`, `comparison.csv` including external-minus-validation deltas, and `summary.json` with paired user-cluster intervals. Existing results are preserved; completed evaluations refuse overwrites. `--out` selects another output directory for an independent reproduction.

These commands use the two registered local models and their own validation results; no manual JSON editing is needed. Model identity checks prevent mixing another run's validation with the selected models. Do not select checkpoints or tune scoring on November 15.
