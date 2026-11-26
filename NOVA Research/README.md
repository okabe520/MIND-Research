# NOVA Research

**NOVA** stands for **Neural-Observational Value Augmentation**. NOVA adds a separately fitted GBDT Exposure score to the candidate score of frozen UniTRec Epoch 2.

For each impression, NOVA calculates $S_i=Z(U_i)+0.20Z(G_i)$ using population standard deviations floored at $10^{-6}$. $U_i$ is the sum of the UniTRec generative and discriminative branches. $G_i$ is the raw tree decision score. Exact fusion ties retain the original candidate order.

| Method | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec Epoch 2 | 69.219935 | 33.987990 | 37.976605 | 43.939407 |
| NOVA reference fit | 69.627842 | 34.490010 | 38.532462 | 44.424910 |
| NOVA 12-fit mean | 69.626499 | 34.483570 | 38.520233 | 44.423043 |

All scores are percentages across the 73,152 official Dev impressions. The reference gain is 0.485503 pp nDCG@10 (95% paired user-cluster CI [0.4168, 0.5543]). The sample SD of the 12-fit mean's individual scores is 0.004854 pp. The 0.20 coefficient was fixed using the November 14 internal holdout. Official Dev informed preliminary method discovery. [Validation evidence](experiments/validation/REPEATED_RUNS.csv) · [Mechanistic analysis](docs/Mechanistic_Analysis.md) · [Verified benchmark](experiments/benchmark/VERIFIED_BENCHMARK_REPORT.md)

## 1. Environment and data

Use Python 3.11. Create a virtual environment in a user-writable location and install `requirements.txt`. The cached-score replay and GBDT use CPU, with about 3 GiB free RAM recommended. Neural preparation and scoring require `requirements-neural.txt` and PyTorch 2.5.1. Neural scoring defaults to NVIDIA CUDA. Add `--device cpu --limit 8` for a short checkpoint and prediction smoke test on a CPU. Training requires CUDA.

From this directory in PowerShell:

```powershell
python -m pip install -r requirements.txt
$project = (Get-Location).Path
$work = Join-Path $project 'work'
$mind = Join-Path $work 'mind'
New-Item -ItemType Directory -Force $mind | Out-Null
```

Download **MIND-small Training Set** and **MIND-small Validation Set** from [Microsoft MIND](https://msnews.github.io/) under the dataset terms. Store the unchanged `MINDsmall_train.zip` and `MINDsmall_dev.zip` in `$mind`. Both need original `behaviors.tsv` and `news.tsv` members. Shell examples below use absolute locations to keep the steps independent of subsequent directory changes. On a POSIX shell, replace the PowerShell assignments with shell variables and quote each path.

## 2. Replay NOVA with archived frozen scores

```powershell
python "$project/scripts/nova.py" evaluate --mind-dir "$mind" --output "$work/reference"
```

This rebuilds the four GBDT inputs from MIND-small, uses the released reference GBDT, and verifies that the frozen neural score cache matches the complete official Dev archive before reranking. It writes `metrics.json` and `predictions.txt` under the requested output folder. It should recover **44.424910% nDCG@10**. A cache identity error means the Dev archive was replaced or reordered. Use the Microsoft distribution.

To regenerate the tree weights:

```powershell
python "$project/scripts/nova.py" fit-gbdt --mind-dir "$mind" --output "$work/refitted_gbdt.joblib"
python "$project/scripts/nova.py" evaluate --mind-dir "$mind" --tree "$work/refitted_gbdt.joblib" --output "$work/refitted"
```

The tree uses binary log loss, 60 boosting iterations, maximum 15 leaves, minimum 100 samples per leaf, learning rate 0.1, L2 penalty 1 and seed 20261120. It uses smoothed historical CTR (prior mass 20), prior article exposures, and fractions of user history matching the candidate's category and parent-scoped subcategory. November 9 seeds prior statistics, November 10–13 contribute supervised rows, and all item counts are frozen after November 13. Training uses the most recent 50 supplied history clicks. Reference evaluation uses the full supplied history.

## 3. Regenerate UniTRec scores or train UniTRec

Install CUDA PyTorch and the separate neural dependencies. Download BART without installing a second Transformers package in this environment. The checked-in upstream snapshot already contains the author’s modified Transformers modules.

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$project/requirements-neural.txt"
$bart = Join-Path $work 'bart'
$neural = Join-Path $work 'unitrec'
$cache = Join-Path $work 'cache'
New-Item -ItemType Directory -Force $cache | Out-Null
$env:HF_HOME = $cache
$env:PYTHONHASHSEED = '0'
$env:USE_TF = '0'
python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('facebook/bart-base', local_dir=sys.argv[1], allow_patterns=['config.json','tokenizer.json','vocab.json','merges.txt','model.safetensors'])" "$bart"
python "$project/scripts/unitrec.py" prepare --mind-dir "$mind" --bart-dir "$bart" --work-dir "$neural"
```

Preparation constructs the pinned author split and token arrays, then verifies the raw mapping, BART vocabulary, candidate identities and tensor shapes. The first run needs the NLTK stopwords corpus; the script installs it into the work directory if absent. Set `NLTK_DATA` to an existing copy for offline use. Expected author subsets are 154,465 fit, 2,500 internal and 73,152 official Dev impressions. Files go to `$neural/textRec_datasets` and `$neural/data_audit.json`.

To score the released checkpoint, install Git LFS and use the checkpoint [instructions](checkpoints/README.md). Then run:

```powershell
$epoch2 = Join-Path $project 'checkpoints/unitrec_epoch2.bin'
python "$project/scripts/unitrec.py" predict --bart-dir "$bart" --work-dir "$neural" --checkpoint "$epoch2" --output "$work/neural-dev"
python "$project/scripts/nova.py" evaluate --mind-dir "$mind" --neural-jsonl "$work/neural-dev/exposures.jsonl" --output "$work/combined"
```

Prediction generates `exposures.jsonl` with per-candidate scores and canonical identities. Evaluation matches impression, user, candidate and label identities before fusion. On the recorded GPU, full neural Dev inference took about 78 minutes.

For a complete neural reproduction, use a fresh prepared neural work directory and run:

```powershell
python "$project/scripts/unitrec.py" train --bart-dir "$bart" --work-dir "$neural"
python "$project/scripts/nova.py" fit-gbdt --mind-dir "$mind" --output "$work/refitted_gbdt.joblib"
python "$project/scripts/nova.py" evaluate --mind-dir "$mind" --tree "$work/refitted_gbdt.joblib" --neural-jsonl "$neural/evaluation/official_dev_best_epoch_2/exposures.jsonl" --output "$work/full"
```

Two epochs use the pinned seed, 3,634 logical batches, warmup/cosine schedule and author internal checkpoint selection. The run records metrics and saves best/final weights. If another epoch is selected on a fresh run, use that run's official Dev score folder and retain its selection record. A memory or disk readiness error needs additional resources in the configured workspace. Reuse the same work directory to resume a fully saved training checkpoint. [Execution configuration](configs/executed_config.json) · [Original run record](experiments/unitrec/completion.json) · [UniTRec reproduction report](docs/UniTRec_Reproduction.md)

## References and contents

- `src/unitrec/` contains the pinned author implementation and single-GPU reproduction runner.
- `src/gbdt/` contains historical feature-generation code.
- `scripts/` contains the portable preparation, training and evaluation entry points.
- `results/` and `experiments/` contain reference scores, validation and analysis evidence.
- [UniTRec paper](https://aclanthology.org/2023.acl-short.100/) · [Pinned author revision](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1) · [MIND paper](https://aclanthology.org/2020.acl-main.331/) · [Draft manuscript](docs/Manuscript.md)
