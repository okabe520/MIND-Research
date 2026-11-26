# CEP Research

UniTRec-CEP augments the reproduced UniTRec Epoch 2 checkpoint with category and entity matching and adds click popularity for empty histories. It requires no additional neural training. [Method and equations](docs/Method.md) · [MIND-small benchmark](experiments/benchmark/README.md)

| Evaluation | UniTRec nDCG@10 | CEP nDCG@10 | Gain (pp) | Paired 95% CI (pp) |
| --- | ---: | ---: | ---: | --- |
| [Official MIND-small Dev](results/small/metrics.json) | 43.939408 | 44.134652 | +0.195244 | [+0.149820, +0.241146] |
| [Independent MIND-large Dev](results/large/metrics.json) | 35.569436 | 35.746224 | +0.176788 | [+0.137194, +0.216904] |

Both evaluations contain 73,152 impressions. All four metrics improved significantly in each evaluation. The independent sample comes from 65,927 users absent from MIND-small Train and Dev.

The examples use Python 3.11 and PowerShell. Start at the repository root. Keep the quotes around paths, then use the same commands from any directory.

```powershell
$cep = (Resolve-Path './CEP Research').Path
$work = Join-Path $cep 'work'
$mind = Join-Path $work 'mind'
New-Item -ItemType Directory -Force $mind | Out-Null
python -m pip install -r "$cep/requirements.txt"
```

## 1. Quick numerical reproduction

```powershell
python "$cep/scripts/cep.py" replay --output "$work/replay"
```

Recomputes four metrics, paired improvements, 10,000-draw user-cluster intervals, and significance tests for both panels from the saved positive ranks and anonymous cluster indices.

## 2. Rebuild CEP scores

Place `MINDsmall_train.zip`, `MINDsmall_dev.zip`, and `MINDlarge_dev.zip` in `$mind`. Download them under the dataset's research terms. The original archives are linked by [Microsoft MIND](https://msnews.github.io/). The [pinned Recommenders mirror](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89) also provides the evaluation archives. The configuration records the input checksums.

```powershell
python "$cep/scripts/check_panel.py" --mind-dir "$mind"
python "$cep/scripts/cep.py" rebuild --mind-dir "$mind" --output "$work/rebuilt"
```

The first command verifies the preregistered Large sample from the original releases. The second reconstructs the CEP signals and final candidate ranks using the released UniTRec branch scores.

## 3. Frozen checkpoint inference

Install Git LFS and fetch the released Epoch 2 checkpoint from the repository root. Set the environment below and install the pinned neural dependencies. The vendored UniTRec source includes its Transformers fork.

```powershell
git lfs pull --include "CEP Research/checkpoints/unitrec_epoch2.bin"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$cep/requirements-neural.txt"
$bart = Join-Path $work 'bart'
$env:HF_HOME = Join-Path $work 'hf'
$env:NLTK_DATA = Join-Path $work 'nltk'
$env:USE_TF = '0'
$env:PYTHONHASHSEED = '0'
python -m nltk.downloader -d "$env:NLTK_DATA" stopwords
python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('facebook/bart-base',local_dir=sys.argv[1],allow_patterns=['config.json','tokenizer.json','vocab.json','merges.txt','model.safetensors'])" "$bart"
foreach ($panel in 'small','large') {
    python "$cep/scripts/predict_panel.py" --panel $panel --mind-dir "$mind" --bart-dir "$bart" --output "$work/$panel.jsonl"
    python "$cep/scripts/cep.py" rebuild --panel $panel --mind-dir "$mind" --predictions "$work/$panel.jsonl" --output "$work/inference"
}
```

The default is CUDA. Use `--device cpu --limit 4` for a short prediction check. A full panel run provides the complete prediction file for CEP evaluation.

## 4. Full reproduction from original data

Use the neural setup from route 3 and a fresh work directory for training.

```powershell
$run = Join-Path $work 'unitrec training'
python "$cep/scripts/unitrec.py" prepare --work-dir "$run" --mind-dir "$mind" --bart-dir "$bart"
python "$cep/scripts/unitrec.py" train --work-dir "$run" --bart-dir "$bart"
```

The runner uses the two-epoch author protocol, 3,634 logical updates and the fixed 2,500-impression Train holdout. It saves best and final checkpoints and evaluates the internal holdout and official Small Dev. Apply route 3 with `--checkpoint "$run/checkpoints/best/pytorch_model.bin"` to evaluate the selected checkpoint under both CEP protocols. [Execution configuration](configs/executed_config.json) · [Original training record](experiments/unitrec/completion.json)

To reproduce the completed internal selection from the saved candidate predictions:

```powershell
python "$cep/scripts/cep.py" selection
```

This applies the original user-disjoint date-outer procedure to the full holdout and the 1,490-impression comparison panel. The [validation protocol](configs/validation_protocol.json), [candidate inventory](experiments/selection/original_candidate_inventory.csv), and [full trial table](experiments/selection/all_validation_trials.csv) describe the underlying experiments.

[Weight Sensitivity and Factorial Ablation](experiments/weight_analysis/README.md) · [Independent Cold-start Validation](experiments/simplification/README.md)

[UniTRec paper](https://aclanthology.org/2023.acl-short.100/) · [Pinned author source](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1) · [MIND paper](https://aclanthology.org/2020.acl-main.331/)
