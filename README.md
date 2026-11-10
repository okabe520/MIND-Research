# MINER Project

## Project Overview
This repository contains our MINER reproduction and follow-up experiments on MIND-small. It preserves the code, settings, results and figures used in the final research report.

## Repository Map
| Folder | Contents |
|---|---|
| `src/fullbert/` | Full-BERT weighted MINER and completed training engine |
| `src/frozen/`, `src/structural/` | Frozen-BERT Dynamic K and reconstruction controls |
| `src/simplified/` | Independently trained category-pooling model |
| `src/analysis/` | Attribution, scoring interventions, statistics, benchmarks |
| `configs/`, `data/` | Settings and data preparation instructions |
| `experiments/01_fullbert/` | Original architecture and training reproduction |
| `experiments/02_dynamic_k/` | Dynamic K and structural negative results |
| `experiments/03_head_analysis/` | Interest redundancy and ranking attribution |
| `experiments/04_simplified_training/` | Independent simplified training |
| `experiments/05_scoring_methods/` | Four scoring methods on one checkpoint |
| `experiments/06_efficiency/` | Cached, end-to-end and 27-workload benchmarks |
| `experiments/07_empty_history/` | Population fallback for empty histories |
| `results/`, `figures/` | Metric arrays, statistical evidence, plots and sources |
| `checkpoints/` | External data/checkpoint identities and hashes |
| `docs/` | Final shared report, audits, detailed reproduction instructions |

## Quick Start
```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
# For archived CUDA training, use the cu121 index instead of cpu.
python run.py verify
python run.py smoke
```
For fresh data, obtain the licensed MIND-small ZIPs and place them in `assets/frozen/raw/` (or set `MINER_ASSET_ROOT` to a non-system drive). Then:
```powershell
python run.py prepare
```
Preparation uses the pinned BERT revision, original train/internal-validation split and negative sampler. It downloads BERT/GloVe if missing and includes CUDA frozen-vector encoding; it was not rerun during consolidation.

To evaluate the trained reproduction, first restore the matching checkpoint, prepared data and trained vectors as listed in [checkpoints/README.md](checkpoints/README.md):
```powershell
python run.py evaluate --device cpu --limit 8
python run.py compare --device cpu --limit 8
# Remove --limit and select --device cuda for complete internal evaluation.
```
New scores, metrics and summary go to `outputs/evaluation/`. These commands were tested on 8 real internal-validation exposures. `python run.py verify` needs no datasets or checkpoints.

## Experiment Index
| Experiment | Entry point | Config and results |
|---|---|---|
| Full-BERT | `run.py training-bundle` | [01](experiments/01_fullbert/) |
| Frozen Dynamic K / structural | `run.py replay frozen/formal_train` | [02](experiments/02_dynamic_k/) |
| Head attribution | `run.py replay analysis/run_signal_ab` | [03](experiments/03_head_analysis/) |
| Independent simplified | `run.py training-bundle --model simplified` | [04](experiments/04_simplified_training/) |
| Scoring interventions | `run.py compare` | [05](experiments/05_scoring_methods/) |
| Efficiency | `run.py replay analysis/inference_bench_quality` | [06](experiments/06_efficiency/) |
| Empty history | `run.py replay analysis/evaluate_shrink_grid` | [07](experiments/07_empty_history/) |

`replay` prints a plan by default. Stage order and external inputs are in each experiment page and [Reproducing.md](docs/Reproducing.md). Exact code/config/result/figure mappings: [manifest](experiments/manifest.json).

## Data and Checkpoints
The repository includes metric-only arrays, configurations and aggregated evidence. MIND data, BERT/GloVe weights, trained checkpoints and prediction caches remain separate; their identities, hashes and original owner-local locations are in [assets_manifest.json](checkpoints/assets_manifest.json). Obtain licensed data from its publisher and weights from the project owner; no public download of our trained weights is currently provided. Frozen CLS vectors and trained Full-BERT vectors are not interchangeable.

## Environment
Historical runs: Python 3.11.16, torch 2.5.1+cu121, CUDA 12.1, numpy 1.26.4, transformers 4.44.2; RTX 3060 Laptop 6 GiB, Ryzen 7 5800H, about 15.4 GiB RAM. Training used BF16 BERT and FP32 heads/Adam; cached scoring used FP32 with TF32 off. This records the original environment, not a requirement that teammates have the same hardware. CPU inference verification is supported; the archived training worker retains its Windows/CUDA safety checks.
