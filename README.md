# MINER Research

News recommendation experiments on MIND-small: Full-BERT MINER, adaptive interest counts, ranking-signal analysis and inference simplification.

## Code and Results

| Path | Contents |
|---|---|
| [src/fullbert](src/fullbert/) | BERT encoder, weighted MINER head, training and validation |
| [src/frozen](src/frozen/), [src/structural](src/structural/) | Frozen-CLS Dynamic K and spectral allocation |
| [src/simplified](src/simplified/) | Independently trained category-pooling model |
| [src/analysis](src/analysis/) | Head diagnostics, scoring interventions and benchmarks |
| [configs](configs/), [data](data/) | Training settings and MIND preparation |
| [results](results/) | Metrics, allocation comparisons and timing measurements |
| [checkpoints](checkpoints/) | External asset identities and loading instructions |

## Setup

Python 3.11. Install the dependencies and a matching Torch build:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python run.py verify
python run.py smoke
```

CUDA training uses the `cu121` wheel index instead of `cpu`. Training settings: [experiment_protocols.json](configs/experiment_protocols.json); recorded hardware/software: [environment.json](configs/environment.json).

## Experiments

| Experiment | Entry point | Configuration and results |
|---|---|---|
| Full-BERT MINER | `python run.py training-bundle --out outputs/fullbert` | [01](experiments/01_fullbert/) |
| Frozen Dynamic K / structural allocation | `python run.py replay frozen/formal_train` | [02](experiments/02_dynamic_k/) |
| Head and ranking-signal analysis | `python run.py replay analysis/run_signal_ab` | [03](experiments/03_head_analysis/) |
| Independent category pooling | `python run.py training-bundle --model simplified --out outputs/category` | [04](experiments/04_simplified_training/) |
| Fixed-checkpoint scoring methods | `python run.py compare --device cpu --limit 8` | [05](experiments/05_scoring_methods/) |
| Cached / BERT-pipeline efficiency | `python run.py replay analysis/inference_bench_quality` | [06](experiments/06_efficiency/) |
| Empty-history population fallback | `python run.py replay analysis/evaluate_shrink_grid` | [07](experiments/07_empty_history/) |

`replay` prints its command by default; `--execute` runs it. Training/preparation stages also require `--allow-long-run`. Stage order: [Running the experiments](docs/Reproducing.md).

## Data and Checkpoints

MIND-small, BERT/GloVe weights, trained models and prediction caches are external. Set `MINER_ASSET_ROOT` to the asset directory; the default is `assets/`. [Asset instructions](checkpoints/README.md) list the files required for inference and their SHA256 identities.

```powershell
python run.py evaluate --device cpu --limit 8
python run.py compare --device cpu --limit 8
```

These commands require the Full-BERT checkpoint and its trained news-vector cache. Scores and metrics are saved in `outputs/evaluation/`; remove `--limit` for complete internal validation. Frozen CLS and trained Full-BERT vectors are distinct inputs. Training resume requires matching checkpoint source/configuration/environment fingerprints; inference loads the model tensors independently.

Implementation sources: [Code Provenance](docs/Code_Provenance.md).
