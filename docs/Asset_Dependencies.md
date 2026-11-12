# Asset Dependencies

Paths below are relative to `MINER_ASSET_ROOT` (default: repository `assets/`). The directory is ignored by Git and is created progressively by the README workflow. Training bundles and their run directories are outside this tree unless explicitly selected otherwise.

## Sources and producers

| Category | Asset or family | Source / producer | Consumers | Regeneration |
|---|---|---|---|---|
| A: original data | `frozen/raw/MINDsmall_train.zip`, `MINDsmall_dev.zip` | Manual download from the [official MIND page](https://msnews.github.io/) after accepting its terms | `run.py prepare` | Download the two original compressed ZIPs; no developer file needed |
| B: public pretrained | `frozen/bert/{config.json,tokenizer.json,tokenizer_config.json,vocab.txt,model.safetensors,revision.json}` | `run.py prepare`, pinned by `configs/bert_revision.json` | Tokenization, frozen encoding, both training models | Automatically downloaded from the pinned Hugging Face revision |
| B: public pretrained | `frozen/glove.6B.zip` | `run.py prepare`; official Stanford GloVe 6B archive | Category vector construction | Automatically downloaded; no extraction step required |
| C: generated | `frozen/full_data.json` | `run.py prepare` / `src/frozen/formal_prepare.py` | All training/evaluation/analysis stages | Sorted news IDs; training ZIP temporal split; dev news metadata only |
| C: generated | `frozen/news_category.npy`, `category_glove.npy`, `category_composition.json` | Same preparation stage | Both models, frozen and structural experiments | Category labels and GloVe 300d vectors, including split-word category composition |
| C: generated | `frozen/groups_epoch{0..4}.{npy,json}` | `run.py prepare` reuses `formal_train.build_groups` without starting its training module | Full-BERT, simplified, frozen, structural training | Per-epoch seed 20261023+epoch; one clicked item plus four label-zero candidates from the same exposure |
| C: generated | `fullbert_inputs/title_ids.npy`, `title_masks.npy` | `run.py prepare` | Both BERT training workers; checkpoint encoding | Pinned tokenizer, 20 tokens including specials, news-ID rows, zero PAD |
| C: generated | `frozen/bert_cls.npy`, `encoding.json` | `run.py prepare --device cuda` (or CPU) | Frozen Dynamic K and structural studies | Original pretrained BERT only; never substitute trained vectors |
| C: generated | `preparation.json` | `run.py prepare` | Readiness checks and local input fingerprints | Generated after training-input validation |
| D: training output | `<bundle>/runs/new-run/{checkpoints,best.json,status.json,validation_epoch*.npz,steps.jsonl,events.jsonl,monitor.jsonl}` | `training-bundle` then `Start-Training.ps1` | Checkpoint evaluation and analysis | Train the required model locally; preserve initial/epoch states for trajectories |
| C: local binding | `run_paths.json` | `run.py encode-news --run-dir ...` | Run-path resolution for evaluation/analysis | Records local Full-BERT/simplified run locations, without copying checkpoints |
| C: generated | `audit/best_news_vectors.npy` and provenance JSON | `run.py encode-news --model fullbert`; error inference also encodes the selected checkpoint | `evaluate`, `compare`, signal/efficiency analyses | Encode the locally trained selected checkpoint; not frozen CLS |
| D: experiment output | `frozen/{selected_lr,configuration,summary}.json`, `frozen/runs/*` | Frozen matrix in README stage 6 | Frozen verification; optional frozen/full comparison | Run the matrix; not required for unrelated Full-BERT analysis |
| C/D: structural | `structural/{allocation_record,correctness,configuration,summary,analysis}.json`, `comparison_matrix.csv`, run arrays/checkpoints | Structural prepare -> train -> analyze | Structural result comparison | README stage 7 |
| C/D: error analysis | `audit/{training_audit,prediction_audit,impression_diagnostics,positive_diagnostics,mechanism_rows,mechanism_metrics,inference_check,residual_diagnostics}.json` | `miner_post_audit` -> `miner_post_inference` -> statistics/residual | Later signal/simplified interpretation | README stage 8; requires actual training logs/predictions |
| C/D: signals | `signal/protocol*.json`, sample/reference metadata | `freeze_signal_protocol` | Signal interventions and trajectory analysis | Requires initial and epoch checkpoint manifests |
| C/D: signals | `signal/{scoring_variants,per_impression_metrics,population_scores,shared_followup,coverage_scores,coverage_metrics,coverage_shared}.npz`; rows/summaries JSON | `run_signal_ab`, trajectory, summaries, shared follow-up, coverage entries | Simplified comparison, fallback, efficiency | Complete ordered signal sequence in README stage 8 |
| C/D: independent model analysis | `simplification/{simplified_news_vectors,news_sample}.npy`, `new_scores.npz`, `new_metrics.npz`, attention/geometry/curve JSON | Simplified audit -> inference -> statistics | Independent-versus-post-training comparison | Requires both locally trained models and signal coverage; README stage 9 |
| D: scoring output | `outputs/<evaluation>/{summary.json,scores.npz,metrics.npz}` | `run.py evaluate` or `compare` | Ranking comparison | Selected Full-BERT model and trained vectors; README stages 5/10 |
| C/D: benchmarks | `inference_benchmark/` protocol, workload, raw timings, quality and summary files | Quality -> batch probe -> timing -> warm extension -> report | Workload grid and final comparison | README stage 11; idle CUDA GPU, no retraining |
| C/D: workload grid | `final_study/` protocol/workload/quality arrays, two grid sweeps, synthesis JSON | Init -> quality -> bench sweep1/2 -> verify -> synthesis | Efficiency/generalization conclusions | README stage 11 |
| C/D: fallback | `shrinkage/` protocol, score grids, selection, popularity/minority arrays, summaries | Freeze -> grid -> statistics -> baselines | Empty-history/shrinkage conclusion | README stage 12; fixed training-user references from signals |
| D: convergence | `outputs/convergence/` summary, CSV, figures | `run.py convergence` | Training-curve interpretation | Existing Full-BERT logs; README stage 13.1 |
| C/D: continuation | `continuation/{protocol.json,groups_continuation.npy,order_continuation.npy}`, checkpoints, evaluations, summary/figures | Continuation prepare -> bounded run -> analyze | Additional-training result | Final resumable Full-BERT state; README stage 13.2 |

All category-C assets have repository producers. Category-D model/prediction files require the corresponding computations; committed historical metrics are not substituted for them. No non-public intermediate file from the original developer is part of the documented regeneration path.

## Input identity

`checkpoints/assets_manifest.json` describes original recorded file identities and optional historical restoration. It is not the acceptance list for independently regenerated training data. The training-bundle command validates shapes, mappings, temporal split, PAD rows, and seeded sampling; it then fingerprints the actual local files for safe resume. Pinned pretrained resources still have revision/integrity checks. This separates historical byte identity from a valid local regeneration without accepting mismatched model/data inputs.

## Remaining validation boundary

The README is the execution order. The [Reproduction Matrix](Reproduction_Matrix.md) distinguishes fresh execution checks from static inspection and unexecuted long jobs. Re-running a summary or checking committed results is not a new training reproduction. Historical checkpoints need not be downloaded: they are regenerated by local training. Their exact wall-clock timings and decimal metrics are not portable guarantees.
