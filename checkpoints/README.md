# Model and Data Files

Set `MINER_ASSET_ROOT` to the data/model directory; the default is `assets/`. [assets_manifest.json](assets_manifest.json) lists relative paths and source locations.

| Directory | Files and experiments |
|---|---|
| `frozen/` | MIND split, category vectors, negative groups and frozen BERT features |
| `fullbert_inputs/` | Title token IDs and attention masks for BERT training |
| `fullbert_run/` | Trained Full-BERT model, training state and validation predictions |
| `simplified_run/` | Independently trained category-pooling model and predictions |
| `audit/`, `signal/` | Trained news vectors and scoring/attention diagnostics |
| `structural/` | Interest allocations and trained reconstruction models |
| Other experiment directories | Cached analysis inputs and timing records |

Full-BERT evaluation requires `frozen/full_data.json`, `frozen/news_category.npy`, `frozen/category_glove.npy`, `fullbert_run/best.json`, the model file named there, and `audit/best_news_vectors.npy` from that model.

```powershell
python run.py assets list --id fullbert_run/checkpoints/
python run.py assets restore --source-root <asset-store> --id frozen/full_data.json --id frozen/news_category.npy --id frozen/category_glove.npy --id fullbert_run/best.json --id fullbert_run/checkpoints/epoch5_verified_step7405_9d758452.pt --id audit/best_news_vectors.npy
python run.py evaluate --device cpu --limit 8
```

`<asset-store>` uses the listed relative paths. `--use-original-locations` selects files on the source machine instead. Existing files are not overwritten.

Obtain MIND-small and GloVe from their publishers under their licenses. Trained models and caches are supplied separately. Frozen CLS features and trained Full-BERT features are different inputs.

Saved training state includes the model, optimizer, schedule, sampling position and random generators. Continue a local run with its `Start-Training.ps1 -Resume` command.
