# Data and Checkpoint Files

[assets_manifest.json](assets_manifest.json) records relative paths, sizes, SHA256 hashes and owner-local locations. Place selected files under `MINER_ASSET_ROOT` (default `assets/`). `original_location` is a source location, not a runtime default.

Full-BERT evaluation requires:

- `frozen/full_data.json`, `frozen/news_category.npy`, `frozen/category_glove.npy`
- `fullbert_run/best.json` and its named checkpoint
- `audit/best_news_vectors.npy`, encoded by that same trained checkpoint

```powershell
python run.py assets list --id fullbert_run/checkpoints/
python run.py assets restore --source-root <asset-store> --id frozen/full_data.json --id frozen/news_category.npy --id frozen/category_glove.npy --id fullbert_run/best.json --id fullbert_run/checkpoints/epoch5_verified_step7405_9d758452.pt --id audit/best_news_vectors.npy
python run.py assets check --id audit/best_news_vectors.npy
```

`<asset-store>` uses the same relative paths as the manifest. On the source machine, `--use-original-locations` can replace `--source-root`. Restore checks hashes and does not overwrite existing files.

MIND-small and GloVe are obtained from their publishers under their licenses. Trained checkpoints and caches are supplied separately by the project owner; no hosted weight download is configured. Frozen CLS features and trained Full-BERT features cannot be substituted for one another.

Best and final checkpoints contain model tensors, optimizer state and recovery metadata. Training resume requires matching source/configuration/environment fingerprints. New local training directories generate their own fingerprints. Some analysis checks also require the external `simplified_sources` or `fullbert_sources` snapshots named in the manifest.
