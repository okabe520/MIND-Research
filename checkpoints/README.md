# External assets

Large assets are intentionally excluded. `assets_manifest.json` records exact identities, sizes, SHA256, roles and original owner-local locations. These locations are provenance, not runtime defaults.

The shortest inference dependency set is:
- `frozen/full_data.json`, `frozen/news_category.npy`, `frozen/category_glove.npy`
- `fullbert_run/best.json` and the checkpoint named there
- `audit/best_news_vectors.npy` (encoded by that same trained Full-BERT checkpoint).

Copy those files into the corresponding paths under `MINER_ASSET_ROOT` (default `assets/`). A teammate with an external asset store can use:
```powershell
python run.py assets restore --source-root <external-store> --id frozen/full_data.json --id frozen/news_category.npy --id frozen/category_glove.npy --id fullbert_run/best.json --id fullbert_run/checkpoints/epoch5_verified_step7405_9d758452.pt --id audit/best_news_vectors.npy
```
The owner can replace `--source-root <external-store>` with `--use-original-locations` on the original machine. Restore verifies SHA256 before copying and never overwrites existing files. `assets check --id <prefix>` verifies restored assets. Avoid copying assets you do not need.

Read-only inference may instead set `MINER_ASSET_OVERRIDES` to a JSON mapping of aliases to existing asset directories. Do not use that override for training or replay; those commands refuse it. Dataset and model licenses still apply. Never load untrusted PyTorch pickle checkpoints.

Best and final Full-BERT checkpoints have identical trained model parameters but distinct completion/recovery metadata. Both identities are recorded without making extra binary copies. Original optimizer/RNG/source fingerprints remain untouched. Portable new-run resume is supported by a generated bundle; byte-for-byte historical resume is only supported using the original code/environment, not by bypassing integrity checks.
