# MIND-small Preparation

Follow [README sections 3-4](../README.md) for the complete commands. Place the original compressed MIND-small train/dev ZIPs under `assets/frozen/raw` (or the same relative location under `MINER_ASSET_ROOT`). `python run.py prepare --device cuda` downloads pinned BERT/GloVe and generates records, mappings, tokens, same-exposure negative groups, and frozen news vectors. `--skip-frozen` prepares all Full-BERT training inputs on CPU.

The internal split is November 9-13 training and November 14 validation; dev supplies news metadata only. PAD is ID 0; histories retain the last 50 clicks and titles use at most 20 tokens including specials. Every clicked candidate is excluded from the negative pool.

See [Asset Dependencies](../docs/Asset_Dependencies.md) for generated paths. No manual token arrays or private intermediate files are required.
