# Data preparation

Download MIND-small train/dev ZIPs from the [official MIND site](https://msnews.github.io/), accepting its license. Place them at `$MINER_ASSET_ROOT/frozen/raw/MINDsmall_train.zip` and `MINDsmall_dev.zip`; the default root is `assets/` beside the README. Set caches and virtual environments on a drive with adequate space.

`python run.py prepare` uses the archived `formal_prepare.py`, pins BERT to `configs/bert_revision.json`, calls the original `build_groups` function without importing its training driver, and calls `fullbert_prepare/run.py prepare` for token arrays. It may download pinned BERT files and GloVe6B. It performs frozen CUDA encoding; it is not a lightweight CPU-only command.

Split: train behaviors dated2019-11-09..13; internal validation2019-11-14 (126695/30270 impressions). The dev ZIP contributes news text only in this preparation; official dev behavior labels are not opened. News IDs/categories are sorted, history uses the last50 clicks, PAD news ID0 is zero. Titles use at most20 tokens including specials. Category vectors retain the documented3 compound-category splits.

Five precomputed negative-group arrays preserve seed20261023+epoch, each clicked item with4 negatives from the SAME impression, replacement if needed; impressions with no negatives are recorded/skipped. No positive item is sampled as a negative. BERT training uses seed20261024, independent occurrence dropout, not cached-vector training. Inspect `src/frozen/formal_prepare.py`, `formal_train.py:build_groups`, and `src/fullbert_prepare/run.py:prepare` for the original implementations.
