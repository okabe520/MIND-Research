# Full-BERT MINER reproduction

Train BERT and weighted MINER jointly; the completed local worker used engine.py + recovery.py, not the older preparation driver. Prepare a NEW bundle with `python run.py training-bundle --model fullbert --out outputs/fullbert_bundle`. This builds but does not start training. To start later, explicitly run its Start-Training.ps1. Original checkpoints load for inference; exact historical resume remains with the original source/environment.

**Source stages:** `fullbert/worker`, `fullbert_prepare/run`.

**Plan command:** `python run.py replay fullbert/worker` (does not execute).

**Configuration:** [configs/fullbert/configuration.json](../../configs/fullbert/configuration.json), [results/01_fullbert/config.json](../../results/01_fullbert/config.json), [results/01_fullbert/policy.json](../../results/01_fullbert/policy.json).

**Evidence:** [results](../../results/01_fullbert).

**External assets:** `fullbert_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
