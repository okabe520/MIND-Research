# MINER single-head and shared-query core matrix

The internal record uses the November 14 chronological validation split. The external record uses the full official MIND-small Dev split on November 15. Independent BERT runs vary the layer-tuning scope and the number of context codes. The shared-query score is derived from the trained 32-head model at inference.

On external nDCG@10, the full-BERT results were 42.7573% for K=1, 42.7113% for shared K=32 and 42.7176% for full K=32 under the original MINER evaluator. See the [internal summary](internal/summary.json) and [external summary](external/summary.json) for the four metrics and paired comparisons. [MINER guide](../../README.md)

[Historical source snapshot](original_source.zip) contains the K=1 launcher, trainer and the six-cell external evaluator that generated these records. Its original run layouts and private artifact locations are historical evidence. Replay of the exact K=1 initialization requires the archived initial checkpoint, and independent replay of the matrix requires the relevant selected weights. The primary MINER reproduction guide describes regeneration of the principal Full-BERT and Dynamic K recipes from MIND-small.
[Full-layer step log](internal/all_layers/steps.jsonl.gz) and [last-two-layer step log](internal/last2/steps.jsonl.gz) are gzip-compressed copies of the original JSONL streams.
