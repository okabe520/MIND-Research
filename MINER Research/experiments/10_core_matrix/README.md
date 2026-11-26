# MINER single-head and shared-query core matrix

The internal record uses the November 14 chronological validation split. The external record uses the full official MIND-small Dev split on November 15. Independent BERT runs vary the layer-tuning scope and the number of context codes. The shared-query score is derived from the trained 32-head model at inference.

On external nDCG@10, the full-BERT results were 42.7573% for K=1, 42.7113% for shared K=32 and 42.7176% for full K=32 under the original MINER evaluator. See the [internal summary](internal/summary.json) and [external summary](external/summary.json) for the four metrics and paired comparisons. [MINER guide](../../README.md)
