# November 15 External Temporal Reference

[comparison.csv](comparison.csv) preserves the recorded AUC, MRR, nDCG@5 and nDCG@10 for all four configurations, their November 14 internal-validation results, and external-minus-validation differences at full recorded precision.

Full-BERT MINER and Independent Simplified MINER each use their selected epoch-5 model. Category Pooling and Shared Scoring use the same Full-BERT model and trained encoder, with the established inference interventions. No models were trained or tuned for this evaluation.

The evaluation includes all 73,152 November 15, 2019 MIND-small Dev impressions and all original candidates. Metrics are impression-macro AUC, mean reciprocal rank over all positives, and nDCG@5/@10, with the existing NumPy reverse-argsort tie convention. Histories retain their last 50 articles, including empty histories.

November 15 labels had already been examined in early Frozen-BERT experiments. These are **external temporal results, not a first-time blind test**. The two trained models were selected on November 14 internal validation. Differences across days are descriptive, not controlled model improvements.

See [paired comparisons and interpretation](../../docs/External_Temporal_Evaluation.md) and the [evaluation commands](../../README.md#final-held-out-test--november-15).
