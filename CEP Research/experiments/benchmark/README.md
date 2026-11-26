# Unified MIND-small benchmark

[Master leaderboard](leaderboard.csv) · [UniTRec-CEP replay](../../README.md#1-quick-numerical-reproduction)

Fit and construct learned features from eligible MIND-small Train data. Use validation held out from Train for all method, architecture, feature, checkpoint, hyperparameter, and stopping choices. Freeze those choices before evaluating official Dev. Declare each model's pretrained resources and historical label cutoff. UniTRec-CEP uses the existing Epoch 2 checkpoint and MIND-small Train click counts through November 13.

The examination contains all 73,152 official Dev impressions, 50,000 users, and 2,740,998 candidate observations. Keep the supplied candidates, order, labels and histories. Sort descending with source candidate order resolving score ties. Average AUC, mean reciprocal rank over all clicked candidates, and binary nDCG@5/10 across impressions. Report percentages. MIND-large results are in [the independent results](../../results/large/metrics.json).

| Route | Verification |
| --- | --- |
| A | Public source with matching examination and verified resources. Reproduced UniTRec and CEP use the pinned public UniTRec code. |
| B | Public source requiring canonical replay or retraining. |
| C | Independent implementation based on published information or a standard algorithm. |

Verified rows identify direct canonical replays or source-verified published aggregates. Pending rows record the remaining verification and have blank scores.
