# November 15 External Temporal Evaluation

The 2019-11-15 MIND-small Dev split was originally reserved after November 9–13 training and November 14 internal validation. Its labels were nevertheless evaluated during early Frozen-BERT fixed/adaptive-K experiments on October 24, 2026 (73,152 impressions). This is an **external temporal evaluation, not an untouched blind test**. The completed models remain selected on November 14; no training, checkpoint selection, or scoring adjustment used this evaluation.

## Fixed checkpoints and protocol

- Full-BERT: `epoch5_verified_step7405_9d758452.pt` (SHA256 `a2f3c4215933210b2fe42147166c39af40990c63bbcadcc8fb5780e3929fb38a`).
- Independent simplified: `epoch5_verified_step7405_efb73da4.pt` (SHA256 `04d6e3749185042c796d2468eede6f31d804301da4ca387a9d9d9d7c3451539f`).
- A/C/D share the Full-BERT checkpoint and its trained encoder. B uses its own trained encoder and native category-pooling head. No pretrained frozen CLS cache was substituted.
- All 73,152 impressions, 50,000 users, 2,740,998 original candidate occurrences, and 38,828 required news items were mapped; none were dropped. There were 2,214 empty histories and 21,085 multi-positive impressions. Histories retain their last 50 items; empty-history scores are zero.
- Metrics are impression macro AUC, mean reciprocal rank over all clicked candidates, and binary nDCG@5/@10. Original candidate order and NumPy reverse-argsort tie handling are retained. News metadata comes from both original ZIPs; this is a temporal split, not a user-disjoint evaluation.
- The frozen protocol preceded label decoding and metrics. An unlabeled 16-impression check verified strict checkpoint loading, native/cached score agreement (maximum absolute error below 0.0001), and all-PAD behavior. One full four-configuration evaluation followed.

## Recorded validation and external results

| Configuration | Val AUC | External AUC | Val MRR | External MRR | Val nDCG@5 | External nDCG@5 | Val nDCG@10 | External nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Full-BERT MINER | 0.677487 | 0.678629 | 0.317101 | 0.332118 | 0.345460 | 0.367061 | 0.404907 | 0.427176 |
| B. Independent simplified | 0.667321 | 0.665656 | 0.304381 | 0.320512 | 0.329770 | 0.349838 | 0.391157 | 0.413556 |
| C. Full-BERT category pooling | 0.676249 | 0.678139 | 0.315969 | 0.331199 | 0.344417 | 0.365928 | 0.403934 | 0.426109 |
| D. Full-BERT shared scoring | 0.677441 | 0.678553 | 0.317059 | 0.332057 | 0.345434 | 0.366997 | 0.404850 | 0.427113 |

External minus validation (absolute metric differences):

| Configuration | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| A. Full-BERT MINER | +0.001141 | +0.015017 | +0.021601 | +0.022269 |
| B. Independent simplified | -0.001666 | +0.016131 | +0.020068 | +0.022398 |
| C. Full-BERT category pooling | +0.001891 | +0.015230 | +0.021511 | +0.022175 |
| D. Full-BERT shared scoring | +0.001112 | +0.014998 | +0.021563 | +0.022263 |

## Paired comparisons

Full-BERT minus the alternative, with exploratory 95% paired user-cluster bootstrap intervals (1,500 resamples, seed 20261112). Each sampled user retains all impressions, with the impression-macro denominator resampled. Intervals condition on these checkpoints; they omit training-seed uncertainty and multiplicity correction.

| Contrast | AUC difference [95% CI] | MRR difference [95% CI] | nDCG@5 difference [95% CI] | nDCG@10 difference [95% CI] |
|---|---:|---:|---:|---:|
| A minus B | +0.012973 [+0.011789, +0.014145] | +0.011606 [+0.010346, +0.012867] | +0.017222 [+0.015826, +0.018680] | +0.013621 [+0.012453, +0.014756] |
| A minus C | +0.000489 [+0.000199, +0.000801] | +0.000919 [+0.000503, +0.001304] | +0.001132 [+0.000682, +0.001557] | +0.001067 [+0.000678, +0.001426] |
| A minus D | +0.000076 [+0.000019, +0.000135] | +0.000061 [-0.000031, +0.000149] | +0.000063 [-0.000038, +0.000150] | +0.000063 [-0.000020, +0.000142] |

## Findings

- Full-BERT AUC stays near internal validation (+0.001141), while ranking metrics increase on the different day. This describes dataset differences; it does not establish an improvement caused by the model.
- The independently trained simplified model remains below Full-BERT on all four metrics. The nDCG@10 gap is 0.013621, close to the validation gap of 0.013749. This comparison changes both encoder training and scoring parameters; it does not isolate the cause to the absence of multiple interests.
- Fixed-checkpoint category pooling remains close, with a small consistent loss (nDCG@10 gap 0.001067). All four exploratory intervals exclude zero; the absolute effects remain small.
- Shared scoring is extremely close (nDCG@10 gap 0.000063). Its MRR and both nDCG intervals include zero; its tiny AUC gap has an interval excluding zero. These intervals do not establish equivalence or noninferiority.
- The broad validation ordering persists. Prior label exposure, one temporal day, and one selected checkpoint per trained model limit claims about generalization. No further tuning was performed.

## Execution and files

The evaluation after preflight took **353.3 seconds**. Trained-news encoding took 12.2s (Full-BERT) and 9.7s (independent simplified). Four-method ranking took 26.3s; CPU metrics, serialization, and bootstrap dominate the remaining time. Peak PyTorch allocation/reservation was 569.2/688.0 MiB on the RTX 3060 Laptop GPU. This was functional evaluation, not a controlled latency benchmark.

Run the three `external-test` stages in the [README](../README.md#final-held-out-test--november-15). `tools/external_test.py` reuses the existing model classes, cached scoring primitives, and Full-BERT metric implementation; shared scoring follows the established equation in `tools/evaluate.py`. BERT uses CUDA BF16, ranking FP32, and TF32 is disabled.

Local outputs are in `outputs/external_temporal_20191115/`: frozen `protocol.json`, unlabeled `check.json`, `scores.npz` (original impression order, candidate IDs, labels, user IDs, offsets and four score arrays), `metrics.npz` (one four-metric row per impression and method), full-precision `comparison.csv`, `summary.json`, and execution logs. Original `results/` files and both selected checkpoint hashes were unchanged. No training or evaluation artifacts were overwritten.
