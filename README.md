# MIND-Research

Research on news recommendation, model reproduction, and structured prediction enhancement.

| Research project | Focus |
| --- | --- |
| [MINER Research](MINER%20Research/README.md) | Independent MINER reproduction, interest-count experiments, shared-query inference, and MIND-small baselines. |
| [NOVA Research](NOVA%20Research/README.md) | Neural-Observational Value Augmentation, a frozen UniTRec ranker augmented with historical and category signals from GBDT Exposure. |

## NOVA on MIND-small official Dev

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec Epoch 2 | 69.2199 | 33.9880 | 37.9766 | 43.9394 |
| NOVA reference | 69.6278 | 34.4900 | 38.5325 | 44.4249 |

Scores are percentages across all 73,152 official Dev impressions. NOVA combines within-impression standardized UniTRec and GBDT scores with GBDT weight 0.20. The paired nDCG@10 gain is **0.4855 percentage points** (95% user-cluster CI **[0.4168, 0.5543]**). [Reference results](NOVA%20Research/results/reference_metrics.json) · [Verified benchmark](NOVA%20Research/experiments/benchmark/VERIFIED_BENCHMARK_REPORT.md)

Each project has separate environment, asset and execution instructions. The [verification record](NOVA%20Research/docs/Release_Verification.md) summarizes the replay tests and artifact locations. Download the two MIND-small archives from [Microsoft MIND](https://msnews.github.io/).

Cite the upstream [MINER paper](https://aclanthology.org/2022.findings-acl.29/), [UniTRec paper](https://aclanthology.org/2023.acl-short.100/), and [MIND dataset paper](https://aclanthology.org/2020.acl-main.331/) when using the corresponding work. Identify the repository and revision when citing project results.
