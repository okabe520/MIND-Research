# MIND-Research

News recommendation research on the Microsoft News Dataset. We reconstructed MINER to test the effect of multiple interest heads, reproduced UniTRec from the author implementation, and added category, entity, and historical popularity signals through UniTRec-CEP.

The controlled MINER reproduction did not recover the reported advantage of 32 interest heads. The original and reproduced results, inference studies, and reproduction commands are in [MINER Research](MINER%20Research/README.md). Obtain MIND from the [official dataset site](https://msnews.github.io/) and follow the [UniTRec and CEP reproduction guide](CEP%20Research/README.md) for preparation, training, and evaluation.

[Research Blog](https://okabe520.github.io/MIND-Research/) · [Blog source and individual sections](blog/README.md)

| Module | Research |
| --- | --- |
| [MINER Research](MINER%20Research/README.md) | Multi-interest representations, interest-head behavior, and inference simplification. |
| [CEP Research](CEP%20Research/README.md) | UniTRec reproduction and a training-free enhancement using category matching, entity overlap, and popularity for empty histories. |

**UniTRec-CEP improved all four metrics on official MIND-small Dev and on a user-disjoint MIND-large Dev sample.** Both comparisons use the same reproduced UniTRec Epoch 2 checkpoint.

### Official MIND-small Dev

| Method | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec | 69.219935 | 33.987990 | 37.976605 | 43.939408 |
| UniTRec-CEP | **69.364929** | **34.209752** | **38.201968** | **44.134652** |

nDCG@10 gain **+0.195244 pp** (paired 95% CI **[+0.149820, +0.241146]**).

### Independent MIND-large Dev sample

| Method | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec | 57.640919 | 27.264539 | 29.077948 | 35.569436 |
| UniTRec-CEP | **57.870086** | **27.426403** | **29.266096** | **35.746224** |

nDCG@10 gain **+0.176788 pp** (paired 95% CI **[+0.137194, +0.216904]**). Tables show percentages, and each evaluation includes all candidates and history lengths in its population.

[Unified MIND-small benchmark](CEP%20Research/experiments/benchmark/README.md) · [Research protocol](RESEARCH_PROTOCOL.md) · [UniTRec paper](https://aclanthology.org/2023.acl-short.100/) · [MIND paper](https://aclanthology.org/2020.acl-main.331/)
