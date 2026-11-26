# Neural-Observational Value Augmentation for news recommendation

Draft manuscript · MIND-small

## Abstract

Pretrained text rankers can model semantic relevance while article-level exposure and category-affinity counts provide different evidence about clicks. NOVA adds a histogram gradient-boosting score to frozen UniTRec after standardizing the two scores within each impression. On all 73,152 official MIND-small Dev impressions, NOVA increases nDCG@10 from 43.9394% to 44.4249%, a paired gain of 0.4855 points (95% user-cluster CI [0.4168, 0.5543]). Gains concentrate in impressions with at least one clicked article unobserved during the preceding log window.

## Method and evaluation

The UniTRec backbone is the independently reproduced Epoch 2 of the pinned author implementation. GBDT uses historical CTR, article exposure count, and the candidate category and subcategory proportions in the supplied click history. Training fits the tree from prior-day statistics, and the article count table is frozen after November 13. The official Dev evaluation reranks original candidates under binary relevance and original candidate-order tie breaking. The fusion coefficient of 0.20 was selected using November 14 internal data. Earlier official Dev comparisons motivated the method family.

## Results

The four headline metrics, coupled with 12 seed fits and twelve additional robustness variants, are available with the [main result](../README.md) and [paired statistics](../experiments/validation/statistical_results.json). The 7,003 impressions with all clicked articles previously observed contributed a loss of 0.1869 pp to the aggregate. The complementary cohort contributed a gain of 0.6724 pp. The archived date checks did not establish consistently positive transfer across days. The result is about the fixed checkpoint and cohort under study.

[Methods and analysis](Mechanistic_Analysis.md) · [Comparative benchmark](../experiments/benchmark/VERIFIED_BENCHMARK_REPORT.md) · [UniTRec](https://aclanthology.org/2023.acl-short.100/) · [MIND](https://aclanthology.org/2020.acl-main.331/)
