# Executive summary

On the complete MIND-small official Dev set, adding GBDT Exposure at the internally selected weight of 0.20 improved frozen UniTRec Epoch 2 as follows.

| Metric | UniTRec | + GBDT Exposure | Change (pp) | Paired 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| AUC | 69.2199% | 69.6278% | +0.4079 | [+0.3597, +0.4555] |
| MRR | 33.9880% | 34.4900% | +0.5020 | [+0.4295, +0.5740] |
| nDCG@5 | 37.9766% | 38.5325% | +0.5559 | [+0.4722, +0.6373] |
| nDCG@10 | 43.9394% | 44.4249% | +0.4855 | [+0.4168, +0.5543] |

The tree adds historical article CTR and exposure support, plus coarse and fine category affinity measured from the supplied click history. Its normalized score correlates 0.305 with UniTRec's in a 100,000-candidate sample. Smoothed CTR is the strongest fitted-tree input by split gain and median substitution. It interacts most strongly with prior exposure and coarse category. In 12,453 impressions where all candidates had identical article priors and zero prior exposures, the gain was still +0.5951 pp. Differences in the tree's history-category inputs can improve ranking even without differences in article-level priors.

The local losses are real. In the 7,003 impressions where every clicked item was observed in the Nov 9–13 logs, nDCG@10 fell by 1.9526 pp. This group contributed −0.1869 pp overall. The remaining 66,149 impressions gained 0.7436 pp and contributed +0.6724 pp. Across all impressions, 114,428 clicked–unclicked pairs were corrected and 97,139 were newly reversed in the wrong direction. Unobserved clicked items gained most against observed unclicked items. These groups describe past outcomes and depend on the logged candidate mix.

Lead with the 0.20 reference result and paired user-cluster interval. Report the 12-fit average of 44.4230% nDCG@10 (sample SD 0.0049 pp) separately, along with the 24/24 positive auxiliary-model variants. Treat 44.5131% at the discovery weight of 0.30 and 44.5278% with the post-hoc cold override as exploratory results. Nov 15 helped discover the method, and earlier November dates did not show consistent gains. The study establishes improvement for this checkpoint and official Dev candidate distribution. Feature-specific causal attribution, cross-date transfer and online performance remain open.

[Full report](../../docs/Mechanistic_Analysis.md) · [Exact results](numerical_reconciliation.csv) · [Candidate examples](candidate_cases.json)
