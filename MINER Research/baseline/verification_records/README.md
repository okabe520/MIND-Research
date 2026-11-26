# Evaluation records

The MIND-small Train ZIP supplies the November 9–13 fitting partition and the November 14 holdout. The official Dev ZIP supplies the November 15 external cohort. The news tables contribute article content and metadata. Click-derived parameters use the fitting partition. Each exposure uses its supplied history, capped at the last 50 clicks, and its original candidates and labels.

| Cohort | Impressions | Candidates | Empty histories |
| --- | ---: | ---: | ---: |
| November 14 internal | 30,270 | 1,222,429 | 772 |
| November 15 official Dev | 73,152 | 2,740,998 | 2,214 |

The four scores are unweighted means over exposures. MRR averages reciprocal ranks of all clicked candidates within each exposure. nDCG uses binary click relevance and cutoffs of 5 and 10.

Internal results use raw-score AUC with average ranks for ties, and reverse NumPy ordering for MRR and nDCG. Official Dev uses descending scores and ascending original candidate position for exact ties. AUC on the resulting ordinal ranks follows the rank-file evaluator. Compare models within a common cohort and tie rule.

The verification record beside each model documents stored-score checks. Full Dev checks cover the counts and exposure IDs, finite scores, and the rank permutation for every exposure. Each published result is linked to its fixed implementation and configuration.
