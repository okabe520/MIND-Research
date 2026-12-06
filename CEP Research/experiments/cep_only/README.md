# Supplementary experiment: CEP Only

CEP Only trailed UniTRec across all four metrics on all three cohorts. Adding the same signals to the frozen UniTRec ranker improved every metric in each cohort. The paired intervals for both comparisons were above zero throughout.

CEP Only uses $0.05 Z(C)+0.05 Z(E)$ with a supplied history and $0.15 Z(P)$ with an empty history. The frozen signal definitions, history limit, click cutoff, within-impression normalization, and weights are reused. Exact ties follow source candidate order, including impressions where every CEP Only score is equal.

Both frozen reference methods reproduced their saved positive ranks and all four aggregate metrics before comparison. Each cohort contains 73,152 impressions. The evaluation uses the full original candidate lists, with impression-macro metrics on a 0–100 scale.

| Evaluation set | Method | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Small Test | CEP Only | 60.2717 | 27.9545 | 30.0367 | 36.2025 |
| Small Test | UniTRec | 69.2199 | 33.9880 | 37.9766 | 43.9394 |
| Small Test | UniTRec-CEP | 69.3649 | 34.2098 | 38.2020 | 44.1347 |
| Large Panel 1 | CEP Only | 56.0012 | 25.4807 | 26.9925 | 33.1099 |
| Large Panel 1 | UniTRec | 57.6409 | 27.2645 | 29.0779 | 35.5694 |
| Large Panel 1 | UniTRec-CEP | 57.8701 | 27.4264 | 29.2661 | 35.7462 |
| Large Panel 2 | CEP Only | 56.2101 | 25.4995 | 27.0465 | 33.0138 |
| Large Panel 2 | UniTRec | 57.5337 | 27.1786 | 28.9387 | 35.3564 |
| Large Panel 2 | UniTRec-CEP | 57.7800 | 27.3355 | 29.1411 | 35.5528 |

## Paired comparisons

Differences are in percentage points. Intervals use 10,000 paired user-cluster bootstrap draws. The final column shows two-sided cluster sign-flip p-values with Holm adjustment for AUC, MRR, and nDCG@5 within each contrast.

| Evaluation set | Contrast | Metric | Difference (pp) | Paired 95% CI (pp) | p |
| --- | --- | --- | ---: | --- | ---: |
| Small Test | UniTRec minus CEP Only | AUC | +8.9482 | [+8.6970, +9.2001] | 0.00029997 |
| Small Test | UniTRec minus CEP Only | MRR | +6.0335 | [+5.8071, +6.2629] | 0.00029997 |
| Small Test | UniTRec minus CEP Only | nDCG@5 | +7.9399 | [+7.6847, +8.1973] | 0.00029997 |
| Small Test | UniTRec minus CEP Only | nDCG@10 | +7.7369 | [+7.5123, +7.9656] | 9.999e-05 |
| Small Test | UniTRec-CEP minus UniTRec | AUC | +0.1450 | [+0.1196, +0.1700] | 0.00029997 |
| Small Test | UniTRec-CEP minus UniTRec | MRR | +0.2218 | [+0.1736, +0.2718] | 0.00029997 |
| Small Test | UniTRec-CEP minus UniTRec | nDCG@5 | +0.2254 | [+0.1706, +0.2808] | 0.00029997 |
| Small Test | UniTRec-CEP minus UniTRec | nDCG@10 | +0.1952 | [+0.1498, +0.2411] | 9.999e-05 |
| Small Test | UniTRec-CEP minus CEP Only | AUC | +9.0932 | [+8.8488, +9.3362] | 0.00029997 |
| Small Test | UniTRec-CEP minus CEP Only | MRR | +6.2553 | [+6.0381, +6.4762] | 0.00029997 |
| Small Test | UniTRec-CEP minus CEP Only | nDCG@5 | +8.1653 | [+7.9208, +8.4152] | 0.00029997 |
| Small Test | UniTRec-CEP minus CEP Only | nDCG@10 | +7.9321 | [+7.7177, +8.1472] | 9.999e-05 |
| Large Panel 1 | UniTRec minus CEP Only | AUC | +1.6397 | [+1.3687, +1.9127] | 0.00029997 |
| Large Panel 1 | UniTRec minus CEP Only | MRR | +1.7839 | [+1.5671, +2.0017] | 0.00029997 |
| Large Panel 1 | UniTRec minus CEP Only | nDCG@5 | +2.0854 | [+1.8320, +2.3391] | 0.00029997 |
| Large Panel 1 | UniTRec minus CEP Only | nDCG@10 | +2.4596 | [+2.2370, +2.6854] | 9.999e-05 |
| Large Panel 1 | UniTRec-CEP minus UniTRec | AUC | +0.2292 | [+0.2027, +0.2552] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus UniTRec | MRR | +0.1619 | [+0.1215, +0.2028] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus UniTRec | nDCG@5 | +0.1881 | [+0.1405, +0.2350] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus UniTRec | nDCG@10 | +0.1768 | [+0.1372, +0.2169] | 9.999e-05 |
| Large Panel 1 | UniTRec-CEP minus CEP Only | AUC | +1.8689 | [+1.6045, +2.1351] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus CEP Only | MRR | +1.9457 | [+1.7335, +2.1567] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus CEP Only | nDCG@5 | +2.2736 | [+2.0275, +2.5213] | 0.00029997 |
| Large Panel 1 | UniTRec-CEP minus CEP Only | nDCG@10 | +2.6363 | [+2.4190, +2.8575] | 9.999e-05 |
| Large Panel 2 | UniTRec minus CEP Only | AUC | +1.3236 | [+1.0495, +1.6012] | 0.00029997 |
| Large Panel 2 | UniTRec minus CEP Only | MRR | +1.6790 | [+1.4626, +1.8948] | 0.00029997 |
| Large Panel 2 | UniTRec minus CEP Only | nDCG@5 | +1.8921 | [+1.6420, +2.1505] | 0.00029997 |
| Large Panel 2 | UniTRec minus CEP Only | nDCG@10 | +2.3426 | [+2.1169, +2.5656] | 9.999e-05 |
| Large Panel 2 | UniTRec-CEP minus UniTRec | AUC | +0.2463 | [+0.2204, +0.2718] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus UniTRec | MRR | +0.1569 | [+0.1177, +0.1952] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus UniTRec | nDCG@5 | +0.2025 | [+0.1574, +0.2487] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus UniTRec | nDCG@10 | +0.1964 | [+0.1568, +0.2359] | 9.999e-05 |
| Large Panel 2 | UniTRec-CEP minus CEP Only | AUC | +1.5699 | [+1.3030, +1.8397] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus CEP Only | MRR | +1.8360 | [+1.6269, +2.0454] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus CEP Only | nDCG@5 | +2.0946 | [+1.8519, +2.3438] | 0.00029997 |
| Large Panel 2 | UniTRec-CEP minus CEP Only | nDCG@10 | +2.5390 | [+2.3206, +2.7562] | 9.999e-05 |

## CEP Only score ties

- Small Test: 1,912 impressions (2.61%) had identical CEP Only scores for all candidates.
- Large Panel 1: 2,009 impressions (2.75%) had identical CEP Only scores for all candidates.
- Large Panel 2: 2,164 impressions (2.96%) had identical CEP Only scores for all candidates.

## Reproduction

Run the supplementary evaluator against the existing project checkout and the original archives.

~~~powershell
python "CEP Research/experiments/cep_only/evaluate.py" --project "CEP Research" --small-dir "<MIND-small archive directory>" --large-dev "<path to MINDlarge_dev.zip>"
~~~

[Exact values and paired statistics](results.json)
