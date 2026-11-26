# CEP weight sensitivity and factorial ablation

**Final weights: Category 0.05, Entity 0.05, Popularity 0.15.** The only candidate from Train validation raised Small Dev nDCG@10 by 0.01944 percentage points (pp), with a paired 95% interval of [−0.00690, +0.04485] and p = 0.1454. The frozen rule retained A. The factorial study found consistent incremental gains from category and entity matching. Click popularity reduced nDCG@10 for empty histories on Small Dev and had an uncertain effect on the existing Large panel.

## Train-only weight search

The [earlier method comparison](../selection/optimized_validation_leaderboard.csv) tested 44 CEP-family records under the two-day lag. The category/entity weights were tied together, with total weight 0.00–0.50 in steps of 0.025. The records came from two equal-ratio seed specifications and share numerical settings. The combined cold-start weight was fixed at 0.15. Separate short-history popularity experiments also scanned 0.00–0.50 in steps of 0.025 across different history limits and base scores. The earlier selection chose CEP by date-outer nDCG@10 across 2,500 impressions and chose the fixed weights by pooled nDCG@10. The secondary 1,490-impression subset provided context. [Earlier trial configurations](../selection/all_validation_trials.csv) · [Earlier selection protocol](../../configs/validation_protocol.json)

This search tested **2,704 Category × Entity pairs** and **109 Popularity values**. The first grid used 0.00–0.40 at 0.01 resolution with extra points at 0.025 and 0.075 and a sparse extension through 8.00. The second used 0.00–1.00 at 0.01 resolution plus additional points through 8.00. Both scoring branches contribute additively to the full impression-macro objective because they act on disjoint impressions. All 2,500 author-holdout impressions entered selection. There were 2,396 users, 2,450 non-empty histories, and 50 empty histories. Only 43 empty-history impressions had legal click logs at the two-day cutoff. The other seven used the original ranks. Historical counters exclude the complete author holdout. Candidate-aligned scores from the frozen Epoch 2 checkpoint were reused, and A matched the previous saved per-impression metrics exactly.

| Train result | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Original UniTRec | 76.88969 | 41.63312 | 45.81684 | 51.44901 |
| Fixed A (0.05, 0.05, 0.15) | 77.08328 | 41.96694 | 46.10586 | 51.69118 |
| Fixed B (0.06, 0.075, 0.15) | 77.05490 | 41.95720 | 46.04406 | 51.74392 |
| Date-outer recalibration of the search | 77.05903 | 41.81883 | 45.90995 | 51.56490 |

B gained **0.05274 pp** on the pooled selection objective. Recalibrating in each of six outer date folds, with all outer-date users excluded from inner selection, lost **0.12628 pp** versus fixed A on the same pooled population. Only November 10 improved over A, and the fold-selected cold weight ranged from 0.03 to 0.64. The date-outer row measures the search procedure. B was picked using the full holdout. Five tested Category/Entity pairs were within 0.05 pp of the best non-empty score, with Category in 0.06–0.11 and Entity in 0.04–0.075. On eligible empty histories, weight 0.15 led, and 0.16–0.18 were within 0.05 pp. The small cold-start calibration sample and the date-outer results indicate limited weight stability. [Search summary](train_summary.json) · [Date folds](date_outer.csv) · [Category/entity grid](category_entity_surface.csv) · [Popularity grid](popularity_surface.csv)

![Train-only CEP weight sensitivity](figures/weight_sensitivity.png)

## Frozen comparison on MIND-small Dev

The [candidate and decision rules](candidate_freeze.json) were saved before formal evaluation. The original candidate order, labels, scoring branches, standardization, and tie-breaking were used for all 73,152 impressions from 50,000 users. The primary adoption gate required a positive B−A nDCG@10 difference, a paired interval strictly above zero and two-sided p < 0.05 on each panel in order. The Small gate did not pass. Large was used for the factorial study of A.

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Original UniTRec | 69.219935 | 33.987990 | 37.976605 | 43.939408 |
| A | 69.364929 | 34.209752 | 38.201968 | 44.134652 |
| B | 69.387788 | 34.226883 | 38.223110 | 44.154095 |

| Metric | B−A (pp) | Paired 95% CI (pp) | p used for interpretation |
| --- | ---: | ---: | ---: |
| AUC | +0.02286 | [+0.01035, +0.03514] | 0.00090 |
| MRR | +0.01713 | [−0.01244, +0.04555] | 0.36416 |
| nDCG@5 | +0.02114 | [−0.01007, +0.05175] | 0.36416 |
| nDCG@10 | +0.01944 | [−0.00690, +0.04485] | 0.14539 |

The secondary metrics use Holm correction within each comparison. The primary test is unadjusted. Intervals are percentile intervals from 10,000 paired user-cluster draws. The two-sided tests use paired cluster sign flips. [Full paired comparison](small_comparison.json) · [Final configuration decision](decision.json)

## Factorial ablation

All eight variants use the same Epoch 2 checkpoint and evaluation rows. An inactive signal has weight zero, and any remaining signals retain A's weights. Both cohorts have 73,152 impressions. The Large panel contains 65,927 users. The earlier use of Small Dev and the Large panel is documented in the [evaluation protocol](../../docs/Method.md). The ablation results describe effects at the frozen weights on these cohorts.

| Variant | Small AUC | Small MRR | Small nDCG@5 | Small nDCG@10 | Large AUC | Large MRR | Large nDCG@5 | Large nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UniTRec | 69.219935 | 33.987990 | 37.976605 | 43.939408 | 57.640919 | 27.264539 | 29.077948 | 35.569436 |
| C | 69.341019 | 34.146560 | 38.145372 | 44.083503 | 57.796146 | 27.369021 | 29.181675 | 35.680627 |
| E | 69.260404 | 34.044297 | 38.037849 | 44.004677 | 57.700844 | 27.325840 | 29.152993 | 35.640946 |
| P | 69.202443 | 33.976702 | 37.956725 | 43.924374 | 57.656347 | 27.265872 | 29.084084 | 35.571736 |
| CE | 69.382422 | 34.221041 | 38.221848 | 44.149685 | 57.854658 | 27.425071 | 29.259961 | 35.743923 |
| CP | 69.323526 | 34.135272 | 38.125492 | 44.068470 | 57.811574 | 27.370353 | 29.187810 | 35.682927 |
| EP | 69.242911 | 34.033009 | 38.017969 | 43.989644 | 57.716272 | 27.327172 | 29.159128 | 35.643246 |
| CEP | 69.364929 | 34.209752 | 38.201968 | 44.134652 | 57.870086 | 27.426403 | 29.266096 | 35.746224 |

[Small subgroup metrics](small_factorial_metrics.csv) · [Large subgroup metrics](large_factorial_metrics.csv) · [Small paired contrasts](small_factorial_paired.csv) · [Large paired contrasts](large_factorial_paired.csv)

![All factorial combinations and incremental contributions](figures/factorial_ablation.png)

## Mechanism

| nDCG@10 effect (pp) | Small paired estimate [95% CI] | Large paired estimate [95% CI] |
| --- | ---: | ---: |
| Category alone | +0.1441 [+0.1089, +0.1783] | +0.1112 [+0.0801, +0.1425] |
| Category given E + P | +0.1450 [+0.1102, +0.1786] | +0.1030 [+0.0731, +0.1335] |
| Entity alone | +0.0653 [+0.0323, +0.0984] | +0.0715 [+0.0433, +0.0990] |
| Entity given C + P | +0.0662 [+0.0336, +0.0988] | +0.0633 [+0.0358, +0.0903] |
| Popularity alone or given C + E | −0.0150 [−0.0209, −0.0091] | +0.0023 [−0.0032, +0.0080] |
| Category × Entity, non-empty histories | +0.0009 [−0.0255, +0.0276] | −0.0085 [−0.0320, +0.0151] |

Category supplies the largest individual point gain in both panels. Entity adds a smaller, positive gain both on its own and after Category and Popularity are present. The interaction `M(CE) − M(C) − M(E) + M(U)` is close to zero, with p = 0.948 on Small and 0.482 on Large in the non-empty group. The gains are consistent with approximately additive contributions at these weights.

Popularity changes only the empty-history branch. On Small, the 2,214 empty-history impressions (3.03%) fell by **0.4967 pp** [−0.6818, −0.2992]. On Large, the corresponding 2,253 impressions (3.08%) gained **0.0747 pp** [−0.1033, +0.2587]. Weighting the branch changes by impression count gives the full CEP gain exactly up to rounding. On Small, the non-empty branch contributes +0.21028 pp and the empty branch −0.01503 pp, giving +0.19524 pp. On Large, the two contributions are +0.17449 pp and +0.00230 pp, giving +0.17679 pp. The factorial outputs also verify identical per-impression metrics for variants that have the same active branch.

![Effects by history presence and C by E interaction](figures/branch_and_interaction.png)

The largest CE gains appeared at supplied history lengths **6–10** (+0.291 pp Small, +0.268 pp Large) and **above 50** (+0.305 and +0.301 pp). At **1–5** the point estimates were weaker (+0.106 and +0.047 pp). The paired Small sign-flip p-value at 1–5 was 0.052. The analysis uses the original supplied length for grouping. The scorer still reads only the latest 50 articles. The pattern across groups is descriptive, with nominal intervals for each contrast. No subgroup was used to change the final weights.

![Category and entity contributions by supplied history length](figures/history_length.png)

## Reproduction

From the repository root with the [CEP dependencies and archives](../../README.md#2-rebuild-cep-scores):

```powershell
$cep = (Resolve-Path './CEP Research').Path
$published = Join-Path $cep 'experiments/weight_analysis'
$out = Join-Path $cep 'work/weight_analysis'
$mind = Join-Path $cep 'work/mind'
python "$cep/scripts/weight_analysis.py" search --validation-inputs "$published/validation_inputs.npz" --output "$out"
python "$cep/scripts/weight_analysis.py" confirm --mind-dir "$mind" --output "$out"
python "$cep/scripts/cep_factorial.py" --mind-dir "$mind" --output "$out"
python -m pip install matplotlib==3.9.2
python "$cep/scripts/plot_weight_analysis.py" --results "$out" --output "$out/figures"
```

Use a fresh output directory for each complete replay. The released Train-only cache contains the ordered labels, frozen scores and derived signals with anonymous user clusters. Recreate it with `weight_analysis.py build-validation --mind-dir "$mind" --predictions "<internal Epoch 2 exposures.jsonl>" --output "$out"` using the original author's 2,500-row holdout and the saved Epoch 2 prediction export. The command checks candidate and label order against MIND-small Train. Factorial evidence contains per-impression metrics for all eight combinations, supplied history lengths, and anonymous user clusters.
