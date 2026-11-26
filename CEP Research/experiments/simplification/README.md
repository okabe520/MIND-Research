# Independent Validation of Cold-start Popularity

This study tests the contribution of popularity to UniTRec-CEP on empty histories using a new, user-disjoint MIND-large panel. UniTRec-CE is the ablation with popularity disabled. It returns the original UniTRec ranking on empty histories and uses the same category and entity weights of 0.05 as UniTRec-CEP on non-empty histories. UniTRec-CEP applies a popularity weight of 0.15 on empty histories. A single Epoch 2 inference run supplied both scores for each candidate to all three methods.

## Panel and decision rule

A seeded draw selected 73,152 impressions from 211,548 eligible impressions on November 15. It preserved raw order, 2,762,594 candidates and all supplied histories. The 65,783 sampled users had zero overlap with the 94,057 MIND-small Train and Dev users or the 65,927 users from the earlier Large panel. All three methods used the same labels and candidate order. [Frozen protocol](protocol.json) · [Raw-archive row indices](indices.npz)

The primary endpoint was impression-macro nDCG@10. CE needed a positive improvement over UniTRec with a paired 95% lower bound above zero and two-sided p < 0.05. CE also needed lower bounds above −0.02 percentage points (pp) versus CEP overall and −0.30 pp on empty histories. The overall margin is about 10–11% of the earlier CEP gains. The empty-history margin is smaller than the 0.497 pp effect observed on Small Dev and corresponds to about 0.009 pp overall at 3% prevalence. These thresholds and the sample were fixed before the new inference run.

Intervals use 10,000 paired user-cluster bootstrap draws. Two-sided p-values use paired user-cluster sign flips. AUC, MRR and nDCG@5 are adjusted by Holm within each paired contrast. nDCG@10 is the unadjusted primary endpoint.

## Results

### All impressions

73,152 impressions (100.00%), 65,783 users.

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec | 57.533719 | 27.178578 | 28.938661 | 35.356382 |
| UniTRec-CEP | 57.780010 | 27.335521 | 29.141142 | 35.552791 |
| UniTRec-CE | 57.763550 | 27.334043 | 29.131557 | 35.546202 |

| Contrast | Metric | Difference (pp) | Paired 95% CI (pp) | p |
| --- | --- | ---: | ---: | ---: |
| CE − UniTRec | AUC | +0.229831 | [+0.205010, +0.254338] | 0.00029997 |
| CE − UniTRec | MRR | +0.155466 | [+0.116565, +0.193556] | 0.00029997 |
| CE − UniTRec | nDCG@5 | +0.192895 | [+0.147728, +0.237956] | 0.00029997 |
| CE − UniTRec | nDCG@10 | +0.189821 | [+0.150709, +0.229244] | 9.999e-05 |
| CE − CEP | AUC | -0.016460 | [-0.023516, -0.009645] | 0.00029997 |
| CE − CEP | MRR | -0.001477 | [-0.004582, +0.001741] | 0.36186 |
| CE − CEP | nDCG@5 | -0.009585 | [-0.017132, -0.002140] | 0.023798 |
| CE − CEP | nDCG@10 | -0.006589 | [-0.012851, -0.000477] | 0.031697 |

### Empty history

2,082 impressions (2.85%), 1,802 users.

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec | 53.704232 | 24.099585 | 25.707412 | 32.208446 |
| UniTRec-CEP | 54.282562 | 24.151487 | 26.044177 | 32.439964 |
| UniTRec-CE | 53.704232 | 24.099585 | 25.707412 | 32.208446 |

| Contrast | Metric | Difference (pp) | Paired 95% CI (pp) | p |
| --- | --- | ---: | ---: | ---: |
| CE − UniTRec | AUC | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − UniTRec | MRR | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − UniTRec | nDCG@5 | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − UniTRec | nDCG@10 | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − CEP | AUC | -0.578331 | [-0.819550, -0.342356] | 0.00029997 |
| CE − CEP | MRR | -0.051902 | [-0.156728, +0.059916] | 0.35906 |
| CE − CEP | nDCG@5 | -0.336765 | [-0.598725, -0.084106] | 0.020998 |
| CE − CEP | nDCG@10 | -0.231518 | [-0.449016, -0.018206] | 0.033897 |

### Non-empty history

71,070 impressions (97.15%), 63,981 users.

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| UniTRec | 57.645904 | 27.268777 | 29.033321 | 35.448600 |
| UniTRec-CEP | 57.882468 | 27.428797 | 29.231867 | 35.643982 |
| UniTRec-CE | 57.882468 | 27.428797 | 29.231867 | 35.643982 |

| Contrast | Metric | Difference (pp) | Paired 95% CI (pp) | p |
| --- | --- | ---: | ---: | ---: |
| CE − UniTRec | AUC | +0.236564 | [+0.210691, +0.262311] | 0.00029997 |
| CE − UniTRec | MRR | +0.160020 | [+0.120902, +0.201460] | 0.00029997 |
| CE − UniTRec | nDCG@5 | +0.198546 | [+0.151075, +0.246852] | 0.00029997 |
| CE − UniTRec | nDCG@10 | +0.195381 | [+0.155636, +0.236489] | 9.999e-05 |
| CE − CEP | AUC | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − CEP | MRR | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − CEP | nDCG@5 | +0.000000 | [+0.000000, +0.000000] | 1 |
| CE − CEP | nDCG@10 | +0.000000 | [+0.000000, +0.000000] | 1 |

## Decision

**UniTRec-CEP**. The nDCG@10 difference between CE and UniTRec was +0.189821 pp with a 95% interval of [+0.150709, +0.229244]. The CE minus CEP difference was -0.006589 pp with a 95% interval of [-0.012851, -0.000477]. The three adoption gates were pass for improvement over UniTRec, pass for overall non-inferiority, and fail for empty-history non-inferiority. The CE–CEP contrast did not meet the superiority criterion.

Adding Popularity on empty histories changed nDCG@10 by +0.231518 pp with a 95% interval of [+0.018206, +0.449016] and paired p = 0.033897. CE and CEP had identical scores and ranks on all non-empty histories. CE returned the original ranks on all empty histories.

## Reproduction

Run the numerical replay from the repository root after installing the [CPU requirements](../../requirements.txt):

```powershell
python "CEP Research/scripts/simplification.py" replay --out "CEP Research/experiments/simplification"
```

The panel can be regenerated with `simplification.py verify-panel --mind-dir "$mind" --out "$study"`. To regenerate branch scores, use the [checkpoint and tokenizer setup](../../README.md), then run:

```powershell
$method = (Resolve-Path './CEP Research').Path
$study = Join-Path $method 'experiments/simplification'
python "$method/scripts/predict_panel.py" --panel large --indices "$study/indices.npz" --mind-dir "$mind" --bart-dir "$bart" --output "$work/confirmation.jsonl" --resume
```

To regenerate the three-model comparison in a separate directory, copy `protocol.json` and `indices.npz` from `$study` into that directory and run `simplification.py evaluate --mind-dir "$mind" --out "$replay" --predictions "$work/confirmation.jsonl"`. [Four metrics and paired tests](metrics.json) · [Positive-rank evidence](rank_evidence.npz) · [Shared scores](unitrec_scores.npz)
