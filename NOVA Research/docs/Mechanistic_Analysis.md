# UniTRec + GBDT Exposure
## Comprehensive mechanistic interpretation

25 November 2026 · MIND-small · Frozen UniTRec Epoch 2

## 1. Executive summary

On all **73,152 impressions and 2,740,998 candidates** in MIND-small official Dev, the internally selected 0.20 fusion increased nDCG@10 from **43.9394% to 44.4249%** for the reference GBDT fit. The paired gain was **+0.4855 percentage points** (95% user-cluster CI **[+0.4168, +0.5543]**). All four ranking metrics increased. Twelve GBDT fits gave **44.4230% ± 0.0049 pp** nDCG@10 (sample SD). All 24 seed, subset and configuration variants improved nDCG@10 with the fixed UniTRec checkpoint.

The reranker adds four structured inputs. It reads article-level impressions and clicks from closed historical logs and measures the candidate's coarse and fine category frequency in the supplied user history. The frozen text model can infer topics from titles and may absorb popularity during training. It receives neither the explicit category-frequency inputs nor the article-level count table. Test-time score correlation is moderate (sampled Spearman **0.305**). Fixed-tree probes identify smoothed CTR as the strongest driver of fitted logits, with pronounced interactions with exposure counts and category frequency. Feature importance for the fitted tree has a different estimand from incremental ranking value beyond UniTRec.

The gain is concentrated by candidate visibility. **7,003** impressions whose clicked articles were all logged in the prior window lost **1.9526 pp** nDCG@10 and contributed **−0.1869 pp** to the overall result. The other **66,149** impressions gained **0.7436 pp** and contributed **+0.6724 pp**. The largest positive AUC contribution comes from unobserved clicked candidates outranking observed unclicked candidates. This shows a change in which clicked candidates outrank unclicked competitors. It leaves open how much of the nDCG gain is attributable to each feature and whether the same pattern persists under a new logging policy or date.

Use the **0.20 reference fit with its paired interval** as the primary result and the **12-fit mean and SD** as robustness evidence. The 0.30 result (**44.5131%**) and three-signal cold-override result (**44.5278%**) are exploratory official-Dev comparisons. Earlier date checks did not establish a positive transfer effect. The claim applies to the fixed backbone, the specified candidate lists, the closed log window and the 15 November 2019 evaluation. [Numerical reconciliation](../experiments/analysis/numerical_reconciliation.csv) · [Subgroup results](../experiments/analysis/subgroups.csv)

## 2. Experimental timeline

Project execution took place on 25 November 2026. MIND event dates below are in 2019. The timeline records the order in which results informed selections.

| Milestone | Result | Timing of decision |
| --- | --- | --- |
| Author UniTRec reproduction | Official Dev 43.9394% nDCG@10; author released 43.74 | Epoch fixed on author validation before formal Dev |
| Dual-branch analysis | Dev generation 43.740%, EOS 43.726%, sum 43.939%; paired gains +0.199 and +0.213 pp | Dev diagnosis on existing checkpoint |
| Comprehensive exploration | Same-entity matched opponents −7.66 pp pairwise vs matched other opponents; 3,206 clicks | Exploratory diagnosis |
| Category and entity pilot | 44.1497% on full Dev, paired +0.210 pp [+0.165, +0.259] | Configuration locked; highlighted as highest point estimate of its locked family after Dev |
| Archive signal screen | GBDT Exposure 0.30 highest screened point estimate, 44.5131% | Exposure fusion and coefficient highlighted using Dev |
| Archive follow-up | 44.5278%, +0.0146 pp vs GBDT alone, nominal interval crosses zero | Dev-driven post-hoc |
| Internal coefficient lock | Select 0.20 by nDCG@10 in logged grid | After discovery, before the new refit official evaluation |
| Repeated GBDT validation | 24/24 Δ@10 >0 at 0.20; 12-fit mean +0.4836 pp | Same frozen model and official population |
| Paired and independent auditing | Reference +0.4855 pp, cluster 95% [+0.4168,+0.5543]; earlier dates not uniformly positive | Summarized within fixed date protocol |
| Mechanistic interpretation | Exact prior-visibility, pair and contribution accounting; frozen-tree probes | No fitting or candidate rescoring by UniTRec |

[Detailed timeline and evidence identifiers](../experiments/analysis/experimental_timeline.csv) · `Original reproduction` · `Initial branch diagnostics` · `Early checkpoint diagnostics` · `Low-cost exploration` · `Repeated validation`

## 3. Original UniTRec architecture

The reproduction starts from BART-base. A history sequence packs clicked titles into at most 1,024 tokens. The encoder input sums token, local-position and global-position embeddings. The first three layers restrict self-attention to article segments. The remaining layers use a global mask over the packed history. Let \(E(h)\) denote the encoder output. Each candidate title is decoded autoregressively (up to 64 tokens) with cross-attention to \(E(h)\). Thus a candidate receives its own contextual decoder states from the shared history encoding.

For candidate \(c\), let \(g=\frac{1}{L_c}\sum_{j\in\mathcal M_c}\log p(c_j\mid c_{<j},E(h))\), where \(\mathcal M_c\) contains the valid shifted targets and \(L_c=|\mathcal M_c|\). Larger \(g\) means lower perplexity. The discriminative score is \(d=W h_{\mathrm{EOS}}+b\) from the candidate EOS state. During training, the author applies a clamped trainable scalar to \(g\); the evaluation branch uses the unscaled \(g\). The two loss terms are separate candidate softmax negative log-likelihoods \(-\log\mathrm{softmax}(g_{\rm train})_+-\log\mathrm{softmax}(d)_+\), using one clicked candidate with four sampled negatives. The model is trained with a logical batch of 128, two epochs, AdamW at \(4\times10^{-5}\), warm-up and cosine scheduling, seed 0. Epoch 2 was selected by author AvgMetric (53.3595 vs 52.2660) from 2,500 held-out impressions. Actual 3,631 optimizer updates came from 3,634 logical batches, with three AMP skips. [Paper](https://aclanthology.org/2023.acl-short.100/) · [Pinned source](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1) · `Encoder` · `Decoder scoring` · `Training losses` · `Runtime config`

The two branch scores already complement one another. On official Dev the individual generative and EOS scores have nDCG@10 of 43.740% and 43.726%, respectively. Their original fusion gives 43.939%, with paired gains of +0.199 pp over generative alone and +0.213 pp over EOS alone. These are fixed-checkpoint score removals. The authors’ train-time ablations change the learning objective. The GBDT comparison leaves both trained branches intact. `Saved branch scores and intervals`

## 4. GBDT architecture and feature construction

Let \(V_i^{<t}\) and \(C_i^{<t}\) be impression-candidate and click counts in closed source days for article \(i\). Let \(\bar p^{<t}=\sum_i C_i^{<t}/\sum_i V_i^{<t}\). The final raw logit for four features is \(b(x)=b_0+\sum_{j=1}^{60}T_j(x)\), where fitted tree leaves already include the learning-rate scaling. The classification objective is binary log loss on candidate rows and the response is the impression click label. \(\sigma(b)\) is the classifier's probability output. Fusion uses **decision_function logits**. Calibration against future or out-of-list clicks was not assessed.

| Feature | Exact construction | Data access | Missing and boundary treatment | Overlap with titles |
| --- | --- | --- | --- | --- |
| Smoothed article CTR | \((C_i+20\bar p)/(V_i+20)\) | Closed exposure and click logs, versioned by day | \(V_i=0\) yields the pooled prior, 0.041012 on Dev | Historical item popularity may be inferable in part. Exact counts are absent from neural inputs. |
| Category frequency | Count of supplied clicked titles in candidate category divided by \(\max(1,H)\) | Supplied user history and category metadata | Zero without matching history. Latest 50 articles for fit; full supplied history for archived Dev. | Topics can be inferred from titles. The explicit category assignment and frequency carry a separate representation. |
| Subcategory frequency | Same fraction for the candidate's **category–subcategory pair** | Supplied history and nested metadata | Same history rule and empty-history behavior | Fine topics are sometimes apparent in text; metadata membership provides an explicit match. |
| Prior exposures | Raw cumulative count \(V_i\), with no log transform | Closed logs; count includes clicked and unclicked displayed candidates | 0 means unobserved in this log window | Candidate frequency from the precise prior window is not a text-model input. |

The fit uses scikit-learn 1.6.1 histogram boosting, 60 logistic boosting rounds, up to 15 leaves per tree, 100 minimum rows per leaf, learning rate 0.1, L2 leaf regularization 1, max 255 bins, all four features eligible at each split and early stopping disabled. Observed maximum tree depths range from 5 to 11, with median 7. All model inputs are numeric. No class weighting or additional sample weighting is used. Reference seed 20261120 affects the 200,000-row histogram threshold subsample. The fifth reconstructed column (previous-day CTR) belongs to a historical control and is excluded from this fit. `Feature code` · [Tree parameter record](../experiments/analysis/tree_structure.json) · [Versioned scikit-learn source](https://github.com/scikit-learn/scikit-learn/tree/1.6.1/sklearn/ensemble/_hist_gradient_boosting)

## 5. Exact mathematical fusion

Original UniTRec orders by \(\log\mathrm{softmax}(g)_i+\log\mathrm{softmax}(d)_i\). Over real arithmetic, the two log-normalizers are list constants, so this is the same order as \(U_i=g_i+d_i\). Implementation preserves the author ranks at zero weight, which also preserves floating-point tie behavior. For a list \(I\), use \(Z_I(a_i)=(a_i-\bar a_I)/\max(\operatorname{SD}_{I,\mathrm{population}}(a),10^{-6})\). The fusion is \(S_i=Z_I(U_i)+wZ_I(b_i)\) with \(w=0.20\), descending, stable on original input order for exact ties. Every candidate is normalized in its own impression. A flat feature score has no direct ranking effect. A one-SD GBDT gap contributes 0.20 score units; this is neither a probability nor a share of explained information.

For \(U_i>U_j\), a reversal occurs when \(w[Z_I(b_j)-Z_I(b_i)]>Z_I(U_i)-Z_I(U_j)\), with equality decided by the stable tie rule. The threshold explains why close decisions are easier to move, and why a large opposite tree margin can sometimes overcome a stronger neural margin. Across candidates the raw UniTRec sum had mean −9.7451 and SD 2.0923; the GBDT logit had mean −3.2206 and SD 0.4365. After list normalization, pooled SDs were 1.0000 and 0.9991. Pooled SD is descriptive; the actual coefficient acts on within-impression distances. `Author rank fusion` · `Fusion replay` · [Score distributions](../experiments/analysis/feature_diagnostics.json)

## 6. Macroscopic explanation

The language model estimates how well a title follows and matches a user's reading history. GBDT combines an item-level historical prior, its exposure support, and a metadata-level match to the user's history. A broad topical match can receive extra support even when candidate wording differs. Across the exploratory comparisons at 0.30, GBDT Exposure improves nDCG@10 by +0.574 pp, GBDT Metadata by +0.525 pp, GBDT Recent CTR by +0.523 pp, and hierarchical category frequency by +0.511 pp. Standalone Exposure GBDT nDCG@10 was 38.436%, below the other two tree controls in the archive. This supports **incremental ranking information**, since a model's standalone ordering can differ from its usefulness as an add-on. The gaps among add-ons are modest, and this archive does not isolate the contribution of exposure counts through a controlled fitted-feature ablation. `Screening rows` · `Saved control results`

## 7. Feature-level evidence

| Feature | Splits | Root splits | Gain share | Node cover (sum) | Median split threshold | Mean absolute logit change |
| --- | --- | --- | --- | --- | --- | --- |
| Smoothed CTR | 427 | 37 | 55.01% | 521,729,198 | 0.037647 | 0.5197 |
| Category frequency | 67 | 7 | 4.62% | 151,162,883 | 0.11905 | 0.1635 |
| Subcategory frequency | 87 | 13 | 29.50% | 150,518,709 | 0.096774 | 0.1290 |
| Prior exposures | 259 | 3 | 10.87% | 229,147,190 | 129 | 0.1192 |

Gain sums training improvement across split nodes. Node cover sums training rows traversing those nodes and counts the same row repeatedly across trees and depths. Threshold quartiles, depth and joint tree occurrence are available in the accompanying record. The rightmost column is the absolute logit change on 16,000 sampled Dev candidates when the named feature alone is held at its supervised-Train median. It describes the **fixed fitted function**; setting one input independently can generate combinations uncommon in the data.

| Feature | Train median | Dev median | Dev clicked mean | Dev unclicked mean | Dev zero share |
| --- | --- | --- | --- | --- | --- |
| Smoothed CTR | 0.03825 | 0.04101 | 0.04214 | 0.04064 | 0 |
| Category frequency | 0.08333 | 0.0619 | 0.1939 | 0.1304 | 0.3451 |
| Subcategory frequency | 0 | 0 | 0.07105 | 0.03076 | 0.6727 |
| Prior exposures | 6 | 0 | 126.7 | 225.7 | 0.8065 |

The model encountered a change in exposure coverage. The prior-count zero share rises from 23.83% in supervised Train to 80.65% in Dev. Of 111,383 Dev clicks, 14,673 (13.17%) occur on previously observed candidates, compared to 19.35% prior observation across all candidate rows. The unconditional average prior count is lower for clicked candidates (126.7) than for unclicked ones (225.7), while coarse and fine frequencies are higher. This is consistent with an environment where raising all frequently exposed candidates would be a poor correction.

Mixed finite differences expose the tree's non-additivity. For fixed inputs \(x\), replace coordinates \(i,j\) by their training medians. The contrast \(b(x^{ij})-b(x^i)-b(x^j)+b(x)\) averages **0.2876** in absolute logit units for CTR × prior exposure and **0.2483** for CTR × coarse category. These are the two strongest pairs of the six probes. Smoothed CTR and support are mechanically linked; the same CTR conveys different evidence at zero, small or large counts. Fixed-tree predictions show the model uses the combination, while the gain due to that interaction alone remains unidentified. [Tree summaries](../experiments/analysis/tree_structure.json) · [Conditional distributions and finite differences](../experiments/analysis/feature_diagnostics.json)

## 8. Complementary information and overlap

On a deterministic sample of 100,000 candidates, Spearman correlation with UniTRec's normalized score was **0.146** for CTR, **0.232** for coarse frequency, **0.298** for fine frequency, and **−0.028** for prior exposures. The two normalized model scores correlate at **0.305**. Candidate-level observations are nested; these are descriptive correlations, which can be driven by category and list composition. They establish partial alignment alongside substantial disagreement. They cannot recover which conceptual variables the network learned.

The exact logged counts are available only on the tree pathway. Category affinity is partly inferable from text and is represented explicitly in the tree. Entity popularity and reading activity can be reflected indirectly in scores; neither is an explicit GBDT Exposure feature. Activity and candidate list composition never enter the tree as feature columns, although the fusion's z-scores depend on the list and frequency inputs depend on the supplied history. In the **12,453 impressions with no historically observed candidate**, the item prior equals the pooled CTR and the exposure count is zero for the whole list. The **+0.5951 pp** gain there is direct evidence that variable history-category inputs can add ranking value when article-level priors are tied. Here the tree still uses the constant priors to choose branches. [Subgroup data](../experiments/analysis/subgroups.csv) · [Correlation table](../experiments/analysis/feature_diagnostics.json)

## 9. Local loss and aggregate gain

Each metric is first computed per impression, then averaged with equal impression weights. For partition \(G\), write \(\Delta=\sum_g (|g|/N)\overline{\Delta}_g\). This is exact for nDCG because the ideal DCG for each impression stays fixed when the same candidates and labels are reranked. The click-visibility split gives **−0.186927 + 0.672431 = +0.485503 pp**. Group A covers 9.57% of impressions and Group B 90.43%. Users can occur in both groups. The sign of the difference is statistically clear within each group; assignment uses evaluation labels and has no prospective routing interpretation.

AUC uses positive–negative comparisons **within the original impression**, including pairs where one article was observed and the other was unobserved. It never pairs candidates across different impressions. With \(P_i,N_i\) clicked and unclicked candidates, the gain for pair type \(t\) is \(100/N\sum_i (F_{it}-H_{it})/(P_iN_i)\), with \(F\) corrected and \(H\) newly broken pairs. Summing all four pair types recovers **+0.407907 pp**. Across both click-visibility groups, unobserved-positive versus observed-negative pairs contribute **+0.459496 pp**; observed-positive versus unobserved-negative pairs contribute **−0.386814 pp**. Both-unobserved pairs contribute +0.339634 pp and both-observed pairs contribute −0.004409 pp. Unweighted counts help describe the mechanism; they give a different estimand from impression-macro AUC.

The reference 0.20 reranking corrected **114,428** pairs and broke **97,139**. In the all-clicks-observed group it corrected 3,017 and broke 11,681; clicked candidates entered top 10 only 50 times and exited 283 times. In the majority group the top-10 entry/exit counts were 2,380/1,770. Across the full set 62,050 impressions changed some candidate rank, 10,815 switched which candidate ranked first, and 13,803/11,152 improved/worsened nDCG@10; 48,197 were unchanged on nDCG@10. Gross nDCG@10 gains were **+2.1765 pp** and gross losses **−1.6910 pp**. Rank-1 click gains/losses were 1,679/1,211. MRR and nDCG emphasize early rank corrections; AUC accounts for changes at all ranks. Their agreement reflects related changes, with distinct weighting and denominators. [Pair accounting](../experiments/analysis/auc_pairs.json) · [Ranking changes](../experiments/analysis/ranking_changes.csv)

## 10. User and candidate populations

| Partition | Group | Impressions | Users | Candidates | Clicks | Δ@10 (pp) | 95% cluster interval | Contribution (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clicked prior visibility | All observed | 7,003 | 6,638 | 243,633 | 7,311 | -1.9526 | [-2.1830, -1.7222] | -0.1869 |
| Clicked prior visibility | At least one unobserved | 66,149 | 46,178 | 2,497,365 | 104,072 | +0.7436 | [+0.6719, +0.8153] | +0.6724 |
| History length | 0 | 2,214 | 1,407 | 82,907 | 3,415 | +0.1761 | [-0.0367, +0.3888] | +0.0053 |
| History length | 1–3 | 5,315 | 4,228 | 166,663 | 6,780 | +0.1763 | [-0.0882, +0.4409] | +0.0128 |
| History length | 4–20 | 30,888 | 24,548 | 1,076,179 | 41,736 | +0.4041 | [+0.2964, +0.5119] | +0.1706 |
| History length | 21–50 | 20,372 | 13,095 | 803,687 | 31,692 | +0.5458 | [+0.4122, +0.6794] | +0.1520 |
| History length | 51+ | 14,363 | 6,722 | 611,562 | 27,760 | +0.7370 | [+0.5877, +0.8864] | +0.1447 |
| Candidate count | ≤20 | 33,849 | 27,029 | 336,047 | 38,943 | +0.4450 | [+0.3451, +0.5449] | +0.2059 |
| Candidate count | 21–50 | 20,795 | 17,934 | 687,489 | 31,912 | +0.6488 | [+0.5080, +0.7897] | +0.1844 |
| Candidate count | >50 | 18,508 | 15,963 | 1,717,462 | 40,528 | +0.3761 | [+0.2522, +0.4999] | +0.0951 |
| Candidate prior visibility | None | 12,453 | 11,067 | 105,521 | 13,871 | +0.5951 | [+0.4339, +0.7563] | +0.1013 |
| Candidate prior visibility | Mixed | 60,690 | 43,656 | 2,635,458 | 97,503 | +0.4631 | [+0.3872, +0.5390] | +0.3842 |
| Candidate prior visibility | All | 9 | 9 | 19 | 9 | +0.0000 | [+0.0000, +0.0000] | +0.0000 |
| First clicked category | foodanddrink | 4,247 | 4,007 | 175,677 | 6,849 | -2.2229 | [-2.5532, -1.8926] | -0.1291 |
| First clicked category | movies | 2,116 | 2,057 | 90,377 | 3,366 | -2.7048 | [-3.1426, -2.2669] | -0.0782 |
| First clicked category | news | 17,230 | 15,102 | 611,761 | 25,590 | +2.8695 | [+2.7262, +3.0127] | +0.6759 |
| First clicked category | sports | 18,009 | 15,514 | 580,600 | 25,984 | +0.8477 | [+0.7161, +0.9794] | +0.2087 |

History lengths 4–50 make the largest combined contribution. Histories over 50 have the largest within-group gain in this partition; this also includes the only impressions whose GBDT history input differs between the capped and uncapped protocols. Empty and 1–3 histories have small contributions and intervals containing zero. Candidate count shows a nonmonotonic association, with the 21–50 group having the largest within-group gain. The largest positive category contributions come from news and sports, while food/drink and movies make sizable negative contributions. Category groups use the first clicked candidate in source order and are descriptive, as are the hour, activity and click-count partitions. The category labels describe an observation conditioned on clicks. The candidate-visibility partition, in contrast, uses the full presented list and prior logs alone. Only nine full lists were entirely prior-observed, so their zero effect is a sparse descriptive result.

Clicked-article mean log exposure gives an additional pattern. Δ@10 goes from +0.8525 pp at zero exposure to −0.3246 pp for (0,3], −1.5908 pp for (3,6] and −3.0140 pp above 6. This uses past exposure as a visibility and historical popularity proxy; true article age, homepage distribution and browsing position are unavailable here. Group effects do not identify a causal effect of exposure or the position at which an article was served. [All four metrics, intervals and contributions for every partition](../experiments/analysis/subgroups.csv)

## 11. Statistical evidence and uncertainty

| Metric | Change (pp) | Bootstrap SE | 95% CI | 99% CI | Reported p |
| --- | --- | --- | --- | --- | --- |
| AUC | +0.4079 | 0.0245 | [+0.3597, +0.4555] | [+0.3446, +0.4702] | 0.00030 |
| MRR | +0.5020 | 0.0370 | [+0.4295, +0.5740] | [+0.4077, +0.5966] | 0.00030 |
| nDCG@5 | +0.5559 | 0.0424 | [+0.4722, +0.6373] | [+0.4429, +0.6622] | 0.00030 |
| nDCG@10 | +0.4855 | 0.0354 | [+0.4168, +0.5543] | [+0.3982, +0.5753] | 0.00010 |

The outcome is a paired per-impression metric difference. For user \(u\), store the total \(S_u\) and number of impressions \(n_u\). A bootstrap draw samples 50,000 users with replacement and computes \(\sum S_u^*/\sum n_u^*\), thereby preserving all impressions and the within-impression pair for each drawn user. Percentiles of 10,000 such ratios yield the intervals. Standard error is their sample SD. The primary half-width is about 0.069 pp, versus a +0.486 pp point estimate. Cutting draws in half changed at most 0.00135 pp across interval endpoints. Subgroup intervals use a user-cluster linearization, so their uncertainty calculation differs from the aggregate bootstrap.

The two-sided randomization test flips each user's entire summed difference with an independent fair sign and compares \(|\sum_u \epsilon_u S_u|\) to \(|\sum_u S_u|\). Under the null it assumes exchangeability of the paired outcomes at the user level. Zero of 10,000 draws exceeded the observed statistic on each metric; the plus-one correction gives \(1/10001\). Holm-adjusted secondary p-values are \(3/10001\). This is the test's Monte Carlo resolution. The analytic impression-IID SE is 0.03507 pp for nDCG@10, compared with 0.03536 pp for the user-cluster bootstrap. The linearized user-cluster 95% interval is [+0.41675, +0.55426] pp. Clustering has little numerical impact on this estimate and preserves repeated users. There are 50,000 resampling clusters, 35,174 of them single impressions. The effective information can be lower because shared articles and time affect different users, and the protocol has only one official test day. A nominal user-cluster interval does not account for official-Dev-driven method discovery. `Bootstrap and sign-flip implementation` · [Full paired interval table](../experiments/analysis/paired_intervals.csv)

## 12. Twelve-seed analysis

| GBDT seed | 0.20 nDCG@10 (%) | Change (pp) | 0.30 nDCG@10 (%) |
| --- | --- | --- | --- |
| 20261120 | 44.424910 | +0.485503 | 44.513143 |
| 20261126 | 44.416448 | +0.477041 | 44.514457 |
| 20261127 | 44.422569 | +0.483162 | 44.503796 |
| 20261128 | 44.422541 | +0.483134 | 44.509433 |
| 20261129 | 44.421561 | +0.482153 | 44.518907 |
| 20261130 | 44.422220 | +0.482812 | 44.508860 |
| 20261131 | 44.423787 | +0.484380 | 44.513696 |
| 20261132 | 44.415985 | +0.476577 | 44.503421 |
| 20261133 | 44.432721 | +0.493314 | 44.514510 |
| 20261134 | 44.422015 | +0.482608 | 44.515825 |
| 20261135 | 44.430763 | +0.491356 | 44.515939 |
| 20261136 | 44.421000 | +0.481592 | 44.524119 |

At 0.20 the distribution is +0.483636 pp mean, 0.004854 pp sample SD, +0.482973 pp median, and [+0.476577, +0.493314] pp range. All 12 gains are positive, tightly grouped, with the median close to the mean. The sample is too small to infer a distributional shape. The mean averages configurations with independent binning seeds but shared labelled source rows, temporal windows, UniTRec scores and test candidates. Seed SD measures the sensitivity of the auxiliary model; evaluation SE measures users for a fixed model. Dividing seed SD by \(\sqrt{12}\) estimates the precision of a seed mean conditional on this dataset, a much narrower quantity than performance uncertainty across dates or neural checkpoints. The crossed user-and-GBDT seed bootstrap with 2,000 draws gives roughly [+0.416,+0.551] pp at 0.20. $([Seed-level results](../experiments/analysis/seed_results.csv).Groups[1].Value) · `Crossed uncertainty`

## 13. Twenty-four-variant analysis

| Variation | Fits | Positive | Mean (pp) | Sample SD (pp) | Range (pp) |
| --- | --- | --- | --- | --- | --- |
| seed | 12 | 12 | +0.483636 | 0.004854 | +0.476577 to +0.493314 |
| resample | 6 | 6 | +0.482453 | 0.017404 | +0.458930 to +0.504655 |
| hyperparameters | 6 | 6 | +0.489354 | 0.011575 | +0.476734 to +0.509950 |

The six training-user variants sample 80% of users and recalculate the historical count tables and fitted trees. Their training populations overlap. The six configuration variants change one setting each (trees 40 or 90, leaves 7, minimum leaf 200, LR 0.05 or L2 4). This covers the inspected configuration neighborhood without treating each row as an independent test of temporal transfer. Exact same-input reconstruction and alternative ranking calculations add evidence for functional reproducibility. Together the results support stability to auxiliary training changes conditional on the original neural checkpoint and test day. $([All 24 variants](../experiments/analysis/all_variant_results.csv).Groups[1].Value) · `Run definitions`

## 14. Coefficient and result reconciliation

| Result | AUC | MRR | nDCG@5 | nDCG@10 | Δ@10 (pp) | Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| UniTRec Epoch 2 | 69.219935 | 33.987990 | 37.976605 | 43.939407 | +0.000000 | Official Dev; Epoch 2 chosen on author internal validation |
| Category + entity | 69.382422 | 34.221041 | 38.221848 | 44.149685 | +0.210277 | Locked on internal records before full comparison |
| GBDT Exposure standalone | 61.682532 | 29.790987 | 32.487566 | 38.436413 | -5.502995 | Official Dev; archive control |
| GBDT Exposure 0.30 | 69.650120 | 34.586346 | 38.609168 | 44.513143 | +0.573736 | Official Dev coefficient exploration |
| GBDT Exposure 0.30, 12-fit mean | 69.651437 | 34.591960 | 38.614481 | 44.513009 | +0.573601 | Discovery coefficient retained for sensitivity |
| GBDT Exposure 0.20, reference | 69.627842 | 34.490010 | 38.532462 | 44.424910 | +0.485503 | Locked using 476 internal Nov 14 impressions after initial Dev discovery; reference external result |
| GBDT Exposure 0.20, 12-fit mean | 69.626499 | 34.483570 | 38.520233 | 44.423043 | +0.483636 | Same 0.20 and same fixed checkpoint, official Dev |
| GBDT + category/entity + cold override | 69.647687 | 34.611101 | 38.619282 | 44.527758 | +0.588351 | Official Dev follow-up, GBDT 0.30; category/entity 0.05 each; H=0 EOS+CTR 0.15 |

The 476 Nov 14 author-holdout impressions selected 0.20 by nDCG@10 over the saved grid. Official Dev had already been used to explore the method and highlight 0.30. The narrower internal coefficient decision precedes the later refit evaluation. Archived 0.30 and reference 0.20 use identical reference raw GBDT scores, so their difference isolates the numeric weight on the fixed score arrays. At 0.20 the 12-fit mean is +0.483636 pp; the reference fit is +0.485503 pp. At 0.30 the near-identical single and 12-fit scores are distinct statistics. The historical curve shows gains across the tested grid from 0.025 to 0.75 on Nov 15, with different peaks for different metrics. The cold-override result adds a category/entity component and switches the empty-history base to EOS plus the locked CTR signal. Its extra +0.014615 pp over archived 0.30 has a paired interval crossing zero. `Lock record` · `Saved coefficient grid` · `Cold-override code`

## 15. Temporal evaluation boundaries

| Date (2019) | Weight | Impressions | Δ@10 (pp) | 95% CI |
| --- | --- | --- | --- | --- |
| Nov 11 | 0.3 | 554 | -0.1898 | [-1.1392, +0.7601] |
| Nov 11 | 0.2 | 554 | -0.3090 | [-1.0744, +0.4658] |
| Nov 12 | 0.3 | 544 | -1.0558 | [-2.0095, -0.0866] |
| Nov 12 | 0.2 | 544 | -0.8601 | [-1.6708, -0.0462] |
| Nov 13 | 0.3 | 470 | -0.1943 | [-1.1769, +0.7784] |
| Nov 13 | 0.2 | 470 | -0.1305 | [-0.9158, +0.6556] |
| Nov 14 | 0.3 | 476 | -0.3238 | [-1.4072, +0.7603] |
| Nov 14 | 0.2 | 476 | +0.0636 | [-0.8761, +1.0095] |
| Nov 15 | 0.3 | 73,152 | +0.5737 | [+0.4897, +0.6586] |
| Nov 15 | 0.2 | 73,152 | +0.4855 | [+0.4168, +0.5543] |
| Nov 15 | 0.2 | 73,152 | +0.4855 | [+0.4168, +0.5543] |
| Nov 15 | 0.3 | 73,152 | +0.5737 | [+0.4897, +0.6586] |

The first three date-forward comparisons refit the historical auxiliary using only preceding dates. The earlier internal target dates are small slices of the author holdout; official Dev is the complete following-day split. The fixed Epoch 2 neural model was trained on author training rows across the original Train dates and selected using the full author holdout. Consequently the earlier comparisons test **date-forward GBDT**, with a checkpoint shared across dates. They are not prospective full-system backtests of those dates. Closing the GBDT log at Nov 13 leaves no Nov 14 or Nov 15 clicks in the evaluation feature table. Nov 12 shows a negative change at both weights; other internal date intervals contain zero. Smaller samples, shorter source windows, neural selection and shifts in candidate mix are joint differences. The records cannot isolate their effects on transfer. The 50-article cap sensitivity demonstrates that history availability also matters. [Temporal audit records](../experiments/analysis/temporal_comparisons.csv) · `Cap comparison`

## 16. Candidate ranking examples

| Raw impression | ID | Title | Click | Rank change | CTR | Category | Subcategory | Prior exposures | UniTRec z | GBDT z | Fusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 22789 | N40094 | Baker Mayfield quick to condemn teammate Myles Garrett for brawl, attack on Mason Rudolph | 0 | 4 → 1 | 0.0410 | 0.25 | 0.25 | 0 | +1.711 | +2.094 | +2.130 |
| 22789 | N28072 | He was a member of a boy band in the 90s. Now he's an ER doctor in Dallas | 0 | 2 → 2 | 0.0943 | 0.25 | 0.00 | 169 | +1.867 | +0.814 | +2.030 |
| 22789 | N17031 | Lamar Odom is Engaged to Girlfriend Sabrina Parr -- See Her Stunning Ring! | 1 | 1 → 8 | 0.0457 | 0.00 | 0.00 | 1464 | +1.915 | -1.040 | +1.707 |
| 30016 | N19611 | Ford v Ferrari: the forgotten car at the heart of the Le Mans '66 clash | 1 | 7 → 1 | 0.0410 | 0.30 | 0.20 | 0 | +0.645 | +3.259 | +1.296 |
| 30016 | N20036 | 30 Best Black Friday Deals from Costco | 0 | 1 → 2 | 0.0646 | 0.10 | 0.00 | 194 | +1.169 | -0.371 | +1.094 |
| 30016 | N39028 | 'Velvety' Appearance of Woman's Palms Was a Sign of Lung Cancer | 0 | 2 → 4 | 0.0391 | 0.00 | 0.00 | 1 | +1.004 | -0.386 | +0.927 |

Impression 22789 illustrates the dominant harmed pair type. Relative to the clicked item, the promoted unclicked headline starts 0.204 standardized UniTRec units behind. Its tree-score advantage is 3.135 SD, adding 0.627 units after weighting. The clicked item has 1,464 prior exposures and no matching history-category frequency. The unclicked contender has no prior exposures and has 0.25 coarse and fine frequencies. The clicked candidate falls from first to eighth. This reconstructs a fitted-score reversal; the GBDT has no observation of why the user preferred that click.

Impression 30016 shows the converse correction. The clicked candidate starts 0.524 UniTRec units behind the original top candidate. Its tree advantage is 3.630 SD, adding 0.726 units and reversing the pair. It has no prior logged exposures and stronger category support than the original top candidate. At the first tree in the earlier harmed case the 0.25 fine frequency sends the promoted article right of the root threshold 0.05882, while the clicked item goes left. The exact first-tree route, leaf value and raw scores are saved for each displayed candidate. Cases are deliberately selected from high-impact switches with distinct users within each group and direction. The pair counts and subgroup means establish frequency. [Eight cases and exact tree paths](../experiments/analysis/candidate_cases.json)

## 17. Numerical discrepancy audit

| Location | Audit finding | Status |
| --- | --- | --- |
| Matched entity post-hoc paragraph | 57.127900% → 55.942690%; comparison 64.790123% → 65.247209% | Resolved |
| Validation summary nDCG@10 | Mean 44.42304337%; single refit 44.42491047%; differences +0.483636 and +0.485503 pp | Resolved |
| Archived and replayed score | 44.51314353270% vs 44.51314335485% | Resolved |
| November 14 at 0.30 | Capped versus uncapped history for the same 476 impressions | Resolved |
| November 15 at 0.30 | Archived full GBDT history versus release cap 50 | Resolved |
| Arithmetic precision and ranks | Five impressions had a rank difference at 0.30, metrics remained equal | Resolved |
| Official Dev candidate number | 2,740,998 rows, 111,383 clicks; zero duplicate candidate IDs within impressions | Verified |
| Official versus holdout label | 0.30 discovery already used official Dev labels | Resolved |
| Earlier reproduction prose on Nov 14 | 476 Nov 14 impressions belong to the author 2,500-row selection set; no author parameter fitting on these rows | Clarified |
| Cold-override result | Increment +0.014615 pp vs archived 0.30, paired nominal interval around −0.026 to +0.059 pp | Resolved |

The matched-entity discrepancy concerns the earlier category/entity enhancement and must stay separate from the Exposure claim. The raw record has 3,206 clicked candidates in 2,886 impressions. Shared-entity opponents are harder under that enhancement, with win rate 57.1279% → 55.9427% and paired interval [−1.752, −0.636] pp for the change. The matched alternative moves 64.7901% → 65.2472%, with interval [−0.034, +0.905] pp. Earlier analysis also measured a 7.66 pp base difficulty gap between those opponent groups under stricter matching. [Discrepancy register with source values](../experiments/analysis/numerical_discrepancies.csv) · `Raw matched-pair output` · `Strict matching record`

## 18. Data integrity and implementation audit

| Component | Boundary and verified treatment |
| --- | --- |
| Neural train and selection | 154,465 author Train impressions and 2,500 disjoint author holdout impressions. Epoch 2 was best and final. The Nov 14 coefficient subset is drawn from this holdout. |
| GBDT log | 126,695 source impressions from Nov 9–13, 4,621,015 source candidate observations. Nov 9 seeds historical features. Nov 10–13 contribute 4,096,486 supervised rows and 169,340 clicked rows. Each supervised date closes after feature construction for that date. |
| GBDT evaluation | November 13 close freezes both item counts and pooled CTR. A candidate visible in the source window may have received zero source clicks. The user may have clicked a different item. Present-day candidate listing, prior exposure and supplied user history are separate fields. |
| Feature availability | Candidates and the supplied history are known at scoring. Category and subcategory metadata come from the news catalog. A deployment must have prior impressions **and** clicks for CTR, stable news IDs and the same history input semantics. A zero count is specific to the available log window. |
| Eval alignment | Original impression IDs can be rewritten during author preprocessing. The validation matched original raw row contents, then verified user IDs, ordered candidate IDs, labels and offsets against author-prediction JSONL and cached arrays. This analysis also checked cached label, user, offset and rank equality. All impressions have clicked and unclicked candidates. Zero duplicate IDs within impression, no missing scores. |
| Precision and ties | Reference GBDT decision scores reconstructed bit-for-bit from the saved model and features. The fixed 0.20 replay has 26 impressions with at least one exact FP32 fusion-score tie; source order settles ties. Independent archived 0.30 FP64 verification found 22 impressions with exact ties and five impressions with any rank difference from the archived ordering, yielding identical four metrics. |
| Metrics | AUC is the within-impression pair win rate under the unique ranks, averaged over impressions. MRR is the mean reciprocal rank across all clicked items inside each impression, then averaged. Binary DCG@k uses \(1/\log_2(r+1)\) and its ideal list. Each is averaged across impressions. |
| Negative controls | The existing weight-0 replay returns exact author ranks. Cached within-list permutation and same-size shifted-impression scores yield nDCG@10 43.2400% and 43.2110% at the archived test setting, below the unmodified baseline. Useful ranking evidence requires the signal to match candidates. |

`Alignment and daily counts` · `Candidate reconstruction and date rules` · `Independent replay` · `Archived rank metrics` · $([Current diagnostic totals](../experiments/analysis/diagnostic_summary.json).Groups[1].Value)

## 19. Position in related research

PP-Rec combines personalized interest with time-aware popularity derived from content, freshness and near-real-time CTR, and also addresses popularity in the user encoder. It is the closest conceptual comparator for the separate article-prior pathway. The present system uses closed-day log features and a tabular additive stage with a frozen generative/discriminative backbone. The Facebook click-prediction study uses boosted-tree transformations alongside logistic modeling, a precedent for complementary piecewise functions and simpler click-scoring components. Exposure-debiasing work such as Recommendations as Treatments addresses policy-biased observation under explicit treatment assumptions. Here counts are predictive covariates; no exposure propensities or randomized serving logs were available. The work therefore estimates an offline ranking effect on an existing candidate distribution. [PP-Rec](https://aclanthology.org/2021.acl-long.424/) · [He et al., click prediction](https://doi.org/10.1145/2648584.2648589) · [Schnabel et al., Recommendations as Treatments](https://proceedings.mlr.press/v48/schnabel16.html)

The literature search also covered news systems combining content and popularity, including CPJN and popularity prediction with semantic retrieval. These overlap the general idea of hybrid statistical and textual signals. The evidence reviewed did not locate this exact four-feature, fixed-Epoch-2 UniTRec construction with within-list standardized score fusion and visibility-stratified accounting. This is a scoped literature finding, not an exhaustive priority claim. The concrete contribution is the reproducible comparison and explanation of where a simple auxiliary rank signal helped and harmed under a fixed evaluation. [CPJN](https://www.sciencedirect.com/science/article/pii/S0893608025000565) · [Popularity prediction with semantic retrieval](https://www.sciencedirect.com/science/article/abs/pii/S0957417424001738) · [MIND data paper](https://aclanthology.org/2020.acl-main.331/)

## 20. Unified information flow

1. The logged data provide candidate titles, historical clicks, metadata and prior platform exposure. The neural pathway reads text and supplied history, retaining token-level interactions and generating two contextual scores.
2. The tabular pathway collapses historical behavior to article priors and user-category frequencies, discarding token order and wording. CTR–support and CTR–category interaction show that the tabular pathway uses joint evidence.
3. Per-impression standardization preserves each branch's ordering and removes absolute score offsets and scale. The weighted score sum creates reversals wherever opposing margins cross the fixed threshold.
4. The ranked output has a net increase in top-10 clicked candidates and correctly ordered pairs. The biggest visibility-specific pair correction favors unobserved clicked candidates against logged unclicked candidates. The opposite case contributes much of the harm. The prevalence and effect of both cases determine the observed aggregate gain.

![Information flow](../experiments/analysis/12_information_flow.png)

## 21. Remaining uncertainties

- **Feature attribution to metric gains.** Tree gain and fixed-input perturbations show how the current tree computes its scores. They cannot assign \(\Delta\mathrm{nDCG}\) uniquely among CTR, counts, category and their interactions. Clarifying that question would require matched feature ablation or a design separating correlated features.
- **Meaning of popularity and novelty.** An article unobserved in five prior sample days might have been shown elsewhere or before the log window. Publication times and exposure propensities are unavailable. Subgroup labels defined using clicked articles describe errors after the fact.
- **Temporal transfer and policy shifts.** The fixed Nov 15 estimate is precise across clustered users. The existing earlier slices do not show a consistently positive effect. One external day supports neither between-date uncertainty nor serving-policy effects.
- **Backbone variability and calibration.** The robustness runs vary only the GBDT. Neural checkpoint variability, probability reliability and online CTR lift are unresolved. The rank metrics provide evidence for ranking quality alone.
- **Mechanism behind category-specific heterogeneity.** The category and prior-visibility partitions overlap. Their descriptive differences could reflect time, article mix, candidate difficulty or baseline margins. Independent article/topic or date samples are needed to distinguish these contributions.

## 22. Scientific conclusion

A fixed text recommender benefited from a low-dimensional structured score on official Dev. The measured mechanism is selective reranking: historical exposure support and exact category frequencies give the fitted tree a partially distinct set of margins, and the fixed fusion changes which positive candidates outrank their competitors. The benefit in impressions with at least one click on an article unobserved in the preceding log window outweighed the loss where all clicked articles were previously observed. The fitted-tree probes, pair accounting, user-cluster intervals and repeated auxiliary fits support that conclusion on this MIND-small protocol. The same records support a conditional, date-specific claim about incremental ranking information.

## Figures and calculation files


[Analysis records](../experiments/analysis/) · [Workflow](../README.md)
