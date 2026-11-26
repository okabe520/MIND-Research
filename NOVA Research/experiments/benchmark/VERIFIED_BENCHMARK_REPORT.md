# MIND-small verified benchmark
## Official Dev examination and protocol-equivalent results

**25 November 2026**

**UniTRec + GBDT Exposure ranks first among 24 directly verified configurations and first among 26 configurations with direct or source-verified evidence.** The fixed reference scored **44.424910% nDCG@10** on the complete official Dev. Its 12-fit GBDT mean was **44.423043%**. The closest direct comparator is the original UniTRec reproduction at **43.939407%**, a paired gain of **+0.485503 pp** with 95% CI **[+0.4168, +0.5543]**. The highest distinct external published method admitted here is DIGAT at **43.39%**.

CAST-Rec's **54.19%** comes from an evaluation built on a filtered 1,809-user Small subset. ONCE's **44.48%** uses GPT-generated task inputs and its exact examination still needs to be linked to its score. IP2's **44.42%** uses a minimum history and cannot establish a tie. PCRec's **44.17%** has public code, but the paper-run selector and raw-score ties remain unresolved.

The directly verified collection includes project implementations and controlled variants. The project repository is private. The leaderboard identifies independently public author code separately from project-local implementations. Official Dev informed the earlier discovery of the GBDT family. Model-level claims are scoped to the audited set and the fixed November 15 examination.

## A. Directly verified results

| Rank | Method | AUC | MRR | nDCG@5 | nDCG@10 | Class |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | UniTRec + GBDT Exposure | 69.6278 | 34.4900 | 38.5325 | 44.4249 | A1 |
| 2 | UniTRec Epoch 2 | 69.2199 | 33.9880 | 37.9766 | 43.9394 | A1 |
| 3 | MINER Full BERT, K=1 | 67.8564 | 33.3135 | 36.7419 | 42.7808 | A1 |
| 4 | MINER Full BERT, K=32 Full | 67.9013 | 33.2380 | 36.7364 | 42.7415 | A1 |
| 5 | MINER Full BERT, K=32 Shared | 67.8931 | 33.2313 | 36.7301 | 42.7348 | A1 |
| 6 | MINER BERT last 2, K=1 | 65.6269 | 31.2026 | 34.3097 | 40.5857 | A1 |
| 7 | MINER BERT last 2, K=32 Shared | 65.0824 | 30.5692 | 33.5550 | 39.9313 | A1 |
| 8 | MINER BERT last 2, K=32 Full | 65.0853 | 30.5665 | 33.5551 | 39.9293 | A1 |
| 9 | Local HieRec variant | 63.9509 | 30.6971 | 33.5513 | 39.8551 | A1 |
| 10 | GBDT with previous-day CTR | 62.0641 | 29.8879 | 32.5197 | 38.4955 | A1 |
| 11 | Metadata GBDT | 61.8326 | 29.8316 | 32.4636 | 38.4184 | A1 |
| 12 | Hierarchical category frequency | 61.6974 | 29.7912 | 32.4379 | 38.4127 | A1 |
| 13 | GBDT with exposure count | 61.5836 | 29.7373 | 32.4315 | 38.3677 | A1 |
| 14 | Metadata logistic regression | 62.3963 | 29.7742 | 32.2389 | 38.3579 | A1 |
| 15 | Subcategory frequency | 60.2962 | 29.3031 | 31.8646 | 37.7772 | A1 |
| 16 | Category frequency | 59.6830 | 27.1584 | 29.0886 | 35.3493 | A1 |
| 17 | Title TF-IDF cosine | 55.5074 | 26.4261 | 27.8703 | 34.0845 | A1 |
| 18 | Frozen BERT title cosine | 55.1846 | 24.8537 | 26.2454 | 32.1076 | A1 |
| 19 | Smoothed article CTR | 52.3078 | 22.2906 | 22.8022 | 29.3212 | A1 |
| 20 | UserKNN | 49.9534 | 21.8864 | 22.4223 | 28.6816 | A1 |
| 21 | ItemKNN | 49.8596 | 21.7609 | 22.2393 | 28.5059 | A1 |
| 22 | Time-decayed popularity | 49.7322 | 21.4586 | 21.6702 | 28.0021 | A1 |
| 23 | Cornac BPR | 49.9227 | 21.3912 | 21.6233 | 27.9481 | A1 |
| 24 | Click popularity | 49.7061 | 21.3619 | 21.5827 | 27.9107 | A1 |

Canonical replay checked all **73,152 impressions, 50,000 users, 2,740,998 candidates and 111,383 clicked observations**. It retained **2,214** empty histories and **21,085** multi-click impressions. The UniTRec JSONL was matched to raw candidates and labels. Local baseline view metadata were joined to the raw rows, then independently recomputed ranks were checked against the archived submission for every slot. MINER's stored integer article indices were explicitly translated using its model-input vocabulary and verified against the raw IDs. Its canonical stable tie policy accounts for small differences from the prior MINER tables. For the full-BERT K=1 variant, the archived nDCG@10 42.7573% becomes 42.7808% under canonical scoring. [Evaluation protocol](REFERENCE_EVALUATION_PROTOCOL.md) · [Direct leaderboard](DIRECTLY_VERIFIED_LEADERBOARD.csv) · $([Canonical numerical record](canonical_metrics.json).Groups[1].Value)

## B. Direct and source-verified published results

| Rank | Method | AUC | MRR | nDCG@5 | nDCG@10 | Class |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | UniTRec + GBDT Exposure | 69.6278 | 34.4900 | 38.5325 | 44.4249 | A1 |
| 2 | UniTRec Epoch 2 | 69.2199 | 33.9880 | 37.9766 | 43.9394 | A1 |
| 3 | UniTRec paper | — | 33.7600 | 37.6300 | 43.7400 | A2 |
| 4 | DIGAT | 68.7700 | 33.4600 | 37.1400 | 43.3900 | A2 |
| 5 | MINER Full BERT, K=1 | 67.8564 | 33.3135 | 36.7419 | 42.7808 | A1 |
| 6 | MINER Full BERT, K=32 Full | 67.9013 | 33.2380 | 36.7364 | 42.7415 | A1 |
| 7 | MINER Full BERT, K=32 Shared | 67.8931 | 33.2313 | 36.7301 | 42.7348 | A1 |
| 8 | MINER BERT last 2, K=1 | 65.6269 | 31.2026 | 34.3097 | 40.5857 | A1 |
| 9 | MINER BERT last 2, K=32 Shared | 65.0824 | 30.5692 | 33.5550 | 39.9313 | A1 |
| 10 | MINER BERT last 2, K=32 Full | 65.0853 | 30.5665 | 33.5551 | 39.9293 | A1 |
| 11 | Local HieRec variant | 63.9509 | 30.6971 | 33.5513 | 39.8551 | A1 |
| 12 | GBDT with previous-day CTR | 62.0641 | 29.8879 | 32.5197 | 38.4955 | A1 |
| 13 | Metadata GBDT | 61.8326 | 29.8316 | 32.4636 | 38.4184 | A1 |
| 14 | Hierarchical category frequency | 61.6974 | 29.7912 | 32.4379 | 38.4127 | A1 |
| 15 | GBDT with exposure count | 61.5836 | 29.7373 | 32.4315 | 38.3677 | A1 |
| 16 | Metadata logistic regression | 62.3963 | 29.7742 | 32.2389 | 38.3579 | A1 |
| 17 | Subcategory frequency | 60.2962 | 29.3031 | 31.8646 | 37.7772 | A1 |
| 18 | Category frequency | 59.6830 | 27.1584 | 29.0886 | 35.3493 | A1 |
| 19 | Title TF-IDF cosine | 55.5074 | 26.4261 | 27.8703 | 34.0845 | A1 |
| 20 | Frozen BERT title cosine | 55.1846 | 24.8537 | 26.2454 | 32.1076 | A1 |
| 21 | Smoothed article CTR | 52.3078 | 22.2906 | 22.8022 | 29.3212 | A1 |
| 22 | UserKNN | 49.9534 | 21.8864 | 22.4223 | 28.6816 | A1 |
| 23 | ItemKNN | 49.8596 | 21.7609 | 22.2393 | 28.5059 | A1 |
| 24 | Time-decayed popularity | 49.7322 | 21.4586 | 21.6702 | 28.0021 | A1 |
| 25 | Cornac BPR | 49.9227 | 21.3912 | 21.6233 | 27.9481 | A1 |
| 26 | Click popularity | 49.7061 | 21.3619 | 21.5827 | 27.9107 | A1 |

The additional published rows use public author implementations with source support for the canonical examination and metric path. DIGAT's prep copies Small Dev to the test path, the corpus pads history and flattens original candidate slots, the scoring utility carries candidate positions into stable sorting, and evaluation reads unique ordinal ranks. Its published Small aggregate is a ten-run figure. No paired result is available for that aggregate or the UniTRec author aggregate. Different independent checkpoints of the same architecture remain named separately. [Broader leaderboard](SOURCE_VERIFIED_LEADERBOARD.csv) · [DIGAT paper](https://aclanthology.org/2022.findings-emnlp.491/) · [UniTRec paper](https://aclanthology.org/2023.acl-short.100/)

## C. High scores without an eligible direct comparison

| Method | nDCG@10 | Class | Decisive evidence |
| --- | --- | --- | --- |
| CAST-Rec | 54.1900 | C | Vicuna-13B row. Preprocessed Small has 1,809 users, 12,668 items and 37,801 interactions, versus 50,000 users in the canonical Dev alone. The baselines reported in that table share this alternative task. |
| TCCM original | 53.6100 | C | Paper Table 1 MIND row. Published preprocessing and time buckets discard candidates without entities and impressions without both labels. Shared behavior and current-bucket counts introduce a different temporal access regime. Small identity is not established. |
| MIND official competition | 49.7900 | E | Blinded official competition Test, distinct from labelled MIND-small Dev. |
| ONCE hybrid GPT | 44.4800 | D | Higher separately reported combination depends on GPT-generated task assets; exact combination's runnable artifact and exam identity not established. |
| IP2 | 44.4200 | C | Paper Small row uses minimum history five; public code has an explicit empty-history skip and does not establish that exact paper threshold. Published 44.42 shares our rounded hundredth but the filtered population makes a tie claim invalid. |
| Prompt4NR ensemble | 44.3300 | C | Three prompt scores in main comparison. H=0 filtered; released data audit counts 70,938 impressions and 2,658,091 candidates. Best cited single template 44.00 belongs to same filtered protocol. |
| TAMs CAUM | 44.2600 | D | Three-seed CAUM + frozen Qwen2.5-7B-Instruct mean. Paper names official train/validation/test without resolving Small test membership or independent early stopping. No full task implementation or raw predictions located. |
| PNR-LLM | 44.2300 | D | Public framework backport does not establish the original generated-data recipe or score. LLM augmentation changes task inputs. |
| MKRL | 44.2100 | D | Paper Small row. Exact entity resource window, evaluation rows and author pipeline not verified. |
| ONCE DIRE 7B | 44.1800 | D | Released DIRE code and augmented news inputs. Task-specific generated input is separately classified. Full candidate identity and selector for reported row unresolved. |
| PCRec | 44.1700 | D | Paper Ours* Small row. End-of-epoch evaluator can save best loss or AUC. Exact published checkpoint and relationship between its validation input and official Dev remain unlinked. Evaluation helper calls eval(), as source confirms. Uses score-based average-tie AUC and reverse-argsort ranks. |
| SPAR | 44.0100 | D | No sufficient evaluation pipeline and exact impression identities located. |
| MINER paper | 43.9000 | D | Original weighted result. Exact evaluated rows, score-tie rules and original configuration not fully disclosed. The released local independent Full-BERT results establish a distinct comparison. |
| GLIMPSE | 43.8800 | D | Appendix gives 73,152 external impressions. Candidate identity, score ties, exact training inputs and implementation remain unverified. |
| CROWN paper | 43.8400 | D | Table 4 five-run mean. Released Small code has official Dev path and Train holdout. Paper B16 and inducing attention differ from checked release defaults B32 and ordinary Transformer. Exact reported run linkage unavailable. |
| NNR (CNE-SUE) paper | 43.7900 | E | 200k-MIND paper result. Small supplement is separately recorded. |
| CAUM original | 43.5700 | D | Original paper MIND row is not linked to a confirmed canonical Small Dev release. Public library recipe is a separate implementation. |

[Complete disposition table](INCOMPARABLE_AND_UNRESOLVED_RESULTS.csv) · [Individual evidence cards](MODEL_AUDIT_CARDS.md)

## How the public frameworks affect comparability

**NewsReX.** The random regime holds out 5% of Train and evaluates on official Dev. The chronological regime holds out the last Train day. The dev_as_val path promotes best-validation results to test reporting in the checked runners, even with early stopping disabled. Paper tables contain seed means and separate single-seed configurations. Released defaults can be selected by test AUC. The evaluator shuffles candidates and computes MRR as mean reciprocal rank of all clicks, as ours does. AUC sorts descending and integrates cumulative steps. MRR and DCG reverse an argsort. The tie order is therefore distinct from the canonical original-order rule. Published aggregate candidates cannot be unshuffled without candidate identities. Several released frozen-BERT JAX models also report only 72,903 impressions. The GloVe PyTorch CAUM 456 replay reproduced its publisher aggregate on all 73,152 impressions and 2,740,998 slots in about 12.85 minutes. It did not save keyed per-candidate predictions. Its reported nDCG@10 **42.1293%** is useful corroboration within NewsReX and remains outside the canonical board. [Paper §3 and Tables 1–4](https://arxiv.org/html/2508.21572v2) · [Pinned release code](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0) · `CAUM replay`

**NewsRecLib and Recommenders.** In the audited NewsRecLib CAUM configuration, the model overrides its data module to the sentence-BERT MIND path. The MIND datamodule constructs train and test material separately and the validation cut is configurable. Model-level test outputs and metric callbacks must be linked to the exact experiment configuration. A framework-level mention does not link an author's paper number to that implementation. Recommenders provides MIND notebook paths for classic architectures. The local repository archives independently configured models, and NRMS/LSTUR batch differences, NAML views and DKN channels remain provenance checks for the unpublished local variants. NewsTorch ports provide implementation leads with their own resource choices. [NewsRecLib CAUM YAML](https://github.com/andreeaiana/newsreclib/blob/f29aea8c35c3e7db849f3ebcb1ceaed178f1050e/configs/experiment/caum_mindsmall_pretrainedemb_celoss_bertsent.yaml) · [Pinned MindRec datamodule](https://github.com/andreeaiana/newsreclib/blob/f29aea8c35c3e7db849f3ebcb1ceaed178f1050e/newsreclib/data/mind_rec_datamodule.py) · [Recommenders](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start) · [Current project baseline directory](../../../MINER%20Research/baseline/README.md)

## Paired comparisons

| Comparator | nDCG@10 Δ (reference − comparator) | 95% user-cluster CI |
| --- | --- | --- |
| UniTRec Epoch 2 | +0.485503 | [+0.4168, +0.5543] |
| MINER Full BERT, K=1 | +1.644130 | [+1.4639, +1.8276] |
| MINER Full BERT, K=32 Full | +1.683373 | [+1.4908, +1.8657] |
| MINER Full BERT, K=32 Shared | +1.690146 | [+1.4968, +1.8721] |
| MINER BERT last 2, K=1 | +3.839163 | [+3.6537, +4.0241] |
| MINER BERT last 2, K=32 Shared | +4.493660 | [+4.3113, +4.6807] |
| MINER BERT last 2, K=32 Full | +4.495631 | [+4.3141, +4.6817] |
| Local HieRec variant | +4.569805 | [+4.3747, +4.7656] |

All other aligned contrasts are in the CSV. Effects are in percentage points. Use the intervals to distinguish fixed-pair uncertainty from differences between published aggregates. The original UniTRec effect retains the previously verified 10,000-draw result, and new archived-comparator contrasts use 2,000 user-cluster draws and paired sign flips. The family of additional comparisons is descriptive with nominal p-values. [Paired results for all four metrics](PAIRED_STATISTICAL_COMPARISONS.csv)

## Discovery, equivalence and remaining evidence

- The register records **106 model-result or framework entries** and **60 entries with a publicly accessible implementation or framework lead**. This counts result configurations, including distinct variants of one architecture. It does not count every lead as a verified implementation of the paper result.
- **Examination:** 26 scores have an equivalent examination, 28 have source or counts support with a remaining result-link gap.
- **Resources:** 49 entries have documented eligible Small task resources. Extra-data entries include ONCE, PUNR and PNR-LLM. Raw score resources for new methods remain tied to their specific runs.
- **Metrics:** verified counts by metric are AUC 25, MRR 26, nDCG@5 26, nDCG@10 26. A source-verified row may lack a reported metric. Ties and per-impression MRR rules are tracked independently.
- **Ordering:** the reference is higher in nDCG@10 than all 25 other admitted rows. No admitted challenger equals or exceeds the reference at its reported precision. The 12-fit mean is summarized beside the formal fit and has no duplicate rank.
- **Examination gaps:** Prompt4NR drops empty histories, IP2 filters short histories, CAST-Rec greatly reduces the user population, BATM-NR splits November 15, several BERT-JAX NewsReX artifacts omit 249 impressions, and competition Test is a different task. Results with unknown resources, candidate membership or score identity remain unresolved as documented by row.
- **Verification cost:** the least expensive way to admit a public score is to obtain its existing keyed predictions. For NewsReX GloVe CAUM an already logged seed-456 run took 12.85 minutes and can export keyed ranks in a new replay. A predeclared three-seed repeat would cost roughly 39 minutes at that rate. DIGAT and UniTRec paper rows require release of per-seed predictions for pairing. A fresh UniTRec official replay previously took 77.8 minutes and a full reproduction 5.14 hours. Rows with missing author assets have no measured replay estimate.

The discovery register includes previous names, new code-first candidates, a larger-model check and alternate protocols. Some rows represent preliminary discovery leads with incomplete code review. The C and D groups identify the exact next evidence needed to establish their comparison. [Search log](SEARCH_LOG.csv) · [Resource matrix](RESOURCE_EQUIVALENCE_MATRIX.csv) · [Examination matrix](EXAMINATION_EQUIVALENCE_MATRIX.csv) · [Metric matrix](METRIC_EQUIVALENCE_MATRIX.csv) · [Source code register](SOURCE_CODE_EVIDENCE_REGISTER.csv)

## Reproduce the benchmark

Use the existing Miniforge Python environment with NumPy, SciPy and Matplotlib. The replay uses the existing F-drive archives listed in the script. It reads local predictions, reconstructs canonical scores and paired comparisons, and writes figures and tables to this folder.

[NOVA reproduction commands](../../README.md)

The third-party A2 positions come from source inspection and published aggregates. The accompanying score and evidence tables preserve those records.

## Defensible paper claim

On all official MIND-small Dev impressions, adding GBDT Exposure at weight 0.20 to a fixed, author-code UniTRec Epoch 2 increased nDCG@10 by **+0.4855 pp** with a paired 95% interval of **[+0.4168, +0.5543] pp**. This reference run achieved the highest nDCG@10 among the benchmark's evaluated and source-verified entries. The official Dev population previously informed method discovery. Outside the admitted set, available evidence does not establish a competitive ordering.

![Verified model and configuration scores](VERIFIED_LEADERBOARD.png)

[Reference evaluation](REFERENCE_EVALUATION_PROTOCOL.md) · [Reference resources](REFERENCE_RESOURCE_SPECIFICATION.md) · $([Canonical NOVA evaluator](../../scripts/nova.py).Groups[1].Value) · $(.Groups[1].Value)
