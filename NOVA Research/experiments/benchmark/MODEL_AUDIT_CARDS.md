# Model audit cards

Metric order is AUC, MRR, nDCG@5 and nDCG@10. Tables report percentages. Status codes are defined in the reference protocol.

## BATM-NR

**Result and provenance.** 68.1300 / 32.6200 / 36.3600 / 42.4600. November 15 split between validation and test; additional news-body corpus. Both exam and inputs differ.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. Data section and Small table

**Classification and verdict.** C. No eligible performance ordering for this reported result. Canonical replay using eligible-only resources.

**Source revision.** See linked source or local execution record. [Primary source](https://doi.org/10.1145/3680295)

## CAST-Rec

**Result and provenance.** 73.0300 / 45.1300 / 49.9200 / 54.1900. Vicuna-13B row. Preprocessed Small has 1,809 users, 12,668 items and 37,801 interactions, versus 50,000 users in the canonical Dev alone. The baselines reported in that table share this alternative task.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. §4.1; Tables 1–2 pp. 147:14–16

**Classification and verdict.** C. No eligible performance ordering for this reported result. Full canonical candidate-list predictions and time-feature manifest.

**Source revision.** See linked source or local execution record. [Primary source](https://opus.lib.uts.edu.au/bitstream/10453/191011/2/Causal%20Time-aware%20News%20Recommendations%20with%20Large%20Language%20Models.pdf)

## Category frequency

**Result and provenance.** 59.6830 / 27.1584 / 29.0886 / 35.3493. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/category_frequency)

## CAUM original

**Result and provenance.** 70.0400 / 34.7100 / 37.8900 / 43.5700. Original paper MIND row is not linked to a confirmed canonical Small Dev release. Public library recipe is a separate implementation.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper dataset/method; NewsRecLib config caum_mindsmall_pretrainedemb_celoss_bertsent.yaml

**Classification and verdict.** D. No eligible performance ordering for this reported result. Original author result split and rank output; audit framework result separately.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2204.04726) · [Implementation](https://github.com/andreeaiana/newsreclib)

## CETen

**Result and provenance.** — / — / — / —. Full experimental table and trained implementation were unavailable.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Publisher metadata and citation record

**Classification and verdict.** D. No eligible performance ordering for this reported result. Full source, exact Small evaluation and candidate scores.

**Source revision.** See linked source or local execution record. [Primary source](https://doi.org/10.1007/s10115-025-02554-8)

## Click popularity

**Result and provenance.** 49.7061 / 21.3619 / 21.5827 / 27.9107. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_1/popularity)

## Co-NAML-LSTUR

**Result and provenance.** — / — / — / —. Public implementation candidate discovered in repository search. Exact cohort and paper result linkage not audited fully.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Repository table and notebooks

**Classification and verdict.** D. No eligible performance ordering for this reported result. Pin executed notebook and compare exact prediction identities.

**Source revision.** See linked source or local execution record. [Primary source](https://github.com/itsminhcs/Co-NAML-LSTURv2) · [Implementation](https://github.com/itsminhcs/Co-NAML-LSTURv2)

## Cornac BPR

**Result and provenance.** 49.9227 / 21.3912 / 21.6233 / 27.9481. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_2/bpr_recommenders)

## CROWN paper

**Result and provenance.** 68.5700 / 34.0500 / 37.8300 / 43.8400. Table 4 five-run mean. Released Small code has official Dev path and Train holdout. Paper B16 and inducing attention differ from checked release defaults B32 and ordinary Transformer. Exact reported run linkage unavailable.

**Data and scoring.** Resources S. Examination S. Metrics T, T, T, T. prepare_dataset.py:24-121; corpus.py:230-265; util.py:19; evaluate.py:8-85

**Classification and verdict.** D. No eligible performance ordering for this reported result. Five table-run manifests or matching ranks and checkpoints.

**Source revision.** d50aa15c4df65012d9ae9a265d5b13a75cc2b5d7 [Primary source](https://arxiv.org/html/2310.09401) · [Implementation](https://github.com/seongeunryu/crown-www25/tree/d50aa15c4df65012d9ae9a265d5b13a75cc2b5d7)

## DeepFM

**Result and provenance.** — / — / — / —. Standard model applied to MIND. No official Dev predictions for local sparse-feature recipe.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Local baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Complete fixed training/selection and official evaluation.

**Source revision.** See linked source or local execution record. [Primary source](https://www.ijcai.org/proceedings/2017/239)

## DIGAT

**Result and provenance.** 68.7700 / 33.4600 / 37.1400 / 43.3900. Paper Small main table, ten-run mean. Train random 95/5; raw Small Dev is copied to test and each original slot is ranked. PAD for empty; latest 50 and padding for short lists. GloVe and pretrained MPNet semantic graph on MIND text. Unique submitted integer ranks make the scorer equivalent; score-tie stability is source-supported by stable Python ordering and no prediction replay.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. prepare_MIND_dataset.py:75-126; MIND_corpus.py:288-325; evaluate.py:8-86; util.py:15

**Classification and verdict.** A2. Reference measures higher nDCG@10 on the admissible protocol. Obtain the ten run predictions for a paired reconstruction.

**Source revision.** 0408369f20768b34c568f2db3937f276803a2868 [Primary source](https://aclanthology.org/2022.findings-emnlp.491/) · [Implementation](https://github.com/Veason-silverbullet/DIGAT/tree/0408369f20768b34c568f2db3937f276803a2868)

## DKN

**Result and provenance.** — / — / — / —. Original model predates MIND. Local two-channel recipe and public three-channel path are distinct, with no admitted official Dev score.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Published predictor and public entity notebook; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Complete score and resource record for defined recipe.

**Source revision.** cc47866b0599721f8544d1cc850a5a1db091acb3 [Primary source](https://arxiv.org/abs/1801.08284) · [Implementation](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start)

## FIM

**Result and provenance.** — / — / — / —. Public framework discovery lead. Published paper score not tied to the exact Small Dev course, and framework evidence is separate.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper released results; independent framework route

**Classification and verdict.** D. No eligible performance ordering for this reported result. Fixed config and official ranks.

**Source revision.** 55ca256817b9cdd37156e2ba3ad5558bda4168e0 [Primary source](https://aclanthology.org/2020.acl-main.77/) · [Implementation](https://github.com/whonor/NewsTorch/tree/55ca256817b9cdd37156e2ba3ad5558bda4168e0)

## Frozen BERT title cosine

**Result and provenance.** 55.1846 / 24.8537 / 26.2454 / 32.1076. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/frozen_bert)

## GBDT with exposure count

**Result and provenance.** 61.5836 / 29.7373 / 32.4315 / 38.3677. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/gbdt_exposure)

## GBDT with previous-day CTR

**Result and provenance.** 62.0641 / 29.8879 / 32.5197 / 38.4955. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/gbdt_recent_ctr)

## GLIMPSE

**Result and provenance.** 69.1400 / 33.8800 / 37.6600 / 43.8800. Appendix gives 73,152 external impressions. Candidate identity, score ties, exact training inputs and implementation remain unverified.

**Data and scoring.** Resources U. Examination S. Metrics U, U, U, U. Table 1 and appendix

**Classification and verdict.** D. No eligible performance ordering for this reported result. Full archived candidate ranks, config and code.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2024.findings-emnlp.723/)

## GLIMPSE UniTRec control

**Result and provenance.** 68.5900 / — / — / —. Third-party UniTRec AUC. Original UniTRec paper did not report AUC. Match study-specific tasks before reusing scores.

**Data and scoring.** Resources U. Examination S. Metrics U, U, U, U. Table 1

**Classification and verdict.** D. No eligible performance ordering for this reported result. Study run ranks and comparison code.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/html/2409.17711)

## GLoCIM

**Result and provenance.** 68.2100 / 33.0200 / 36.6900 / 42.7800. Three-run Small mean, global click graph. Its exact source cohort cutoff and executable release remain unresolved.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper Table 2, p. 6860; graph construction

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author preprocessing, graph cutoff and ranked lists.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2025.coling-main.458/)

## GLORY

**Result and provenance.** — / — / — / —. Framework port publicly available; paper-to-release graph protocol and result artifact not verified.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. NewsReX src/core/setup/glory.py; published GloVe artifact tracked separately

**Classification and verdict.** D. No eligible performance ordering for this reported result. Pin original graph training and rank output or audit the framework named result.

**Source revision.** See linked source or local execution record. [Primary source](https://doi.org/10.1145/3580305.3599486) · [Implementation](https://github.com/igor17400/NewsReX)

## GNR

**Result and provenance.** — / — / — / —. Uses separately generated topic signals and trained relation modeling. Original score/protocol linkage unresolved.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Model and data description

**Classification and verdict.** D. No eligible performance ordering for this reported result. Release score-aligned assets and training resource manifest.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2403.03424)

## Hierarchical category frequency

**Result and provenance.** 61.6974 / 29.7912 / 32.4379 / 38.4127. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/hierarchical_category)

## HieRec paper

**Result and provenance.** 67.9500 / 32.8700 / 36.3600 / 42.5300. Table 2. Public notebook uses official Dev as test, Train 95/5 and GloVe/entity features. Author predictions and exact paper-run metric/order missing. Earlier local implementation is a separate measured variant with different count embeddings and optimization.

**Data and scoring.** Resources Y. Examination S. Metrics U, U, U, U. Code notebook and models.py; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author score/rank artifact or exact executed notebook and tie mapping.

**Source revision.** ab35c8ee54ce42a479bd167068f65319be292ca6 [Primary source](https://aclanthology.org/2021.acl-long.423/) · [Implementation](https://github.com/taoqi98/HieRec/tree/ab35c8ee54ce42a479bd167068f65319be292ca6/Code)

## HPNewsRec

**Result and provenance.** 68.4500 / 33.2100 / 36.7500 / 42.9500. 2026 Small score. 44.13 is Large. Paper-result code, graph provenance and scored list missing.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Table 2 Small column

**Classification and verdict.** D. No eligible performance ordering for this reported result. Exact paper runner and candidate score archive.

**Source revision.** See linked source or local execution record. [Primary source](https://link.springer.com/article/10.1007/s44443-026-00919-9/tables/2)

## IP2

**Result and provenance.** 69.6900 / 34.5100 / 38.3000 / 44.4200. Paper Small row uses minimum history five; public code has an explicit empty-history skip and does not establish that exact paper threshold. Published 44.42 shares our rounded hundredth but the filtered population makes a tie claim invalid.

**Data and scoring.** Resources U. Examination N. Metrics T, T, T, T. src/preprocess.py:40-68; main.py:182; src/utils.py:41-53

**Classification and verdict.** C. No eligible performance ordering for this reported result. Score the missing H<5 groups with the paper encoder, graph provenance and weights.

**Source revision.** 15b5f6c31cec8108c5be3b90da6ec84fd21835c0 [Primary source](https://arxiv.org/abs/2507.13622) · [Implementation](https://github.com/wylapp/RecSys25-IP2/tree/15b5f6c31cec8108c5be3b90da6ec84fd21835c0)

## ItemKNN

**Result and provenance.** 49.8596 / 21.7609 / 22.2393 / 28.5059. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_2/itemknn)

## KIM

**Result and provenance.** — / — / — / —. Original result uses knowledge interaction. Public executable matching result and resource boundary unresolved.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper data and knowledge sections

**Classification and verdict.** D. No eligible performance ordering for this reported result. Exact Small run, graph provenance and rank lists.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2021.acl-long.296/)

## KnowEntityRec

**Result and provenance.** 68.3200 / 33.1100 / 36.5600 / 42.8400. Exact code/resource and evaluation provenance not verified.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Table 3 Small column

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author held-out predictions and code.

**Source revision.** See linked source or local execution record. [Primary source](https://link.springer.com/article/10.1007/s44443-026-00682-x/tables/3)

## KRED

**Result and provenance.** — / — / — / —. Knowledge-enhanced input. The external KG and reported sample require score-linked provenance.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Public implementation lead; paper data section

**Classification and verdict.** D. No eligible performance ordering for this reported result. Pin run, KG manifest and Small predictions.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/1910.11494) · [Implementation](https://github.com/taoqi98/KRED)

## Laser NRMS implementation

**Result and provenance.** — / — / — / —. README states 73,152 Dev samples. Identity, tie policy and model selector not yet established.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Training notebook; README preprocessing summary

**Classification and verdict.** D. No eligible performance ordering for this reported result. Save original candidate order, labels and exact trained rank output.

**Source revision.** See linked source or local execution record. [Primary source](https://github.com/LasherCS/News-Recommendation-System) · [Implementation](https://github.com/LasherCS/News-Recommendation-System)

## LibFM-style FM

**Result and provenance.** — / — / — / —. Local rank-16 logistic FM architecture, using SparseAdam. Archived internal results. No canonical Dev predictions.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Local baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Run canonical scoring from a recoverable fitted model.

**Source revision.** See linked source or local execution record. [Primary source](https://www.libfm.org/) · [Implementation](https://github.com/srendle/libfm)

## Local HieRec variant

**Result and provenance.** 63.9509 / 30.6971 / 33.5513 / 39.8551. Measured local variant using official Small. Uses count-embedding and optimizer settings different from the paper. Saved ranks and original candidate view aligned. This result applies to the variant.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MIND_Baseline_Report_20261125/dev_cpu/hierec and baseline_pending.md

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2021.acl-long.423/)

## LSNR

**Result and provenance.** — / 33.1000 / 36.2000 / 42.3400. Paper Tables 3–5 identify Small official Dev with 50,000 users and 73,152 impressions. Config uses BERT-base, min_interactions 0 and cold_threshold 0. Within-impression MRR averages all clicks, but published scoring uses reverse argsort and raw scores. Exact order/ties and paper release commit need linkage.

**Data and scoring.** Resources Y. Examination S. Metrics NA, T, T, T. config.yaml; src/evaluate.py:169-275; src/utils.py:101-175

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact input archive and split fingerprints and release-to-run mapping.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/html/2610.23510v1) · [Implementation](https://github.com/davidvos/learned-sparse-news-recs)

## LSTUR

**Result and provenance.** — / — / — / —. Original and later Small port are different experiments. Local batch-128 variant and notebook batch-32 configuration need separate evidence.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Recommenders notebook; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Score-linked canonical evaluation of the chosen variant.

**Source revision.** cc47866b0599721f8544d1cc850a5a1db091acb3 [Primary source](https://aclanthology.org/P19-1033/) · [Implementation](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start)

## MANNeR

**Result and provenance.** — / — / — / 43.2000. MIND-large headline. Its public training config does not make the scored cohort Small.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. configs/experiment; paper data section

**Classification and verdict.** E. No eligible performance ordering for this reported result. A separate canonical Small run.

**Source revision.** a831482f4d9b4918cb7625aed1c66bb68b6db1fe [Primary source](https://arxiv.org/html/2307.16089) · [Implementation](https://github.com/andreeaiana/manner/tree/a831482f4d9b4918cb7625aed1c66bb68b6db1fe)

## Metadata GBDT

**Result and provenance.** 61.8326 / 29.8316 / 32.4636 / 38.4184. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/gbdt_metadata)

## Metadata logistic regression

**Result and provenance.** 62.3963 / 29.7742 / 32.2389 / 38.3579. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/logistic_metadata)

## MIND LambdaMART

**Result and provenance.** — / — / — / —. Public code-first lead. Result linked to repository recipe but required exact exam and resource checks remain open.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. notebooks/mind_news_recommendation.ipynb

**Classification and verdict.** D. No eligible performance ordering for this reported result. Commit, full scored candidates and time split audit.

**Source revision.** See linked source or local execution record. [Primary source](https://github.com/Joepei/MIND-News-Recommendation-Competition) · [Implementation](https://github.com/Joepei/MIND-News-Recommendation-Competition)

## MIND official competition

**Result and provenance.** 75.3000 / 40.7000 / 44.6200 / 49.7900. Blinded official competition Test, distinct from labelled MIND-small Dev.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. Competition leaderboard

**Classification and verdict.** E. No eligible performance ordering for this reported result. Separate task.

**Source revision.** See linked source or local execution record. [Primary source](https://msnews.github.io/)

## MINER BERT last 2, K=1

**Result and provenance.** 65.6269 / 31.2026 / 34.3097 / 40.5857. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER BERT last 2, K=32 Full

**Result and provenance.** 65.0853 / 30.5665 / 33.5551 / 39.9293. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER BERT last 2, K=32 Shared

**Result and provenance.** 65.0824 / 30.5692 / 33.5550 / 39.9313. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER Full BERT, K=1

**Result and provenance.** 67.8564 / 33.3135 / 36.7419 / 42.7808. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER Full BERT, K=32 Full

**Result and provenance.** 67.9013 / 33.2380 / 36.7364 / 42.7415. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER Full BERT, K=32 Shared

**Result and provenance.** 67.8931 / 33.2313 / 36.7301 / 42.7348. Local Epoch 5 variant. Original impression order and article mapping independently checked. A raw-score stable rerank replaces the historical evaluator, including for ties. Uses MIND-small and BERT-base.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. MINER_Core_External_20261124/evaluation_identity.npz and selected logits; tools/external_test.py:135-158

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/) · [Implementation](https://github.com/okabe520/MIND-Research)

## MINER paper

**Result and provenance.** 69.6100 / 33.9700 / 37.6200 / 43.9000. Original weighted result. Exact evaluated rows, score-tie rules and original configuration not fully disclosed. The released local independent Full-BERT results establish a distinct comparison.

**Data and scoring.** Resources S. Examination U. Metrics U, U, U, U. Table 2 weighted Small; prior internal reproduction audit

**Classification and verdict.** D. No eligible performance ordering for this reported result. Original code or score-linked checkpoint and Dev identities.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2022.findings-acl.29/)

## MKRL

**Result and provenance.** 70.4200 / 35.0200 / 38.2600 / 44.2100. Paper Small row. Exact entity resource window, evaluation rows and author pipeline not verified.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Small main comparison

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author code or labelled ranked lists and training resource manifest.

**Source revision.** See linked source or local execution record. [Primary source](https://pmc.ncbi.nlm.nih.gov/articles/PMC11707356/)

## NAML

**Result and provenance.** — / — / — / —. Public four-view model; local saved internal result and framework checkpoint are distinct recipes.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Recommenders MIND notebook; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Exact public full Dev rank file or weight with the four-view preprocessing.

**Source revision.** cc47866b0599721f8544d1cc850a5a1db091acb3 [Primary source](https://www.ijcai.org/proceedings/2019/536) · [Implementation](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start)

## NewsIntentRec

**Result and provenance.** — / — / — / —. Chronological validation holdout within Small Train and pipeline-specific candidate construction.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Benchmark split description

**Classification and verdict.** C. No eligible performance ordering for this reported result. Canonical Dev evaluation of a frozen model.

**Source revision.** See linked source or local execution record. [Primary source](https://github.com/eyesofish/news-intent-rec) · [Implementation](https://github.com/eyesofish/news-intent-rec)

## NewsRecLib framework

**Result and provenance.** — / — / — / —. Public configurable framework, including CAUM, NRMS, NAML, NPA, LSTUR. Result-specific release/config, list identities and metric grouping must be connected individually.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. configs/experiment; mind datamodule; test metric path

**Classification and verdict.** D. No eligible performance ordering for this reported result. Provide experiment config and all prediction rows for a named run.

**Source revision.** f29aea8c35c3e7db849f3ebcb1ceaed178f1050e [Primary source](https://aclanthology.org/2024.recsys-1.1/) · [Implementation](https://github.com/andreeaiana/newsreclib/tree/f29aea8c35c3e7db849f3ebcb1ceaed178f1050e)

## NewsReX BERT CAUM JAX

**Result and provenance.** 68.2474 / 32.8463 / 36.3122 / 42.6213. Publisher artifact 72,903 compared with 73,152. Frozen BERT seed 42. Identities of the missing 249 were not established.

**Data and scoring.** Resources Y. Examination N. Metrics T, T, T, T. test_results.json; NewsReX src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Align full prediction keys and trace the 249 missing rows.

**Source revision.** fa609b06daa60485daf68915df68e95461f1ceb5 [Primary source](https://arxiv.org/abs/2508.21572) · [Implementation](https://huggingface.co/newsrex/CAUM-JAX-MIND-small-bert-random/tree/fa609b06daa60485daf68915df68e95461f1ceb5)

## NewsReX BERT PP-Rec JAX

**Result and provenance.** 66.8124 / 33.0212 / 36.9192 / 42.7186. 72,903 impressions in the weight record. Time-aware feature inputs and dropped identities need a model-specific check.

**Data and scoring.** Resources U. Examination N. Metrics T, T, T, T. test_results.json; src/core/metrics/functions.py

**Classification and verdict.** C. No eligible performance ordering for this reported result. Full predictions and exact temporal feature provenance.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2508.21572) · [Implementation](https://huggingface.co/newsrex/PPREC-JAX-MIND-small-bert-random)

## NewsReX BERT TCCM JAX

**Result and provenance.** 67.7271 / 33.2810 / 37.0628 / 43.0515. 72,903 impressions and same-day time-bucket feedback. The input information differs independently from population loss.

**Data and scoring.** Resources N. Examination N. Metrics T, T, T, T. test_results.json; src/core/setup/tccm.py; src/core/metrics/functions.py

**Classification and verdict.** C. No eligible performance ordering for this reported result. Canonical frozen-resource score replay.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2508.21572) · [Implementation](https://huggingface.co/newsrex/TCCM-JAX-MIND-small-bert-random)

## NewsReX CAUM GloVe released default

**Result and provenance.** 67.4427 / 32.5029 / 35.8330 / 42.1293. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; CAUM-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX CAUM PyTorch random-split mean

**Result and provenance.** 67.0200 / 31.9900 / 35.4200 / 41.7500. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX CROWN GloVe released default

**Result and provenance.** 67.4744 / 31.9900 / 35.5279 / 41.7704. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; CROWN-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX CROWN PyTorch random-split mean

**Result and provenance.** 67.0500 / 31.8700 / 35.2900 / 41.5500. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX dev_as_val CAUM

**Result and provenance.** 67.4100 / 32.6100 / 36.0400 / 42.3200. The code promotes best validation metrics to test when val is Dev. Score ties use shuffled list order and source argsort.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Paper Table 4; src/frameworks/pytorch/runner.py:437-483; src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Use independent checkpoint selection and canonical prediction export.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX DIGAT GloVe released default

**Result and provenance.** 67.4420 / 32.2738 / 35.7818 / 42.0088. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; DIGAT-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX DIGAT PyTorch random-split mean

**Result and provenance.** 67.2800 / 32.2200 / 35.7100 / 41.9100. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX GLORY GloVe released default

**Result and provenance.** 65.6646 / 31.1084 / 34.3932 / 40.8266. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; GLORY-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX GLORY PyTorch random-split mean

**Result and provenance.** 65.3500 / 30.8600 / 34.0300 / 40.4800. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX GloVe CAUM (seed 456)

**Result and provenance.** 67.4427 / 32.5030 / 35.8330 / 42.1293. Published default upload selects seed using test AUC. Local replay has 73,152 impressions and 2,740,998 candidates. Save-predictions disabled, so exact candidate ranks and canonical tie equivalence still need replay.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. scripts/upload_to_hf.py:341-345; src/core/metrics/functions.py:9-122; runs/CAUM/test_results.json

**Classification and verdict.** D. No eligible performance ordering for this reported result. Predeclare a seed or use all seed checkpoints, export identities and ranks; archived single-seed runtime about 12.85 minutes.

**Source revision.** 9b0ad10c30587759417c35933afdded902e13bc1 [Primary source](https://arxiv.org/abs/2508.21572) · [Implementation](https://huggingface.co/newsrex/CAUM-PYTORCH-MIND-small-glove-random/tree/9b0ad10c30587759417c35933afdded902e13bc1)

## NewsReX LSTUR BERT (paper)

**Result and provenance.** 67.2000 / 32.5000 / 35.7600 / 42.0600. Single seed frozen-BERT figure. The shared score sort differs on ties. The JAX denominator is established only for matching released assets individually.

**Data and scoring.** Resources Y. Examination U. Metrics T, T, T, T. Table 3; src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Paper-run prediction archive and membership check.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX LSTUR GloVe released default

**Result and provenance.** 66.8330 / 31.9670 / 35.4755 / 41.5898. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; LSTUR-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX LSTUR PyTorch random-split mean

**Result and provenance.** 66.5100 / 31.6000 / 34.9700 / 41.1800. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NAML BERT (paper)

**Result and provenance.** 66.5900 / 31.4800 / 34.9300 / 41.3300. Single seed frozen-BERT figure. The shared score sort differs on ties. The JAX denominator is established only for matching released assets individually.

**Data and scoring.** Resources Y. Examination U. Metrics T, T, T, T. Table 3; src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Paper-run prediction archive and membership check.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NAML GloVe released default

**Result and provenance.** 67.0958 / 32.0214 / 35.2995 / 41.6952. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; NAML-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NAML PyTorch random-split mean

**Result and provenance.** 66.6700 / 31.9700 / 35.2900 / 41.5900. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NRMS BERT (paper)

**Result and provenance.** 66.1400 / 31.3500 / 34.6900 / 40.9600. Single seed frozen-BERT figure. The shared score sort differs on ties. The JAX denominator is established only for matching released assets individually.

**Data and scoring.** Resources Y. Examination U. Metrics T, T, T, T. Table 3; src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Paper-run prediction archive and membership check.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NRMS GloVe released default

**Result and provenance.** 65.8031 / 31.3795 / 34.3838 / 40.8249. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; NRMS-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX NRMS PyTorch random-split mean

**Result and provenance.** 65.4400 / 30.9000 / 33.9000 / 40.3700. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX PP-Rec PyTorch random-split mean

**Result and provenance.** 66.4800 / 31.4200 / 34.8900 / 41.2300. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX PPREC GloVe released default

**Result and provenance.** 66.7163 / 31.7642 / 35.4168 / 41.6141. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; PPREC-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX TCCM GloVe released default

**Result and provenance.** 66.6696 / 31.2812 / 34.8375 / 41.0650. This release reports 73,152 impressions. Candidate identities were not exported with the aggregate. Evaluation candidates are shuffled and score ties use argsort conventions differing from canonical source order. The default upload is selected by test AUC. Model-specific online feedback and graph paths are separate checks.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. src/core/metrics/functions.py:9-122; scripts/upload_to_hf.py:341-345; TCCM-PYTORCH-MIND-small-glove-random-scores.json

**Classification and verdict.** C. No eligible performance ordering for this reported result. Re-score all predeclared seeds with raw candidate keys, original ordering, original labels and canonical metrics.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsReX TCCM PyTorch random-split mean

**Result and provenance.** 66.3600 / 30.8800 / 34.4000 / 40.6800. Author aggregate with 3 seeds for non-GNN and 2 for GNN. Random means a Train holdout, followed by official Dev. Shared scoring shuffles evaluation candidates and sorts score ties differently.

**Data and scoring.** Resources U. Examination S. Metrics T, T, T, T. Tables 1–2; config variants and src/core/metrics/functions.py:9-122

**Classification and verdict.** C. No eligible performance ordering for this reported result. Exact rows and scores for each seed, returned to original candidate order and rescored.

**Source revision.** 6f10b83a613be934a679aeae1cef595c39b636c0 [Primary source](https://arxiv.org/html/2508.21572v2) · [Implementation](https://github.com/igor17400/NewsReX/tree/6f10b83a613be934a679aeae1cef595c39b636c0)

## NewsTorch framework

**Result and provenance.** — / — / — / —. Alternate architecture/config discovery including CNE-SUE and MINS. Framework implementation does not transport author-paper results.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. configs and model registry

**Classification and verdict.** D. No eligible performance ordering for this reported result. Run-specific configs, candidate ranks and resource disclosure.

**Source revision.** 55ca256817b9cdd37156e2ba3ad5558bda4168e0 [Primary source](https://github.com/whonor/NewsTorch) · [Implementation](https://github.com/whonor/NewsTorch/tree/55ca256817b9cdd37156e2ba3ad5558bda4168e0)

## NNR (CNE-SUE) paper

**Result and provenance.** 69.5500 / 33.7000 / 37.5400 / 43.7900. 200k-MIND paper result. Small supplement is separately recorded.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. README.md; prepare_MIND_dataset.py

**Classification and verdict.** E. No eligible performance ordering for this reported result. Use the Small result path.

**Source revision.** 977cfe67d95ff1e9f6cc6b41d7dd2bd4174b7fde [Primary source](https://aclanthology.org/2021.findings-emnlp.5/) · [Implementation](https://github.com/Veason-silverbullet/NNR/tree/977cfe67d95ff1e9f6cc6b41d7dd2bd4174b7fde)

## NNR (CNE-SUE) Small

**Result and provenance.** 68.1200 / 32.6800 / 36.3400 / 42.5800. Author README Small supplement. Small code copies official Dev to test and splits Train. Source evaluator consumes ranks and averages all clicked reciprocal ranks. Default project also downloads Wikidata for some architectures; actual resource use and README-score run linkage remain unverified.

**Data and scoring.** Resources Y. Examination S. Metrics S, S, S, S. prepare_MIND_dataset.py; evaluate.py:32-89; README.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Released Small scores, or author log linking the small result to evaluator and fixed configuration.

**Source revision.** 977cfe67d95ff1e9f6cc6b41d7dd2bd4174b7fde [Primary source](https://aclanthology.org/2021.findings-emnlp.5/) · [Implementation](https://github.com/Veason-silverbullet/NNR/tree/977cfe67d95ff1e9f6cc6b41d7dd2bd4174b7fde)

## NPA

**Result and provenance.** — / — / — / —. Internal local experiment with no verified full Dev score.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Recommenders personalized pool/reference; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Recover exact weight and canonical predictions, or reproduce in a separate approved run.

**Source revision.** cc47866b0599721f8544d1cc850a5a1db091acb3 [Primary source](https://arxiv.org/abs/1907.05559) · [Implementation](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start)

## NRMS

**Result and provenance.** — / — / — / —. Original paper predates MIND. Public implementation and NewsReX ports exist. Historical local author-style recipe lacks an evaluated weight and official predictions.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Recommenders news notebook; baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Complete canonical replay of one pinned recipe with known trained weight.

**Source revision.** cc47866b0599721f8544d1cc850a5a1db091acb3 [Primary source](https://aclanthology.org/D19-1671/) · [Implementation](https://github.com/recommenders-team/recommenders/tree/cc47866b0599721f8544d1cc850a5a1db091acb3/examples/00_quick_start)

## ONCE DIRE 7B

**Result and provenance.** 68.7000 / 36.5800 / 38.4900 / 44.1800. Released DIRE code and augmented news inputs. Task-specific generated input is separately classified. Full candidate identity and selector for reported row unresolved.

**Data and scoring.** Resources N. Examination U. Metrics U, U, U, U. Paper result table; generation and training scripts

**Classification and verdict.** D. No eligible performance ordering for this reported result. Release row-level results and provenance of augmentation; assess exam separately.

**Source revision.** 8183088381185de5d1859a03348c5d86cb727674 [Primary source](https://arxiv.org/html/2305.06566v3) · [Implementation](https://github.com/Jyonn/ONCE/tree/8183088381185de5d1859a03348c5d86cb727674)

## ONCE hybrid GPT

**Result and provenance.** 68.9200 / 36.7400 / 38.7200 / 44.4800. Higher separately reported combination depends on GPT-generated task assets; exact combination's runnable artifact and exam identity not established.

**Data and scoring.** Resources N. Examination U. Metrics U, U, U, U. Paper result table

**Classification and verdict.** D. No eligible performance ordering for this reported result. Full recipe and the actual scored lists.

**Source revision.** 8183088381185de5d1859a03348c5d86cb727674 [Primary source](https://arxiv.org/html/2305.06566v3) · [Implementation](https://github.com/Jyonn/ONCE/tree/8183088381185de5d1859a03348c5d86cb727674)

## PCRec

**Result and provenance.** 69.8400 / 34.3000 / 38.1000 / 44.1700. Paper Ours* Small row. End-of-epoch evaluator can save best loss or AUC. Exact published checkpoint and relationship between its validation input and official Dev remain unlinked. Evaluation helper calls eval(), as source confirms. Uses score-based average-tie AUC and reverse-argsort ranks.

**Data and scoring.** Resources Y. Examination S. Metrics T, T, T, T. src/trainer.py:158-174,188-213,232-266; src/eval.py:19-63; src/data_loader.py

**Classification and verdict.** D. No eligible performance ordering for this reported result. Paper run arguments, split identities, ranks and seed aggregation.

**Source revision.** 50495075cf1857618a9a9c0d1f28fa475116e43c [Primary source](https://jcst.ict.ac.cn/cn/article/doi/10.1007/s11390-025-5088-6) · [Implementation](https://github.com/zgzjdx/PCRec/tree/50495075cf1857618a9a9c0d1f28fa475116e43c)

## PNR-LLM

**Result and provenance.** — / — / — / 44.2300. Public framework backport does not establish the original generated-data recipe or score. LLM augmentation changes task inputs.

**Data and scoring.** Resources N. Examination U. Metrics U, U, U, U. Paper results; NewsTorch separate generated-data pipeline

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author artifacts for exact pipeline and protocol.

**Source revision.** 55ca256817b9cdd37156e2ba3ad5558bda4168e0 [Primary source](https://arxiv.org/html/2504.20452) · [Implementation](https://github.com/whonor/NewsTorch/tree/55ca256817b9cdd37156e2ba3ad5558bda4168e0)

## PNRM

**Result and provenance.** — / — / — / —. Contrastive pretraining paper identified. Exact Small official Dev result and release training pipeline not established.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Publisher research page

**Classification and verdict.** D. No eligible performance ordering for this reported result. The authors' data manifest and finished implementation.

**Source revision.** See linked source or local execution record. [Primary source](https://www.microsoft.com/en-us/research/publication/pnrm-a-pre-training-news-recommendation-model-with-contrastive-sampling/)

## PP-Rec original

**Result and provenance.** — / — / — / —. Original scores and framework release have different provenance. Time-aware inputs require explicit cutoff verification.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper time-aware CTR; framework PP-Rec configs

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author scored cohort and CTR update source.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2021.acl-long.424/) · [Implementation](https://github.com/igor17400/NewsReX)

## Press ADF reranking

**Result and provenance.** — / — / — / —. Uses extra crawled article text and a derived evaluation protocol. The fairness score is a different comparison.

**Data and scoring.** Resources N. Examination N. Metrics U, U, U, U. Data and libraries section

**Classification and verdict.** C. No eligible performance ordering for this reported result. Attach an eligible-input canonical evaluation.

**Source revision.** See linked source or local execution record. [Primary source](https://doi.org/10.1145/3790097)

## Prompt4NR ensemble

**Result and provenance.** 69.6400 / 34.2600 / 38.3000 / 44.3300. Three prompt scores in main comparison. H=0 filtered; released data audit counts 70,938 impressions and 2,658,091 candidates. Best cited single template 44.00 belongs to same filtered protocol.

**Data and scoring.** Resources Y. Examination N. Metrics T, T, T, T. Continuous-Relevance/predict.py:89; Continuous-Relevance/utils.py:13-25; README.md

**Classification and verdict.** C. No eligible performance ordering for this reported result. Replay all three released weights with restored empty-history impressions and canonical metrics.

**Source revision.** 1db7199d4563666ecaa0d0f9e5ffde2d1a566130 [Primary source](https://arxiv.org/html/2304.05263) · [Implementation](https://github.com/resistzzz/Prompt4NR/tree/1db7199d4563666ecaa0d0f9e5ffde2d1a566130)

## PUNR

**Result and provenance.** 68.8900 / 33.3300 / 36.9400 / 43.1000. Uses MIND-large task interactions and text before the Small downstream run. Resource difference is known; strict exam/scorer identity remains open.

**Data and scoring.** Resources N. Examination S. Metrics U, U, U, U. Paper pretraining and Small table; repository staged pretraining

**Classification and verdict.** D. No eligible performance ordering for this reported result. Canonical predictions, or Small-only recomputation as separate recipe.

**Source revision.** 4800dd3bd10b171b2508616c79c3ce520207a27d [Primary source](https://aclanthology.org/2023.findings-emnlp.559/) · [Implementation](https://github.com/ma787639046/punr/tree/4800dd3bd10b171b2508616c79c3ce520207a27d)

## SAND

**Result and provenance.** — / — / — / —. MIND-1W and Adressa-1W tasks; reported metric set different.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Main experimental table

**Classification and verdict.** E. No eligible performance ordering for this reported result. Dedicated full Small Dev score.

**Source revision.** See linked source or local execution record. [Primary source](https://aclanthology.org/2026.emnlp-main.1624/)

## Smoothed article CTR

**Result and provenance.** 52.3078 / 22.2906 / 22.8022 / 29.3212. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_1/ctr)

## SPAR

**Result and provenance.** — / — / — / 44.0100. No sufficient evaluation pipeline and exact impression identities located.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper Small row

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author benchmark script and rank artifact.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/html/2402.10555v2)

## Subcategory frequency

**Result and provenance.** 60.2962 / 29.3031 / 31.8646 / 37.7772. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/subcategory_frequency)

## S²LENR

**Result and provenance.** — / — / — / 43.1800. Commercial LLM task generation and absent complete reproducible artifact. 45.51 is a different split/size result.

**Data and scoring.** Resources N. Examination U. Metrics U, U, U, U. Paper Small experiment

**Classification and verdict.** D. No eligible performance ordering for this reported result. Supply full generated assets with exact Small ranking protocol.

**Source revision.** See linked source or local execution record. [Primary source](https://ojs.aaai.org/index.php/AAAI/article/view/33389)

## TAMs CAUM

**Result and provenance.** 69.7100 / 34.1600 / 38.0600 / 44.2600. Three-seed CAUM + frozen Qwen2.5-7B-Instruct mean. Paper names official train/validation/test without resolving Small test membership or independent early stopping. No full task implementation or raw predictions located.

**Data and scoring.** Resources S. Examination U. Metrics U, U, U, U. Sections 3.4 and Table 1

**Classification and verdict.** D. No eligible performance ordering for this reported result. Executed split mapping, exact configuration and predictions or runnable code.

**Source revision.** See linked source or local execution record. [Primary source](https://doi.org/10.3390/app16136818)

## TCCM original

**Result and provenance.** 72.2000 / 41.9300 / 46.8200 / 53.6100. Paper Table 1 MIND row. Published preprocessing and time buckets discard candidates without entities and impressions without both labels. Shared behavior and current-bucket counts introduce a different temporal access regime. Small identity is not established.

**Data and scoring.** Resources N. Examination N. Metrics T, T, T, T. utils.py:48-61; training and time-bucket pipeline

**Classification and verdict.** C. No eligible performance ordering for this reported result. Frozen-log canonical replay; log-time access and candidate identity audit.

**Source revision.** 448fc6cf0d522b57a5f88f64890e24ad6da89d14 [Primary source](https://xmudm.github.io/files/Chen2023TCCM.pdf) · [Implementation](https://github.com/XFastDataLab/TCCM/tree/448fc6cf0d522b57a5f88f64890e24ad6da89d14)

## TDNR-C²

**Result and provenance.** — / — / — / —. News labels/auxiliary data and executable paper score path were not fully verified. The local exploratory model is not an author result.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Experiment section and clickbait case

**Classification and verdict.** D. No eligible performance ordering for this reported result. Release split, extra label construction and raw ranks.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2408.08538)

## TempRec

**Result and provenance.** — / — / — / —. Temporal diversity recommender. Exact official Small result and author full pipeline not established.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper evaluation section

**Classification and verdict.** D. No eligible performance ordering for this reported result. Small config and retained rank artifact.

**Source revision.** See linked source or local execution record. [Primary source](https://arxiv.org/abs/2108.08984)

## Time-decayed popularity

**Result and provenance.** 49.7322 / 21.4586 / 21.6702 / 28.0021. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_1/decayed_popularity)

## Title TF-IDF cosine

**Result and provenance.** 55.5074 / 26.4261 / 27.8703 / 34.0845. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_3/tfidf)

## UNBERT

**Result and provenance.** — / — / — / —. Local function did not produce a completed canonical run. The original score path was not established.

**Data and scoring.** Resources U. Examination U. Metrics U, U, U, U. Paper benchmark tables; local baseline_pending.md

**Classification and verdict.** D. No eligible performance ordering for this reported result. Author canonical ranks or complete local author-aligned training.

**Source revision.** See linked source or local execution record. [Primary source](https://www.ijcai.org/proceedings/2021/462)

## UniTRec + GBDT Exposure

**Result and provenance.** 69.6278 / 34.4900 / 38.5325 / 44.4249. Reference study fit at internally locked 0.20. Full prediction identity matched to raw Small. Dev had prior involvement in architecture family discovery.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. verify_predictions.py; canonical_metrics.json; reference GBDT study.py:18-67

**Classification and verdict.** A1. Reference fit for this benchmark. Paired canonical comparison available.

**Source revision.** See linked source or local execution record. [Implementation](https://github.com/okabe520/MIND-Research)

## UniTRec Epoch 2

**Result and provenance.** 69.2199 / 33.9880 / 37.9766 / 43.9394. Independent reproduction with pinned author code. BART-base. Internal checkpoint selection. Candidate identity and published-rank metrics directly recomputed.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. Official JSONL; textRec_datasets/newsrec_tokenize.py; newsrec.py:420-465; utils/misc.py:42-49

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** e7ea2adfbaba8c2d27aac492e87d205000aba7b1 [Primary source](https://aclanthology.org/2023.acl-short.100/) · [Implementation](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1)

## UniTRec paper

**Result and provenance.** — / 33.7600 / 37.6300 / 43.7400. Paper Table 1. Same author Train holdout, BART-base and Small Dev-to-test conversion as the verified local reproduction. Empty history encoded, candidates kept and stable ordinal evaluator. AUC was unreported. The paper number has its own provenance.

**Data and scoring.** Resources Y. Examination Y. Metrics NA, Y, Y, Y. textRec_datasets/newsrec_tokenize.py; newsrec.py:420-465; utils/misc.py:42-49

**Classification and verdict.** A2. Reference measures higher nDCG@10 on the admissible protocol. Author run predictions for cross-run pairing.

**Source revision.** e7ea2adfbaba8c2d27aac492e87d205000aba7b1 [Primary source](https://aclanthology.org/2023.acl-short.100/) · [Implementation](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1)

## UserKNN

**Result and provenance.** 49.9534 / 21.8864 / 22.4223 / 28.6816. Local released-project recipe using chronological Small logs, complete official Dev, and canonical stable order. Latest-50 supplied history where applicable. Standard algorithm or feature-based score.

**Data and scoring.** Resources Y. Examination Y. Metrics Y, Y, Y, Y. baseline/protocol.py:28-57,67-128; saved baseline view and rank files

**Classification and verdict.** A1. Reference measures higher nDCG@10 on the admissible protocol. Paired canonical comparison available.

**Source revision.** 2b09019d358d366503112029cad00df00cbd9d39 [Implementation](https://github.com/okabe520/MIND-Research/tree/main/MINER%20Research/baseline/level_2/userknn)
