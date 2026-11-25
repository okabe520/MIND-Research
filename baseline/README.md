# MIND-small baselines

Scores are percentages. Each entry links to its configuration, results and execution instructions.

## Internal validation

The chronological holdout is November 14 with 30,270 impressions and 1,222,429 candidates.

| Level | Model | AUC | MRR | nDCG@5 | nDCG@10 | Verification |
|---|---|---:|---:|---:|---:|---|
| 1 | [Smoothed article CTR](level_1/ctr/README.md) | 57.3909 | 23.4460 | 24.1099 | 30.2826 | Internal and full Dev |
| 1 | [Time-decayed popularity](level_1/decayed_popularity/README.md) | 51.7161 | 21.6987 | 21.9270 | 28.0204 | Internal and full Dev |
| 1 | [Click popularity](level_1/popularity/README.md) | 51.6296 | 21.5106 | 21.6906 | 27.7893 | Internal and full Dev |
| 2 | [Cornac BPR](level_2/bpr_recommenders/README.md) | 49.8700 | 20.7733 | 20.7917 | 26.8914 | Internal and full Dev |
| 2 | [ItemKNN](level_2/itemknn/README.md) | 50.4434 | 20.6679 | 20.7020 | 26.7710 | Internal and full Dev |
| 2 | [UserKNN](level_2/userknn/README.md) | 50.2486 | 20.5497 | 20.5670 | 26.5889 | Internal and full Dev |
| 3 | [Metadata GBDT](level_3/gbdt_metadata/README.md) | 62.0197 | 27.6254 | 29.3355 | 35.3163 | Internal and full Dev |
| 3 | [GBDT with previous-day CTR](level_3/gbdt_recent_ctr/README.md) | 61.5767 | 27.5208 | 29.0773 | 35.2840 | Internal and full Dev |
| 3 | [GBDT with article exposure count](level_3/gbdt_exposure/README.md) | 61.6430 | 27.3147 | 28.9386 | 34.9946 | Internal and full Dev |
| 3 | [Metadata logistic regression](level_3/logistic_metadata/README.md) | 61.9665 | 26.8059 | 28.3864 | 34.7190 | Internal and full Dev |
| 3 | [Title TF-IDF cosine](level_3/tfidf/README.md) | 57.7988 | 26.8986 | 28.3688 | 34.1540 | Internal and full Dev |
| 3 | [Hierarchical category frequency](level_3/hierarchical_category/README.md) | 59.5239 | 26.3119 | 27.8712 | 33.9538 | Internal and full Dev |
| 3 | [Subcategory frequency](level_3/subcategory_frequency/README.md) | 58.4366 | 26.0303 | 27.4820 | 33.5302 | Internal and full Dev |
| 3 | [Category frequency](level_3/category_frequency/README.md) | 57.5858 | 23.9992 | 25.0609 | 31.3092 | Internal and full Dev |
| 3 | [Frozen BERT title cosine](level_3/frozen_bert/README.md) | 51.8617 | 21.8673 | 22.1874 | 28.0787 | Internal and full Dev |

## Official Dev

November 15 contains 73,152 impressions and 2,740,998 candidates. Official Dev uses original candidate position for score ties. Each model receives at most the last 50 supplied historical clicks.

| Level | Model | AUC | MRR | nDCG@5 | nDCG@10 | Verification |
|---|---|---:|---:|---:|---:|---|
| 1 | [Smoothed article CTR](level_1/ctr/README.md) | 52.3078 | 22.2906 | 22.8022 | 29.3212 | Internal and full Dev |
| 1 | [Time-decayed popularity](level_1/decayed_popularity/README.md) | 49.7322 | 21.4586 | 21.6702 | 28.0021 | Internal and full Dev |
| 1 | [Click popularity](level_1/popularity/README.md) | 49.7061 | 21.3619 | 21.5827 | 27.9107 | Internal and full Dev |
| 2 | [UserKNN](level_2/userknn/README.md) | 49.9534 | 21.8864 | 22.4223 | 28.6816 | Internal and full Dev |
| 2 | [ItemKNN](level_2/itemknn/README.md) | 49.8596 | 21.7609 | 22.2393 | 28.5059 | Internal and full Dev |
| 2 | [Cornac BPR](level_2/bpr_recommenders/README.md) | 49.9227 | 21.3912 | 21.6233 | 27.9481 | Internal and full Dev |
| 3 | [GBDT with previous-day CTR](level_3/gbdt_recent_ctr/README.md) | 62.0641 | 29.8879 | 32.5197 | 38.4955 | Internal and full Dev |
| 3 | [Metadata GBDT](level_3/gbdt_metadata/README.md) | 61.8326 | 29.8316 | 32.4636 | 38.4184 | Internal and full Dev |
| 3 | [Hierarchical category frequency](level_3/hierarchical_category/README.md) | 61.6974 | 29.7912 | 32.4379 | 38.4127 | Internal and full Dev |
| 3 | [GBDT with article exposure count](level_3/gbdt_exposure/README.md) | 61.5836 | 29.7373 | 32.4315 | 38.3677 | Internal and full Dev |
| 3 | [Metadata logistic regression](level_3/logistic_metadata/README.md) | 62.3963 | 29.7742 | 32.2389 | 38.3579 | Internal and full Dev |
| 3 | [Subcategory frequency](level_3/subcategory_frequency/README.md) | 60.2962 | 29.3031 | 31.8646 | 37.7772 | Internal and full Dev |
| 3 | [Category frequency](level_3/category_frequency/README.md) | 59.6830 | 27.1584 | 29.0886 | 35.3493 | Internal and full Dev |
| 3 | [Title TF-IDF cosine](level_3/tfidf/README.md) | 55.5074 | 26.4261 | 27.8703 | 34.0845 | Internal and full Dev |
| 3 | [Frozen BERT title cosine](level_3/frozen_bert/README.md) | 55.1846 | 24.8537 | 26.2454 | 32.1076 | Internal and full Dev |

## Data and execution

Obtain the [MIND-small Train and Dev ZIPs](https://msnews.github.io/) and place them under `raw/` in a writable asset directory. The chronological scoring entry point builds its own dataset views. Install the CPU dependencies with python -m pip install -r baseline/requirements-cpu.txt. The model pages give extra dependencies and execution commands. See [evaluation records](verification_records/README.md) for metric definitions and tie handling.
