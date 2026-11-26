# NOVA checkpoints and replay assets

| Asset | Origin | Location and format |
| --- | --- | --- |
| `unitrec_epoch2.bin` | Independently trained pinned UniTRec, selected through author internal validation | Git LFS in this directory. PyTorch state dictionary, 560,864,970 bytes. |
| `reference_gbdt.joblib` | Reference HistGradientBoostingClassifier fit using MIND-small prior-day features | This directory. scikit-learn 1.6.1 and joblib serialization. |
| `unitrec_dev_scores.npz` | Selected UniTRec Epoch 2 inference | [Results](../results/unitrec_dev_scores.npz). Compressed standardized scores, ordinal ranks and archive alignment record. |
| BART-base | Original general-purpose pretrained resource | [Model files](https://huggingface.co/facebook/bart-base/tree/main). Place the config, vocabulary, tokenizer, merges and model.safetensors in the directory passed with `--bart-dir`. |

From the repository checkout, obtain the neural weight using:

```text
git lfs install
git lfs pull --include="NOVA Research/checkpoints/unitrec_epoch2.bin"
git lfs ls-files
```

The file is a large Git LFS object. A file that starts with `version https://git-lfs.github.com/spec/v1` is a pointer. Download its content before prediction. Git LFS checks the content digest recorded in the pointer. Load checkpoints from trusted sources. The score-only route uses the archived NPZ and the GBDT without a neural model download.
