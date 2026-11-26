# UniTRec reproduction record

The reproduction executed the [pinned UniTRec implementation](https://github.com/Veason-silverbullet/UniTRec/tree/e7ea2adfbaba8c2d27aac492e87d205000aba7b1) with a single-GPU equivalent implementation of the author's two-rank logical batch. The run completed 3,634 logical updates and 3,631 optimizer updates after three mixed-precision skips. Internal validation selected Epoch 2.

| Metric | Paper (%) | Reproduction (%) |
| --- | ---: | ---: |
| AUC | — | 69.2199 |
| MRR | 33.76 | 33.9880 |
| nDCG@5 | 37.63 | 37.9766 |
| nDCG@10 | 43.74 | 43.9394 |

Official Dev contains 73,152 impressions, 2,740,998 candidate slots and 2,214 empty histories. nDCG@10's 95% user-cluster interval is [43.6919, 44.1790]%. The reference checkpoint was selected on the author's 2,500-impression validation holdout within Train. Actual evaluation ranked both normalized author scores and validated candidate ordering.

| Epoch | Generative loss | Discriminative loss | Total loss | Internal nDCG@10 (%) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.3472 | 1.3345 | 2.6817 | 50.0293 |
| 2 | 1.2086 | 1.2078 | 2.4164 | 51.4490 |

The recorded run used 5.14 hours, including 77.8 minutes for official Dev scoring and metric calculation. The single-GPU runtime retained BART initialization, four negatives per positive, both objectives, FP16 training and FP32 evaluation. Equivalent attention kernels and removal of padded computation reduced resource use. The original experiment records are provided below.

[Actual configuration](../configs/executed_config.json) · [Selection](../experiments/unitrec/selection.json) · [Training steps](../experiments/unitrec/training_steps.json) · [Evaluation and resources](../experiments/unitrec/completion.json) · [NOVA guide](../README.md)
