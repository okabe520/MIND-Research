# Release verification and artifact storage

The two project directories can be invoked by explicit script paths from an unrelated current working directory. Use independent environment installations for MINER and the vendored UniTRec neural runner.

| Verification | Evidence |
| --- | --- |
| Existing MINER result evidence | All committed numerical checks passed from the relocated checkout. |
| MINER model smoke | Eight synthetic and integrity checks passed, including Full versus cached scoring, shared attention, masking, and 36 entry points. |
| NOVA protocol tests | Five checks passed for feature timing, candidate alignment, score standardization, zero-weight replay and metric calculation. |
| Clean clone | MINER checks and full NOVA archived-score replay passed from a separate clone invoked outside the repository. |
| Full official Dev replay | 73,152 impressions and 2,740,998 candidates. Baseline nDCG@10 43.939407%, NOVA 44.424910%. |
| Reference GBDT recreation | The documented refit and fresh candidate-ID alignment reproduced all four official metrics exactly in the verified CPU environment. |
| Fresh neural inputs | The author split and raw identifiers match the original audit. Token IDs, target masks and EOS position arrays match the original tensors exactly. |
| Neural checkpoint load | Strict load from the Epoch 2 weights. Eight CPU-scored Dev impressions had identical ranked candidate IDs to the archived GPU output. |
| Configurable paths | Both MIND archives and BART assets were placed at different paths, with spaces. The commands ran from an unrelated working directory and wrote to explicit output paths. |
| Operating-system scope | Verification ran on Windows. The Python entry points use explicit paths. Linux and CUDA retraining in the relocated checkout require separate verification. The historical MINER training launcher uses Windows PowerShell. |

## Asset inventory

| Asset | Distribution |
| --- | --- |
| Original MIND-small Train and Dev ZIPs | Obtain from Microsoft under the dataset terms. No raw ZIPs are tracked. |
| UniTRec Epoch 2 model | Git LFS, 560,864,970 bytes. See [checkpoint guide](../checkpoints/README.md). |
| Archived neural scores and ordinal ranks | Standard Git, 13,270,138 bytes compressed. Rebuild using the Epoch 2 inference command or use for CPU replay. |
| Reference GBDT | Standard Git, 48,140 bytes. Regenerate with the documented fit command. |
| Historical MINER run assets | Result tables, experiment manifests, scripts and small records are versioned. Fresh weights can be generated for the documented principal recipes. Exact historical K=1 initialization, later historical checkpoints and full GPU caches require the corresponding archived research assets. |
| Plots and experiment evidence | Checked-in aggregate outputs and figures. Recreate active-workflow outputs in a configurable work directory. |

The historical MINER asset manifest retains provenance paths. Active MINER restore commands require an explicitly chosen source directory. NOVA resolves data, weights, cache and output locations from command-line arguments and the workspace directory. The raw historical core-matrix source archive records its original launcher and its original paths.

[MINER guide](../../MINER%20Research/README.md) · [NOVA guide](../README.md) · [Reference scores](../results/reference_metrics.json)