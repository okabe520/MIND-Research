# Head and Ranking-Signal Analysis

`src/analysis/signal_mechanisms.py` measures logit variance, attention differences, interest cosine and predictor gates. `miner_post_inference.py` encodes trained vectors and inspects fixed ranking-error cases. `miner_post_audit.py` and `miner_post_statistics.py` produce history/category diagnostics.

```powershell
python run.py replay analysis/freeze_signal_protocol
python run.py replay analysis/run_signal_ab
python run.py replay analysis/summarize_signal
```

`replay` prints commands; add `--execute` to run a stage.

Settings/results: [results/03_head_analysis/protocol.json](../../results/03_head_analysis/protocol.json), [results/03_head_analysis/logit_summary.json](../../results/03_head_analysis/logit_summary.json), [results/03_head_analysis/ranking_summary.json](../../results/03_head_analysis/ranking_summary.json).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
