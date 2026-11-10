# Interest heads and ranking attribution

Use internal validation and the Full-BERT trained vector cache. Audit/inference precede statistics. Freeze the signal protocol, then run attribution AB, summarize, coverage, shared followup/shared coverage, extra statistics. Median head cosine is conditional on H>1, n1959; head similarity alone is not proof of removable causal function.

**Source stages:** `analysis/miner_post_audit`, `analysis/miner_post_inference`, `analysis/miner_post_statistics`, `analysis/freeze_signal_protocol`, `analysis/run_signal_ab`, `analysis/summarize_signal`, `analysis/signal_full_coverage`, `analysis/signal_shared_followup`, `analysis/signal_coverage_shared`, `analysis/signal_extra_statistics`.

**Plan command:** `python run.py replay analysis/miner_post_audit` (does not execute).

**Configuration:** [results/03_head_analysis/protocol.json](../../results/03_head_analysis/protocol.json).

**Evidence:** [results](../../results/03_head_analysis).

**External assets:** `fullbert_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
