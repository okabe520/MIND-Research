# Four fixed-checkpoint scoring interventions

Fast entry: `python run.py compare --device cpu --limit 8`. Full, category, uniform and shared-content use the SAME Full-BERT checkpoint/vectors. Archived signal coverage computes the original full-data population scores as well. No re-training; H=0 scores remain zero until the separately defined fallback.

**Source stages:** `analysis/signal_full_coverage`, `analysis/signal_coverage_shared`, `analysis/signal_shared_followup`.

**Plan command:** `python run.py replay analysis/signal_full_coverage` (does not execute).

**Configuration:** [results/03_head_analysis/protocol.json](../../results/03_head_analysis/protocol.json).

**Evidence:** [results](../../results/05_scoring_methods).

**External assets:** `fullbert_run`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
