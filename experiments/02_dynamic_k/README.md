# Frozen-BERT Dynamic K and structural allocation

Frozen raw CLS and three seeds20261023/24/25. `formal_train` executes its original pilot and matrix when explicitly authorized; it is NOT a safe import. Run frozen preparation, then formal_train, then `python run.py verify` for the reported internal metrics. Structural order: prepare_structural, train_structural, analyze_structural. Preserve the original full schedule because its selection/control dependencies matter. Primary structural comparison is reconstruction32 vs adaptive090; random reconstruction and bucket scheduling are not the original full-BERT model.

**Source stages:** `frozen/formal_train`, `structural/prepare_structural`, `structural/train_structural`, `structural/analyze_structural`.

**Plan command:** `python run.py replay frozen/formal_train` (does not execute).

**Configuration:** [results/02_dynamic_k/configuration.json](../../results/02_dynamic_k/configuration.json), [results/02_dynamic_k/selected_lr.json](../../results/02_dynamic_k/selected_lr.json), [results/02_dynamic_k/structural/configuration.json](../../results/02_dynamic_k/structural/configuration.json).

**Evidence:** [results](../../results/02_dynamic_k).

**External assets:** `frozen + structural`, `frozen`, plus the dependency caches in the experiment manifest. See [reproduction instructions](../../docs/Reproducing.md).
