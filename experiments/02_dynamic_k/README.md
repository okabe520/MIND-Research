# Frozen Features and Adaptive K

`src/frozen/formal_core.py` implements fixed K and `floor(log2(H))` allocation, clamped to 1..32. `src/structural/` implements spectral allocation, stratified shuffles and random reconstruction. Dynamic K groups rows before attention; reconstruction forms the base bank before projecting to k slots.

```powershell
python run.py replay frozen/formal_train
python run.py replay structural/prepare_structural
python run.py replay structural/train_structural
```

`replay` prints commands; add `--execute` to run a stage.

Settings/results: [results/02_dynamic_k/configuration.json](../../results/02_dynamic_k/configuration.json), [results/02_dynamic_k/structural/configuration.json](../../results/02_dynamic_k/structural/configuration.json), [results/02_dynamic_k/summary.json](../../results/02_dynamic_k/summary.json), [results/02_dynamic_k/structural/analysis.json](../../results/02_dynamic_k/structural/analysis.json).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
