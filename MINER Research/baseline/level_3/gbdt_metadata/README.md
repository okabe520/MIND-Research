# Metadata GBDT

Fits a histogram gradient-boosted classifier to smoothed CTR and category and subcategory history frequencies. Training features are generated from earlier days and the model predicts click probability.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. Score ctr for the same split and output directory first.

```powershell
python baseline/score.py gbdt_metadata --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py gbdt_metadata --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
