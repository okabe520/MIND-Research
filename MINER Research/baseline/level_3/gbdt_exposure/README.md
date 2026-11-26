# GBDT with article exposure count

Adds cumulative exposure count to the metadata features as a measure of article visibility. The model fits candidate click labels with histogram gradient boosting.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. Score ctr for the same split and output directory first.

```powershell
python baseline/score.py gbdt_exposure --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py gbdt_exposure --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
