# GBDT with previous-day CTR

Adds previous-day smoothed CTR to the three metadata features. Histogram boosting optimizes binary log loss using the same chronological feature construction.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. Score ctr for the same split and output directory first.

```powershell
python baseline/score.py gbdt_recent_ctr --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py gbdt_recent_ctr --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
