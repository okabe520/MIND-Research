# Smoothed article CTR

Scores each article by its historical click rate with 20 prior exposures at the global training CTR. Unseen articles receive that same global prior.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt.

```powershell
python baseline/score.py ctr --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py ctr --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
