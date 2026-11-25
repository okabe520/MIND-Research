# Category frequency

Counts history articles in the candidate's category. This provides a per-impression preference score from taxonomy labels.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under F:/mind/raw. Use Python 3.11 and install baseline/requirements-cpu.txt.

```powershell
python baseline/score.py category_frequency --assets F:/mind --out F:/baseline-results --split internal
python baseline/score.py category_frequency --assets F:/mind --out F:/baseline-results --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
