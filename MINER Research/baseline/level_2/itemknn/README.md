# ItemKNN

Builds a binary training click matrix and compares items by cosine similarity. The score sums the top 20 similarities between the candidate and distinct clicked history items, excluding self-matches.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt.

```powershell
python baseline/score.py itemknn --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py itemknn --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
