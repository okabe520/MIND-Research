# Hierarchical category frequency

Scores category preferences from the current impression's reading history. Subcategory frequency drives ranking, with parent-category frequency used as the secondary key.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. Score subcategory_frequency for the same split and output directory first.

```powershell
python baseline/score.py hierarchical_category --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py hierarchical_category --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
