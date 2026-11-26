# Subcategory frequency

Counts the candidate's category–subcategory pair in the supplied click history. The matching count serves as the ranking score.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt.

```powershell
python baseline/score.py subcategory_frequency --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py subcategory_frequency --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
