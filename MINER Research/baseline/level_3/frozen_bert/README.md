# Frozen BERT title cosine

Uses frozen BERT-base-uncased title representations from the CLS token. Scores each candidate by cosine similarity to the mean of the raw history vectors.

## Configuration and evaluation

Standard Algorithm Implementation. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. In a CUDA environment with PyTorch 2.5.1 and Transformers 4.44.2, run python baseline/encode_titles.py --assets assets/baseline before scoring.

```powershell
python baseline/score.py frozen_bert --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py frozen_bert --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
