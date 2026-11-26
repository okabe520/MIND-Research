# Cornac BPR

Fits user and item factors with item bias to positive training clicks. Bayesian personalized ranking learns relative preferences from sampled observed and unobserved items.

## Configuration and evaluation

Cornac BPR estimator and local impression scorer. [Settings](config/settings.json), [internal validation](results/internal.json), [official Dev](results/dev.json) and [verification](verification/checks.json) record the execution and results.

## Reproduction

Place the two MIND-small ZIPs under assets/baseline/raw. Use Python 3.11 and install baseline/requirements-cpu.txt. Install cornac==3.2.0.

```powershell
python baseline/score.py bpr_recommenders --assets assets/baseline --out outputs/baseline --split internal
python baseline/score.py bpr_recommenders --assets assets/baseline --out outputs/baseline --split dev
```

Metrics and candidate scores are written under the selected split. The Dev run also writes a rank file for each original impression.
