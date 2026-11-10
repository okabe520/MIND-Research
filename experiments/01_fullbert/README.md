# Full-BERT MINER

`src/fullbert/miner.py` defines the BERT encoder, candidate-conditioned Poly Attention and weighted predictor. `engine.py` performs 32-item microbatches; `recovery.py` stores optimizer, RNG and sampling state.

```powershell
python run.py training-bundle --model fullbert --out outputs/fullbert
```

Training setup writes a local startup script.

Settings/results: [configs/fullbert/configuration.json](../../configs/fullbert/configuration.json), [configs/training_policy.json](../../configs/training_policy.json), [results/01_fullbert/](../../results/01_fullbert/).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
