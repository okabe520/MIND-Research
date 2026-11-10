# Independent Category-Pooling Training

`src/simplified/miner.py` trains its own BERT encoder and category coefficient. Its head has neither interest codes nor a weighted predictor. `simple_analysis_audit`, `simple_analysis_inference` and `simple_analysis_statistics` compare the two trained encoders and pooling operators.

```powershell
python run.py training-bundle --model simplified --out outputs/category
```

Training setup writes a local startup script.

Settings/results: [configs/training_policy.json](../../configs/training_policy.json), [results/04_simplified_training/status.json](../../results/04_simplified_training/status.json), [results/04_simplified_training/analysis/main_results.json](../../results/04_simplified_training/analysis/main_results.json).

Stage dependencies: [Running the experiments](../../docs/Reproducing.md).
