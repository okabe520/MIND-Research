# Running the Experiments

The complete numbered workflow is in the [main README](../README.md), from clone and environment setup through every experiment. Start there.

- [Asset sources and producer/consumer relationships](Asset_Dependencies.md)
- [Experiments, result paths, and reference results](Reproduction_Matrix.md)
- [Replay entry registry](../experiments/entrypoints.json)

`verify` checks recorded results; `smoke` uses synthetic tensors; `prepare` generates actual training inputs. Run preparation before creating a training bundle. Neither a recorded-result check nor a smoke test starts training or establishes an end-to-end reproduction.

## Optional cross-epoch interest diagnostics

This diagnostic is separate from the report's final-model analysis and requires initial and all epoch checkpoint manifests. After the main workflow, use a new signal directory:

```powershell
$env:MINER_SIGNAL_OUT = Join-Path $env:MINER_ASSET_ROOT 'signal-trajectory'
python run.py replay analysis/freeze_signal_protocol --execute -- --with-trajectory
python run.py replay analysis/run_signal_ab --execute
python run.py replay analysis/signal_trajectory --execute
python run.py replay analysis/summarize_signal --execute
Remove-Item Env:MINER_SIGNAL_OUT
```

The supplementary 500-step continuation is documented in README Step 15.
