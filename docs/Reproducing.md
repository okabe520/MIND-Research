# Running the Experiments

The complete numbered workflow is in the [main README](../README.md), from clone and environment setup through every experiment. Start there.

- [Asset sources and producer/consumer relationships](Asset_Dependencies.md)
- [Experiments, result paths, and executed versus unverified stages](Reproduction_Matrix.md)
- [Replay entry registry](../experiments/entrypoints.json)

`verify` checks recorded results; `smoke` uses synthetic tensors; `prepare` generates actual training inputs. Run preparation before creating a training bundle. Neither a recorded-result check nor a smoke test starts training or establishes an end-to-end reproduction.
