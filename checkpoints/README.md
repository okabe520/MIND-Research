# Model and Data Assets

Follow [README stages 3-5](../README.md) to download the original MIND-small ZIPs, generate intermediate arrays, train models, and encode the selected checkpoints. The documented workflow generates intermediate files locally; no private model, token array, sampling group, or vector cache from the original developer is required.

`assets_manifest.json` records historical asset paths and hashes. `python run.py assets list` lists that historical inventory; `assets restore` is an optional exact-restoration tool for an already available archive. It is not part of fresh reproduction. Newly generated training assets are validated by preparation/training-bundle and fingerprinted locally for safe resume.

Store data, trained checkpoints, and generated caches outside Git. See [Asset Dependencies](../docs/Asset_Dependencies.md) for sources and producers.
