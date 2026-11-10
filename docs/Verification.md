# Consolidation verification

- Recomputed included full per-impression metrics: Full-BERT, independent simplified model, uniform/category/shared interventions, empty-history fallback, frozen fixed32/dynamic three-seed means.
- Rechecked structural fixed32/adaptive090 means and seed SD against the preserved comparison table.
- Recomputed all27 workload speed ratios from both raw sweeps. Observed range0.907645–13.194378; not a universal speedup claim.
- Rebuilt9 final SVGs; all are byte-identical to the published files.
- Checked59 historical source modules against originals after explicit portability-only normalization. Original model/training arithmetic is unchanged; original frozen sources also match their historical source-hash manifest.
- CPU smoke: full forward vs category-cached full matching, empty-history zeros/finite values, single-item dot product, padding invariance, all source compilation, entry/config/result/figure paths.
-8 real internal-validation impressions,4 scoring methods: maximum saved-score difference0.000041962 (CPU vs historical CUDA arithmetic), all per-impression metric differences0. Details in inference_equivalence.json.
- Assembled both Full-BERT and independent simplified local training bundles. Checked worker help, manifest hashes, imports, and PowerShell syntax. No Trainer object was instantiated and no training worker was started.

No long training, full BERT encoding, new CUDA efficiency benchmark, official-dev evaluation, or complete inference dataset rerun was performed. Dependency installation was not repeated; observed package versions are recorded separately from the historical training environment. Original checkpoints and experiment records were not modified. Original strict resume remains tied to its original source/environment; no integrity checks were bypassed.

The ZIP was extracted to a new directory; metrics, CPU smoke, file integrity, replay planning and training-preparation planning all passed there. Archive/source identities are listed in repository and external asset manifests. The shared DOCX is an unchanged archival copy; local audit Markdown files are provided separately for portable reading.
