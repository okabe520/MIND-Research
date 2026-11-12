"""Report setup and asset readiness without launching preparation or training."""

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", action="store_true", help="Validate generated training arrays and sampling rules")
    a = p.parse_args()
    versions = {}
    for package in ["numpy", "torch", "transformers", "scipy", "scikit-learn", "psutil", "matplotlib"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "MISSING: install requirements.txt and the selected Torch build"
    result = {"python": sys.version, "packages": versions, "asset_root": resolve("assets"), "stages": {}}
    for label, required in {
        "original_data": ["frozen/raw/MINDsmall_train.zip", "frozen/raw/MINDsmall_dev.zip"],
        "training_inputs": ["preparation.json", "fullbert_inputs/title_ids.npy", "fullbert_inputs/title_masks.npy", "frozen/groups_epoch4.npy"],
        "frozen_experiments": ["frozen/bert_cls.npy", "frozen/encoding.json"],
        "trained_fullbert": ["fullbert_run/best.json"],
        "trained_cache": ["audit/best_news_vectors.npy"],
    }.items():
        missing = [resolve("assets/" + name) for name in required if not Path(resolve("assets/" + name)).is_file()]
        result["stages"][label] = {"ready": not missing, "missing": missing}
    if a.inputs:
        from prepared_assets import validate_inputs
        result["validated_inputs"] = validate_inputs(hash_files=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
