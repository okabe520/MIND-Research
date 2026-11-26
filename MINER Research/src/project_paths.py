"""Resolve code, data and output paths from project settings."""

import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(logical):
    """Resolve a logical code/assets/outputs path using environment overrides."""
    logical = logical.replace("\\", "/").strip("/")
    if logical == "python":
        return sys.executable
    bits = logical.split("/")
    if bits[0] == "code":
        return str(ROOT / "src" / Path(*bits[1:]))
    if bits[0] == "outputs":
        return str(Path(os.environ.get("MINER_OUTPUT_ROOT", ROOT / "outputs")).joinpath(*bits[1:]))
    if bits[0] == "assets":
        base = Path(os.environ.get("MINER_ASSET_ROOT", ROOT / "assets"))
        bindings = base / "run_paths.json"
        overrides = json.loads(bindings.read_text(encoding="utf-8-sig")) if bindings.exists() else {}
        overrides.update(json.loads(os.environ.get("MINER_ASSET_OVERRIDES", "{}")))
        for alias, variable in {"signal": "MINER_SIGNAL_OUT", "simplification": "MINER_SIMPLE_ANALYSIS_OUT", "inference_benchmark": "MINER_INFERENCE_BENCH_OUT", "final_study": "MINER_FINAL_STUDY_OUT", "shrinkage": "MINER_SHRINK_OUT", "structural": "STRUCTURAL_ROOT"}.items():
            if os.environ.get(variable):
                overrides.setdefault(alias, os.environ[variable])
        if len(bits) > 1 and bits[1] in overrides:
            return str(Path(overrides[bits[1]]).joinpath(*bits[2:]))
        return str(Path(os.environ.get("MINER_ASSET_ROOT", ROOT / "assets")).joinpath(*bits[1:]))
    return str(ROOT.joinpath(*bits))


_recorded_index = None


def recorded(path):
    """Map locations stored in checkpoint metadata to configured asset files."""
    global _recorded_index
    value = str(path).replace("\\", "/")
    if _recorded_index is None:
        manifest = json.loads(
            (ROOT / "checkpoints/assets_manifest.json").read_text(encoding="utf-8")
        )
        _recorded_index = {
            x["original_location"].replace("\\", "/").lower(): x["relative_path"]
            for x in manifest["assets"]
        }
    rel = _recorded_index.get(value.lower())
    return Path(resolve("assets/" + rel)) if rel else Path(path)


def best_predictions(run):
    """Return predictions from the selected internal-validation epoch."""
    run = Path(run)
    epoch = json.loads((run / "best.json").read_text(encoding="utf-8-sig"))["epoch"]
    return run / f"validation_epoch{epoch}.npz"
