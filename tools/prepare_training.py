"""Create a local training directory, input fingerprints and PowerShell startup script."""

import argparse
import json
import hashlib
import shutil
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import resolve


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["fullbert", "simplified"], default="fullbert")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if os.environ.get("MINER_ASSET_OVERRIDES"):
        raise SystemExit(
            "New training requires a restored asset root, not read-only original overrides."
        )
    out = a.out.resolve()
    names = ["miner.py", "engine.py", "recovery.py", "validation.py", "worker.py"] + (
        ["checkpoint_admin.py", "checkpoint_store.py"] if a.model == "simplified" else []
    )
    manifest = json.loads((ROOT / "checkpoints/assets_manifest.json").read_text())
    ids = [
        "frozen/full_data.json",
        "frozen/news_category.npy",
        "frozen/category_glove.npy",
        "frozen/bert/model.safetensors",
        "frozen/bert/revision.json",
        "frozen/bert/config.json",
        "frozen/bert/tokenizer.json",
        "fullbert_inputs/title_ids.npy",
        "fullbert_inputs/title_masks.npy",
    ] + [f"frozen/groups_epoch{i}.npy" for i in range(5)]
    selected = [next(x for x in manifest["assets"] if x["id"] == i) for i in ids]
    plan = {
        "model": a.model,
        "bundle": str(out),
        "inputs": [x["id"] for x in selected],
        "source": names,
        "training_started": False,
        "training_environment": "Windows, Python 3.11, torch 2.5.1+cu121, CUDA BF16",
        "strict_resume": "Resume requires the checkpoint source/environment fingerprints to match.",
    }
    if a.plan:
        print(json.dumps(plan, indent=2))
        return
    if out.exists():
        raise SystemExit("Choose a NEW output directory; refusing overwrite.")
    inputs = {str(Path(resolve("assets/" + x["id"])).resolve()): x["sha256"] for x in selected}
    for f, h in inputs.items():
        if not Path(f).is_file() or sha(f) != h:
            raise SystemExit("Missing/changed input: " + f)
    code = out / "code"
    code.mkdir(parents=True)
    run = out / "runs/new-run"
    run.mkdir(parents=True)
    for n in names:
        shutil.copy2(ROOT / "src" / a.model / n, code / n)
    for n in ["monitor.py", "operations.py"]:
        shutil.copy2(ROOT / "src/local_runtime" / n, code / n)
    if a.model == "simplified":
        shutil.copy2(ROOT / "configs/simplified_storage_budget.json", out / "storage_budget.json")
    write(out / "input_fingerprints.json", inputs)
    write(
        out / "manifest.json",
        {
            "version": "miner-local-v1",
            "files": {str(f.relative_to(out)): sha(f) for f in code.glob("*.py")},
            "inputs": inputs,
        },
    )
    cfg = {
        "checkpoint_seconds": 900,
        "test_step_limit": 8,
        "user_confirmed_formal_start": True,
        "engine_variant": "optimized",
        "manifest_hash": sha(out / "manifest.json"),
        "verification": False,
    }
    write(run / "config.json", cfg)
    write(run / "config.sha.json", {"sha256": sha(run / "config.json")})
    write(
        run / "policy.json",
        json.loads((ROOT / "configs/training_policy.json").read_text(encoding="utf-8")),
    )
    # Capture the selected asset directory in the local startup script.
    asset_root = str(Path(os.environ.get("MINER_ASSET_ROOT", ROOT / "assets")).resolve())
    ps = (
        'param([string]$Python="python", [switch]$Resume)\n$ErrorActionPreference="Stop"\n$repo='
        + "'"
        + str(ROOT).replace("'", "''")
        + "'"
        + (
            '\n$env:PYTHONPATH=($repo+"/src")+[IO.Path]::PathSeparator+$env:PYTHONPATH\n'
            '$env:PYTHONDONTWRITEBYTECODE="1"\n$argsList=@((Join-Path $PSScriptRoot '
            '"code/worker.py"),"run","--run-dir",(Join-Path $PSScriptRoot '
            '"runs/new-run"))\nif($Resume){$argsList+="--resume"}\n& $Python @argsList\nexit'
            " $LASTEXITCODE\n"
        )
    )
    ps = ps.replace(
        '$env:PYTHONDONTWRITEBYTECODE="1"',
        "$env:MINER_ASSET_ROOT="
        + chr(39)
        + asset_root.replace(chr(39), chr(39) * 2)
        + chr(39)
        + '\n$env:PYTHONDONTWRITEBYTECODE="1"',
    )
    (out / "Start-Training.ps1").write_text(ps, encoding="utf-8")
    write(out / "preparation_receipt.json", plan)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
