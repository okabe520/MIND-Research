import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from protocol import write_view

BASELINE = Path(__file__).resolve().parent
MODELS = BASELINE / "verified_results" / "models.json"


def main():
    parser = argparse.ArgumentParser(description="Run a chronological MIND-small baseline.")
    parser.add_argument("model")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("internal", "dev"), default="dev")
    args = parser.parse_args()
    registry = json.loads(MODELS.read_text(encoding="utf8"))
    if args.model not in registry:
        parser.error(f"Available models: {', '.join(registry)}")
    spec = registry[args.model]
    assets, output = args.assets.resolve(), args.out.resolve()
    raw = assets / "raw"
    data_path = write_view(assets, args.split)
    out = output / args.split / args.model
    if (out / "metrics.json").exists():
        raise FileExistsError(out / "metrics.json")
    paths = {"--data": [data_path], "--out": [out], "--root": [output / args.split],
             "--news-zips": [raw/"MINDsmall_train.zip", raw/"MINDsmall_dev.zip"],
             "--vectors": [assets/"bert_cls.npy"], "--encoding": [assets/"encoding.json"]}
    recipe = BASELINE / spec["path"] / "recipe.py"
    command = [sys.executable, str(recipe)]
    for flag in spec["arguments"]:
        command.extend([flag, *map(str, paths[flag])])
    for dependency in spec.get("dependencies", []):
        if not (output / args.split / dependency / "per_impression.npz").is_file():
            parser.error(f"Run {dependency} for {args.split} in the same output directory first")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(BASELINE), os.environ.get("PYTHONPATH","")]),
               MIND_BASELINE_SPLIT=args.split, PYTHONDONTWRITEBYTECODE="1")
    started = perf_counter()
    subprocess.run(command, check=True, env=env)
    print(f"{args.model} completed in {perf_counter()-started:.1f} seconds")

if __name__ == "__main__":
    main()
