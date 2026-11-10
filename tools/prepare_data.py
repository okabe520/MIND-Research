"""Prepare the pinned BERT inputs, temporal data split and per-epoch negative groups."""

import sys
import os
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/frozen")]
from project_paths import resolve

if __name__ == "__main__":
    d = Path(resolve("assets/frozen"))
    raw = d / "raw"
    for n in ["MINDsmall_train.zip", "MINDsmall_dev.zip"]:
        if not (raw / n).is_file():
            raise SystemExit("Obtain licensed MIND-small ZIP first: " + str(raw / n))
    rev = ROOT / "configs/bert_revision.json"
    target = d / "bert/revision.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    pinned = json.loads(rev.read_text())
    if target.exists() and json.loads(target.read_text()) != pinned:
        raise SystemExit("BERT revision differs; choose a new asset root.")
    if not target.exists():
        target.write_bytes(rev.read_bytes())
    # Preparation includes CUDA encoding of all frozen news vectors.
    runpy.run_path(str(ROOT / "src/frozen/formal_prepare.py"), run_name="__main__")
    import ast
    import hashlib
    import numpy as np

    tree = ast.parse((ROOT / "src/frozen/formal_train.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_groups")
    scope = {
        "ROOT": d,
        "events": json.loads((d / "full_data.json").read_text())["events"],
        "np": np,
        "json": json,
        "hashlib": hashlib,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<build_groups>", "exec"), scope)
    for epoch in range(5):
        scope["build_groups"](epoch)
    sys.path.insert(0, str(ROOT / "src/fullbert_prepare"))
    sys.argv = ["run.py", "prepare"]
    runpy.run_path(str(ROOT / "src/fullbert_prepare/run.py"), run_name="__main__")
