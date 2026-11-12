"""Generate MIND temporal records, pinned resources, tokens, negative groups and optional frozen features."""

import argparse
import ast
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/frozen")]
from project_paths import resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device for frozen BERT encoding; token/data preparation is CPU-only")
    p.add_argument("--skip-frozen", action="store_true", help="Prepare every Full-BERT training input without encoding frozen CLS vectors")
    p.add_argument("--encoding-batch", type=int, default=128)
    p.add_argument("--check", action="store_true", help="Validate existing generated training inputs without downloads")
    a = p.parse_args()
    if a.encoding_batch < 1:
        p.error("--encoding-batch must be positive")
    if os.environ.get("MINER_ASSET_OVERRIDES"):
        p.error("Preparation writes new assets. Unset MINER_ASSET_OVERRIDES and choose MINER_ASSET_ROOT.")
    if a.check:
        from prepared_assets import validate_inputs
        print(json.dumps(validate_inputs(frozen=not a.skip_frozen, hash_files=False), indent=2))
        return
    d = Path(resolve("assets/frozen"))
    for n in ["MINDsmall_train.zip", "MINDsmall_dev.zip"]:
        if not (d / "raw" / n).is_file():
            raise FileNotFoundError(f"Missing original dataset: {d / 'raw' / n}\nDownload the compressed ZIP from https://msnews.github.io/ . See README stage 3.")
    if not a.skip_frozen:
        import torch
        if a.device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA is unavailable. Install the documented cu121 Torch build, use --device cpu, or --skip-frozen for CPU training-input preparation.")
    d.mkdir(parents=True, exist_ok=True)
    modeldir = d / "bert"
    modeldir.mkdir(exist_ok=True)
    pin = (ROOT / "configs/bert_revision.json").read_text()
    target = modeldir / "revision.json"
    if target.exists() and json.loads(target.read_text()) != json.loads(pin):
        raise ValueError("BERT revision differs. Choose a new asset root; do not mix encoder revisions.")
    target.write_text(pin, encoding="utf-8")
    os.environ.update(MINER_PREPARE_DEVICE=a.device, MINER_PREPARE_BATCH=str(a.encoding_batch), MINER_SKIP_FROZEN="1" if a.skip_frozen else "0")
    print("Preparing original data and public BERT/GloVe resources; existing complete stages are reused.", flush=True)
    runpy.run_path(str(ROOT / "src/frozen/formal_prepare.py"), run_name="__main__")
    import numpy as np
    tree = ast.parse((ROOT / "src/frozen/formal_train.py").read_text(encoding="utf-8-sig"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_groups")
    scope = {"ROOT": d, "events": json.loads((d / "full_data.json").read_text())["events"], "np": np, "json": json, "hashlib": hashlib}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<build_groups>", "exec"), scope)
    for epoch in range(5):
        scope["build_groups"](epoch)
    # Tokenization is independent of CUDA and must not initialize a trainer.
    from transformers import AutoTokenizer
    data = json.loads((d / "full_data.json").read_text())
    out = Path(resolve("assets/fullbert_inputs"))
    out.mkdir(parents=True, exist_ok=True)
    titles = [""] * (len(data["ids"]) + 1)
    for news, ix in data["ids"].items():
        titles[ix] = data["news"][news][0]
    tok = AutoTokenizer.from_pretrained(modeldir, local_files_only=True)
    tokens = tok(titles, max_length=20, truncation=True, padding="max_length", return_tensors="np")
    for name, source, dtype in [("title_ids.npy", "input_ids", np.int32), ("title_masks.npy", "attention_mask", np.int8)]:
        arr = tokens[source].astype(dtype)
        arr[0] = 0
        dest = out / name
        if dest.exists() and not np.array_equal(np.load(dest, allow_pickle=False), arr):
            raise ValueError(f"Existing token array differs: {dest}. Use a new asset root.")
        with dest.with_suffix(".partial").open("wb") as f:
            np.save(f, arr)
        os.replace(dest.with_suffix(".partial"), dest)
    from prepared_assets import validate_inputs
    fingerprints = validate_inputs(frozen=not a.skip_frozen)
    report = {"schema": "miner-preparation-v1", "inputs": fingerprints, "bert_revision": json.loads(pin), "frozen_features": not a.skip_frozen, "official_dev_labels_read": False, "negative_sampling_seed": "20261023+epoch"}
    dest = Path(resolve("assets/preparation.json"))
    dest.with_suffix(".partial").write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(dest.with_suffix(".partial"), dest)
    print("PREPARED: training inputs validated; manifest: " + str(dest), flush=True)


if __name__ == "__main__":
    main()
