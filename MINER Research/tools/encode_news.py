"""Register locally trained runs and encode checkpoint-specific news features."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import resolve
from prepared_assets import digest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["fullbert", "simplified"], default="fullbert")
    p.add_argument("--run-dir", type=Path, help="Completed local run to register; checkpoint files remain in place")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--register-only", action="store_true")
    a = p.parse_args(argv)
    if a.batch_size < 1:
        p.error("--batch-size must be positive")
    alias = "fullbert_run" if a.model == "fullbert" else "simplified_run"
    if a.run_dir:
        run = a.run_dir.resolve()
        for file in ["best.json", "status.json"]:
            if not (run / file).is_file():
                p.error(f"Missing {run / file}. Complete local training before registering the run.")
        state = json.loads((run / "status.json").read_text())
        if state.get("state") != "completed" or state.get("step") != 7405:
            p.error("Run is not completed at 7,405 updates; bounded tests cannot replace a formal run.")
        bindings_file = Path(resolve("assets/run_paths.json"))
        bindings_file.parent.mkdir(parents=True, exist_ok=True)
        bindings = json.loads(bindings_file.read_text()) if bindings_file.exists() else {}
        bindings[alias] = str(run)
        bindings_file.write_text(json.dumps(bindings, indent=2), encoding="utf-8")
    else:
        run = Path(resolve("assets/" + alias))
    if a.register_only:
        print("Registered " + alias + ": " + str(run))
        return
    best_file = run / "best.json"
    if not best_file.is_file():
        p.error(f"Missing {best_file}. Train and register the run with --run-dir first.")
    best = json.loads(best_file.read_text())
    checkpoint = run / "checkpoints" / best["file"]
    if digest(checkpoint) != best["sha256"]:
        raise ValueError("Selected checkpoint hash does not match best.json")
    d = Path(resolve("assets/frozen"))
    inputs = Path(resolve("assets/fullbert_inputs"))
    out = Path(resolve("assets/audit" if a.model == "fullbert" else "assets/simplification"))
    out.mkdir(parents=True, exist_ok=True)
    name = "best_news_vectors.npy" if a.model == "fullbert" else "simplified_news_vectors.npy"
    target = out / name
    metadata = out / (name + ".json")
    fingerprint = {"checkpoint_sha256": best["sha256"], "epoch": best["epoch"], "title_ids_sha256": digest(inputs / "title_ids.npy"), "title_masks_sha256": digest(inputs / "title_masks.npy"), "model": a.model, "bert_precision": "BF16" if a.device == "cuda" else "FP32"}
    if target.exists():
        if not metadata.exists() or any(json.loads(metadata.read_text()).get(k) != v for k, v in fingerprint.items()):
            raise ValueError(f"Existing cache has different or missing provenance: {target}. Choose a fresh asset root or move that cache explicitly.")
        if digest(target) != json.loads(metadata.read_text())["vectors_sha256"]:
            raise ValueError("Checkpoint vector cache is corrupted")
        print("Existing checkpoint-specific cache verified: " + str(target))
        return
    sys.path.insert(0, str(ROOT / "src" / a.model))
    import miner as m
    np, torch = m.np, m.torch
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; select --device cpu or install the documented CUDA Torch build.")
    ti = np.load(inputs / "title_ids.npy")
    tm = np.load(inputs / "title_masks.npy")
    model = m.FullMINER(torch.from_numpy(np.load(d / "news_category.npy")).long(), torch.from_numpy(np.load(d / "category_glove.npy")), checkpointing=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(state["model"], strict=True)
    del state
    gc.collect()
    model = model.to(a.device).eval()
    temp = target.with_suffix(".partial.npy")
    vectors = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(ti), 768))
    vectors[0] = 0
    with torch.inference_mode():
        for i in range(1, len(ti), a.batch_size):
            ids = torch.from_numpy(ti[i:i+a.batch_size]).long().to(a.device)
            masks = torch.from_numpy(tm[i:i+a.batch_size]).long().to(a.device)
            # Historical CUDA validation encodes BERT in BF16, with FP32 cache/head.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                v = model.bert(input_ids=ids, attention_mask=masks).last_hidden_state[:, 0].float()
            vectors[i:i+len(v)] = v.cpu().numpy()
            if i == 1 or i % 4096 == 1:
                print(f"Encoded {min(i+a.batch_size,len(ti))}/{len(ti)}", flush=True)
    vectors.flush()
    del vectors
    os.replace(temp, target)
    fingerprint.update(vectors_sha256=digest(target), device=a.device, bert_precision="BF16" if a.device == "cuda" else "FP32", shape=[len(ti),768])
    metadata.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    print("Encoded checkpoint-specific vectors: " + str(target))


if __name__ == "__main__":
    main()
