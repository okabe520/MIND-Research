"""Prepare the bounded continuation from a completed local final checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from project_paths import ROOT, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check local continuation prerequisites without generating files or starting training")
    args = parser.parse_args()
    out = Path(resolve("assets/continuation"))
    run = Path(resolve("assets/fullbert_run"))
    required = [run / "status.json", run / "checkpoints/latest.json", run / "validation_epoch5.npz"]
    required += [Path(resolve("assets/" + name)) for name in ["frozen/full_data.json", "frozen/news_category.npy", "frozen/category_glove.npy", "fullbert_inputs/title_ids.npy", "fullbert_inputs/title_masks.npy"]]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        parser.error("Complete and register the five-epoch Full-BERT run from README Step 5 first. Missing: " + ", ".join(missing))
    status = json.loads((run / "status.json").read_text())
    if status.get("state") != "completed" or status.get("step") != 7405:
        parser.error("Continuation requires a completed Full-BERT run at update 7,405; a bounded smoke run is not sufficient.")
    latest = json.loads((run / "checkpoints/latest.json").read_text())["generations"]
    final = next((x for x in latest if x["step"] == 7405 and "five_epochs_complete" in x["file"] and (run / "checkpoints" / x["file"]).is_file()), None)
    if final is None:
        parser.error("Missing final five-epoch resumable checkpoint. Preserve that checkpoint from Step 5, including Adam and RNG state.")
    cfg = json.loads((ROOT / "configs/continuation.json").read_text())
    cfg.update(base_run=str(run), base_checkpoint=final["file"])
    if args.check:
        print(json.dumps(dict(ready=True, base_run=str(run), checkpoint=final["file"], base_update=7405, output=str(out), training_started=False), indent=2))
        return
    if (out / "protocol.json").exists():
        parser.error("Continuation already prepared. Keep its outputs; choose a fresh continuation directory for another run.")
    data = json.loads(Path(resolve("assets/frozen/full_data.json")).read_text())
    rng = np.random.default_rng(cfg["negative_sampling_seed"])
    rows = []
    for i, e in enumerate(data["events"]["train"]):
        neg = [n for n, y in zip(e["c"], e["labels"]) if not y]
        for n, y in zip(e["c"], e["labels"]):
            if y:
                rows.append([i, n, *rng.choice(neg, 4, replace=len(neg) < 4).tolist()])
    groups = np.asarray(rows, dtype=np.int32)
    for folder in ["", "checkpoints", "evaluations", "cache", "temp"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    np.save(out / "groups_continuation.npy", groups)
    np.save(out / "order_continuation.npy", np.random.default_rng(cfg["permutation_seed"]).permutation(len(groups)))
    (out / "protocol.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Prepared bounded continuation: " + str(out))


if __name__ == "__main__":
    main()
