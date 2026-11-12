"""Prepare the existing 500-update continuation from a completed local final checkpoint."""

import json
from pathlib import Path
import numpy as np
from project_paths import ROOT, resolve

out = Path(resolve("assets/continuation"))
if (out / "protocol.json").exists():
    raise SystemExit("Continuation already prepared; choose another asset root for a new run.")
run = Path(resolve("assets/fullbert_run"))
status = json.loads((run / "status.json").read_text())
assert status["state"] == "completed" and status["step"] == 7405
latest = json.loads((run / "checkpoints/latest.json").read_text())["generations"]
final = next(x for x in latest if x["step"] == 7405 and "five_epochs_complete" in x["file"])
cfg = json.loads((ROOT / "configs/continuation.json").read_text())
cfg.update(base_run=str(run), base_checkpoint=final["file"])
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
