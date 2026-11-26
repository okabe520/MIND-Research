"""Summarize existing training curves without starting a model or training job."""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(resolve("outputs/convergence")))
    a = p.parse_args()
    run = Path(resolve("assets/fullbert_run"))
    if not (run / "steps.jsonl").exists():
        p.error(f"Missing {run / 'steps.jsonl'}. Complete and register the Full-BERT run first.")
    rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines() if line.strip()]
    rows = sorted({x["step"]: x for x in rows}.values(), key=lambda x: x["step"])
    state = json.loads((run / "status.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    epochs = []
    for v in state["validation_metrics"]:
        ep = v["epoch"]
        rr = [x for x in rows if (x["step"] - 1) // 1481 + 1 == ep]
        epochs.append(dict(epoch=ep, updates=len(rr), mean_loss=float(np.mean([x["loss"] for x in rr])), AUC=v["metrics"][0], MRR=v["metrics"][1], nDCG5=v["metrics"][2], nDCG10=v["metrics"][3]))
    with (a.out / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(epochs[0])); w.writeheader(); w.writerows(epochs)
    summary = dict(status=state["state"], updates=len(rows), best=json.loads((run / "best.json").read_text()), epochs=epochs, continued_training=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    for ax, key in zip(axes, ["loss", "lr"]):
        ax.plot([x["step"] for x in rows], [x[key] for x in rows]); ax.set_ylabel(key); ax.set_xlabel("Optimizer update")
    fig.savefig(a.out / "training_curves.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for metric in ["AUC", "MRR", "nDCG5", "nDCG10"]:
        ax.plot([x["epoch"] for x in epochs], [x[metric] for x in epochs], label=metric)
    ax.set_xlabel("Epoch"); ax.legend(); fig.savefig(a.out / "validation_curves.png"); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
