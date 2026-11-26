from protocol import evaluation_shape, export_scores
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from cornac.data import Dataset
from cornac.models import BPR
import numpy as np

from protocol import historical_metrics as impression_metrics

SOURCE = "https://github.com/recommenders-team/recommenders/blob/main/examples/02_model_collaborative_filtering/cornac_bpr_deep_dive.ipynb"
METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    start = perf_counter()
    events = json.loads(args.data.read_text(encoding="utf-8-sig"))["events"]
    train, val = events["train"], events["validation"]
    if (len(train), len(val)) != (126695, evaluation_shape()[0]) or max(e["time"] for e in train) >= min(e["time"] for e in val):
        raise ValueError("Unexpected temporal split")
    clicks = sorted({(e["user"], n, 1.0) for e in train for n, y in zip(e["c"], e["labels"], strict=True) if y == 1})
    config = dict(k=200, max_iter=200, learning_rate=0.01, lambda_reg=0.001,
                  use_bias=True, num_threads=1, seed=42)
    dataset = Dataset.from_uir(clicks, seed=config["seed"])
    model = BPR(**config, verbose=True).fit(dataset)
    lookup = np.full(max(n for e in train + val for n in e["c"])+1, -1, dtype=np.int64)
    for item, j in dataset.iid_map.items():
        lookup[item] = j
    rows, scores = [], []
    for e in val:
        idx = lookup[e["c"]]
        known = idx >= 0
        user = dataset.uid_map.get(e["user"])
        row = np.zeros(len(idx), dtype=np.float32)
        row[known] = model.i_biases[idx[known]]
        if user is not None:
            row[known] += model.i_factors[idx[known]] @ model.u_factors[user]
        if not np.isfinite(row).all():
            raise FloatingPointError("Nonfinite scores")
        rows.append(impression_metrics(e["labels"], row))
        scores.append(row)
    ids = np.asarray([e["id"] for e in val])
    offsets = np.r_[0, np.cumsum(list(map(len, scores)))]
    export_scores(args.out, val, scores)


if __name__ == '__main__':
    main()
