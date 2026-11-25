from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from protocol import historical_metrics as impression_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train = data["events"]["train"]
    val = data["events"]["validation"]
    if max(e["time"] for e in train) >= min(e["time"] for e in val):
        raise ValueError("Training must end before validation begins")
    if (len(train), len(val)) != (126695, evaluation_shape()[0]):
        raise ValueError("Unexpected split sizes")
    counts = np.zeros(max(data["ids"].values()) + 1, dtype=np.int64)
    for event in train:
        c, y = np.asarray(event["c"]), np.asarray(event["labels"])
        np.add.at(counts, c[y == 1], 1)
    metrics = []
    n_candidates = n_zero = n_tied = n_uniform = 0
    for event in val:
        scores = counts[event["c"]]
        metrics.append(impression_metrics(event["labels"], scores))
        n_candidates += len(scores)
        n_zero += int((scores == 0).sum())
        n_tied += len(set(scores)) < len(scores)
        n_uniform += len(set(scores)) == 1
    metrics = np.asarray(metrics)
    export_scores(args.out, val, counts[np.concatenate([e['c'] for e in val])])


if __name__ == '__main__':
    main()
