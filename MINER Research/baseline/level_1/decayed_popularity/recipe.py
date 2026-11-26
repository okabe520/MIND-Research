from protocol import evaluation_shape, export_scores
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from protocol import historical_metrics as impression_metrics

HALF_LIFE_HOURS = 24


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, val = (data["events"][key] for key in ("train", "validation"))
    cutoff = datetime.fromisoformat(min(e["time"] for e in val))
    if (len(train), len(val)) != (126695, evaluation_shape()[0]):
        raise ValueError("Unexpected split sizes")
    if datetime.fromisoformat(max(e["time"] for e in train)) >= cutoff:
        raise ValueError("Training must end before validation begins")

    item_scores = np.zeros(max(data["ids"].values()) + 1, dtype=np.float64)
    for event in train:
        age_hours = (cutoff - datetime.fromisoformat(event["time"])).total_seconds() / 3600
        clicks = np.asarray(event["c"])[np.asarray(event["labels"]) == 1]
        np.add.at(item_scores, clicks, 2 ** (-age_hours / HALF_LIFE_HOURS))

    metrics, scores = [], []
    zero_count = all_tied = 0
    for event in val:
        row = item_scores[event["c"]]
        scores.append(row)
        metrics.append(impression_metrics(event["labels"], row))
        zero_count += int((row == 0).sum())
        all_tied += int(np.ptp(row) == 0)

    metrics = np.asarray(metrics)
    export_scores(args.out, val, scores)


if __name__ == '__main__':
    main()
