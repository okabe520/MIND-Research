from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from protocol import historical_metrics as impression_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, val = (data["events"][key] for key in ("train", "validation"))
    if (len(train), len(val)) != (126695, evaluation_shape()[0]):
        raise ValueError("Unexpected split sizes")
    if max(e["time"] for e in train) >= min(e["time"] for e in val):
        raise ValueError("Training must end before validation begins")

    views = np.zeros(max(data["ids"].values()) + 1, dtype=np.int64)
    clicks = np.zeros_like(views)
    for event in train:
        candidates = np.asarray(event["c"])
        labels = np.asarray(event["labels"])
        np.add.at(views, candidates, 1)
        np.add.at(clicks, candidates[labels == 1], 1)
    prior = clicks.sum() / views.sum()
    strength = 20  # Fixed pseudo-exposures, without validation tuning.
    ctr = (clicks + strength * prior) / (views + strength)

    metric_rows, scores = [], []
    n_unseen = n_all_tied = n_tied = n_unseen_clicked = n_clicked = 0
    for event in val:
        candidates = event["c"]
        labels = np.asarray(event["labels"])
        unseen = views[candidates] == 0
        row = ctr[candidates]
        metric_rows.append(impression_metrics(labels, row))
        scores.append(row)
        n_unseen += int(unseen.sum())
        n_unseen_clicked += int((unseen & (labels == 1)).sum())
        n_clicked += int(labels.sum())
        n_all_tied += int(np.ptp(row) == 0)
        n_tied += int(len(np.unique(row)) < len(row))
    metrics = np.asarray(metric_rows)
    export_scores(args.out, val, scores, train_views=views, train_clicks=clicks)


if __name__ == '__main__':
    main()
