from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from protocol import historical_metrics as impression_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    validation = data["events"]["validation"]
    if len(validation) != evaluation_shape()[0]:
        raise ValueError("Unexpected validation split size")
    categories = np.zeros(max(data["ids"].values()) + 1, dtype=np.int64)
    for news_id, idx in data["ids"].items():
        categories[idx] = data["catids"][data["news"][news_id][1]]
    n_categories = int(categories.max()) + 1

    metric_rows, score_rows = [], []
    all_tied = empty_histories = unknown_candidates = unknown_clicks = total_clicks = 0
    training_seen = {i for event in data["events"]["train"] for i in event["c"]}
    for event in validation:
        history = categories[np.asarray(event["h"], dtype=np.int64)]
        history = history[history > 0]
        counts = np.bincount(history, minlength=n_categories)
        row = counts[categories[event["c"]]] / max(len(history), 1)
        y = np.asarray(event["labels"])
        unknown = np.asarray([i not in training_seen for i in event["c"]])
        unknown_candidates += int(unknown.sum())
        total_clicks += int(y.sum())
        unknown_clicks += int((unknown & (y == 1)).sum())
        empty_histories += int(len(history) == 0)
        all_tied += int(np.ptp(row) == 0)
        metric_rows.append(impression_metrics(y, row))
        score_rows.append(row)

    metrics = np.asarray(metric_rows)
    export_scores(args.out, validation, score_rows)


if __name__ == '__main__':
    main()
