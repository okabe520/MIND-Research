from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from protocol import historical_metrics as impression_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--news-zips", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    events = data["events"]["validation"]
    if len(events) != evaluation_shape()[0]:
        raise ValueError("Unexpected validation split")
    metadata = {}
    for archive in args.news_zips:
        with ZipFile(archive) as z, z.open("news.tsv") as f:
            for raw in f:
                news_id, category, subcategory, *_ = raw.decode("utf-8").rstrip("\r\n").split("\t")
                # Scope a subcategory by its parent category.
                label = (category, subcategory)
                if metadata.setdefault(news_id, label) != label:
                    raise ValueError(f"Conflicting metadata for {news_id}")
    labels = {metadata[n] for n in data["ids"]}
    index = {label: j + 1 for j, label in enumerate(sorted(labels))}
    news_labels = np.zeros(max(data["ids"].values()) + 1, dtype=np.int64)
    for news_id, j in data["ids"].items():
        news_labels[j] = index[metadata[news_id]]

    rows, scores = [], []
    all_tied = zero_candidates = empty_histories = nonzero_clicked = 0
    for e in events:
        hist = news_labels[np.asarray(e["h"], dtype=np.int64)]
        hist = hist[hist != 0]
        counts = np.bincount(hist, minlength=len(index) + 1)
        row = counts[news_labels[e["c"]]] / max(len(hist), 1)
        rows.append(impression_metrics(e["labels"], row))
        scores.append(row)
        all_tied += int(np.ptp(row) == 0)
        empty_histories += int(len(hist) == 0)
        zero_candidates += int((row == 0).sum())
        nonzero_clicked += int(np.any(row[np.asarray(e["labels"]) == 1] > 0))
    metrics = np.asarray(rows)
    export_scores(args.out, events, scores)


if __name__ == '__main__':
    main()
