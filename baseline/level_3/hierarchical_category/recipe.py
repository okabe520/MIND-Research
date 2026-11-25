from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from protocol import historical_metrics as impression_metrics

NAMES = ["AUC", "MRR", "nDCG@5", "nDCG@10"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    events = data["events"]["validation"]
    categories = np.zeros(max(data["ids"].values()) + 1, dtype=np.int64)
    for n, i in data["ids"].items():
        categories[i] = data["catids"][data["news"][n][1]]

    prior_dir = args.root / "subcategory_frequency"
    with np.load(prior_dir / "per_impression.npz", allow_pickle=False) as saved:
        ids, offsets, fine_scores, old_metrics = (saved[k] for k in ("ids", "offsets", "scores", "metrics"))
    if not np.array_equal(ids, [e["id"] for e in events]) or not np.array_equal(
        np.diff(offsets), [len(e["c"]) for e in events]
    ):
        raise ValueError("Previous scoring data does not align with validation impressions")

    metrics, scores = [], []
    all_tied = split_ties = 0
    for e, start, end in zip(events, offsets[:-1], offsets[1:], strict=True):
        history = categories[np.asarray(e["h"], dtype=np.int64)]
        history = history[history > 0]
        counts = np.bincount(history, minlength=len(data["catids"]) + 1)
        coarse = counts[categories[e["c"]]]
        raw_fine = fine_scores[start:end] * max(len(history), 1)
        fine = np.rint(raw_fine).astype(np.int64)
        if not np.allclose(raw_fine, fine, atol=1e-10, rtol=0) or np.any(fine > coarse):
            raise ValueError("Cached subcategory scores do not match category counts")
        # A one-count subcategory advantage dominates any coarse count.
        row = fine * (len(history) + 1) + coarse
        metrics.append(impression_metrics(e["labels"], row))
        scores.append(row)
        all_tied += int(np.ptp(row) == 0)
        split_ties += int(len(np.unique(row)) > len(np.unique(fine)))

    metrics = np.asarray(metrics)
    export_scores(args.out, events, scores)


if __name__ == '__main__':
    main()
