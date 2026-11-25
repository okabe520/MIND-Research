from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from protocol import historical_metrics as impression_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--encoding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    events = data["events"]["validation"]
    encoding = json.loads(args.encoding.read_text(encoding="utf-8-sig"))
    assert encoding["frozen"] and encoding["repo"] == "google-bert/bert-base-uncased"
    vectors = np.load(args.vectors, mmap_mode="r", allow_pickle=False)
    assert vectors.shape == (max(data["ids"].values()) + 1, encoding["dim"])
    assert len(events) == evaluation_shape()[0] and not vectors[0].any() and np.isfinite(vectors).all()
    row_norms = np.linalg.norm(vectors, axis=1)

    metric_rows, score_rows = [], []
    empty_profiles = all_tied = 0
    for event in events:
        hist = [i for i in event["h"] if i]
        candidates = event["c"]
        scores = np.zeros(len(candidates), dtype=np.float32)
        if hist:
            # Average raw CLS, then normalize the user profile and candidate vectors.
            profile = vectors[hist].mean(axis=0)
            norm = np.linalg.norm(profile)
            if norm:
                denom = row_norms[candidates] * norm
                np.divide(vectors[candidates] @ profile, denom, out=scores, where=denom > 0)
            else:
                empty_profiles += 1
        else:
            empty_profiles += 1
        metric_rows.append(impression_metrics(event["labels"], scores))
        score_rows.append(scores)
        all_tied += int(np.ptp(scores) == 0)

    metrics = np.asarray(metric_rows)
    export_scores(args.out, events, score_rows)


if __name__ == '__main__':
    main()
