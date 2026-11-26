from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from protocol import historical_metrics as impression_metrics

K = 20


def predict(user_vectors, norms, candidates, history):
    candidates = np.asarray(candidates, dtype=np.int64)
    history = np.unique(history).astype(np.int64)
    history = history[norms[history] > 0]
    scores = np.zeros(len(candidates))
    if not len(history):
        return scores
    seen = norms[candidates] > 0
    items = candidates[seen]
    if not len(items):
        return scores
    cosine = (user_vectors[items] @ user_vectors[history].T).toarray()
    cosine /= norms[items, None] * norms[history]
    cosine[items[:, None] == history] = 0
    if len(history) > K:
        cosine = np.partition(cosine, -K, axis=1)[:, -K:]
    scores[seen] = cosine.sum(axis=1)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, val = (data["events"][key] for key in ("train", "validation"))
    if (len(train), len(val)) != (126695, evaluation_shape()[0]):
        raise ValueError("Unexpected split sizes")
    if max(e["time"] for e in train) >= min(e["time"] for e in val):
        raise ValueError("Training must end before validation begins")
    users, item_rows, user_cols = {}, [], []
    for event in train:
        u = users.setdefault(event["user"], len(users))
        for item, label in zip(event["c"], event["labels"], strict=True):
            if label == 1:
                item_rows.append(item)
                user_cols.append(u)
    vectors = coo_matrix((np.ones(len(item_rows)), (item_rows, user_cols)),
                         shape=(max(data["ids"].values()) + 1, len(users))).tocsr()
    vectors.data.fill(1)
    norms = np.sqrt(np.asarray(vectors.sum(axis=1)).ravel())
    metrics, score_rows = [], []
    n_zero = n_uniform = n_tied = n_history = n_positive_signal = 0
    for event in val:
        cand, hist, labels = event["c"], event["h"], np.asarray(event["labels"])
        scores = predict(vectors, norms, cand, hist)
        metrics.append(impression_metrics(labels, scores))
        score_rows.append(scores)
        n_zero += int((scores == 0).sum())
        n_uniform += np.ptp(scores) == 0
        n_tied += len(np.unique(scores)) < len(scores)
        n_history += bool(hist) and np.any(norms[hist] > 0)
        n_positive_signal += np.any(scores[labels == 1] > 0)
    metrics = np.asarray(metrics)
    export_scores(args.out, val, score_rows)


if __name__ == '__main__':
    main()
