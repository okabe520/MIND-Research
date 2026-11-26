from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from protocol import historical_metrics as impression_metrics

K = 20


def score(by_item, by_user, user_norms, known_items, own_user, history, candidates):
    scores = np.zeros(len(candidates))
    history = np.unique(np.asarray(history, dtype=np.int64))
    history = history[known_items[history]]
    if not len(history):
        return scores, 0
    # Sparse accumulation touches only users with overlapping clicks.
    overlaps = np.asarray(by_item[history].sum(axis=0)).ravel()
    if own_user is not None:
        overlaps[own_user] = 0
    neighbors = np.flatnonzero(overlaps)
    if not len(neighbors):
        return scores, 0
    sim = overlaps[neighbors] / (user_norms[neighbors] * np.sqrt(len(history)))
    # Stable ranking resolves equal similarities by the sorted training user ID.
    selected = np.argsort(-sim, kind="stable")[:K]
    neighbors, sim = neighbors[selected], sim[selected]
    values = by_user[neighbors][:, candidates].T @ sim
    return np.asarray(values) / sim.sum(), len(neighbors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, val = (data["events"][key] for key in ("train", "validation"))
    if (len(train), len(val)) != (126695, evaluation_shape()[0]) or max(e["time"] for e in train) >= min(e["time"] for e in val):
        raise ValueError("Unexpected temporal split")

    users = {u: n for n, u in enumerate(sorted({e["user"] for e in train}))}
    items, click_users = [], []
    for e in train:
        clicks = [i for i, y in zip(e["c"], e["labels"], strict=True) if y == 1]
        items.extend(clicks)
        click_users.extend([users[e["user"]]] * len(clicks))
    by_item = coo_matrix((np.ones(len(items)), (items, click_users)),
                         shape=(max(data["ids"].values()) + 1, len(users))).tocsr()
    by_item.data.fill(1)
    by_user = by_item.T.tocsr()
    user_norms = np.sqrt(np.diff(by_user.indptr))
    known = np.diff(by_item.indptr) > 0

    rows, scores = [], []
    no_neighbors = all_tied = zero_candidates = positive_signal = 0
    for e in val:
        cand, labels = e["c"], np.asarray(e["labels"])
        row, n = score(by_item, by_user, user_norms, known, users.get(e["user"]), e["h"], cand)
        rows.append(impression_metrics(labels, row))
        scores.append(row)
        no_neighbors += int(n == 0)
        all_tied += int(np.ptp(row) == 0)
        zero_candidates += int((row == 0).sum())
        positive_signal += int(np.any(row[labels == 1] > 0))

    metrics = np.asarray(rows)
    export_scores(args.out, val, scores)


if __name__ == '__main__':
    main()
