from protocol import evaluation_shape, export_scores
import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from protocol import historical_metrics as impression_metrics

FEATURES = ["smoothed_ctr", "category_frequency", "subcategory_frequency", "previous_day_smoothed_ctr"]
METRICS = ["AUC", "MRR", "nDCG@5", "nDCG@10"]


def flatten(events):
    return (
        np.asarray([i for e in events for i in e["c"]], dtype=np.int64),
        np.asarray([y for e in events for y in e["labels"]], dtype=np.uint8),
    )


def features(events, items, ctr, category, subcategory, recent_ctr):
    x = np.zeros((len(items), len(FEATURES)), dtype=np.float64)
    x[:, 0] = ctr[items]
    x[:, 3] = recent_ctr[items]
    start = 0
    for e in events:
        end = start + len(e["c"])
        h = np.asarray([i for i in e["h"] if i], dtype=np.int64)
        if len(h):
            ids = items[start:end]
            for col, tags in enumerate((category, subcategory), 1):
                counts = np.bincount(tags[h], minlength=int(tags.max()) + 1)
                x[start:end, col] = counts[tags[ids]] / len(h)
        start = end
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--news-zips", type=Path, nargs="+", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, validation = (data["events"][key] for key in ("train", "validation"))
    if (len(train), len(validation)) != (126695, evaluation_shape()[0]):
        raise ValueError("Unexpected split sizes")
    size = max(data["ids"].values()) + 1
    metadata = {}
    for archive in args.news_zips:
        with ZipFile(archive) as z, z.open("news.tsv") as f:
            for line in f:
                nid, cat, sub, *_ = line.decode("utf-8").split("\t")
                if metadata.setdefault(nid, (cat, sub)) != (cat, sub):
                    raise ValueError(f"Conflicting metadata for {nid}")
    pairs = {label: j + 1 for j, label in enumerate(sorted(set(metadata.values())))}
    category, subcategory = np.zeros((2, size), dtype=np.int64)
    for nid, idx in data["ids"].items():
        cat, sub = metadata[nid]
        if cat != data["news"][nid][1]:
            raise ValueError(f"Category mismatch for {nid}")
        category[idx], subcategory[idx] = data["catids"][cat], pairs[(cat, sub)]

    by_day = defaultdict(list)
    for e in train:
        by_day[e["time"][:10]].append(e)
    days = sorted(by_day)
    if days != [f"2019-11-{d:02d}" for d in range(9, 14)] or any(
        e["time"][:10] != evaluation_shape()[2] for e in validation
    ):
        raise ValueError("Unexpected date split")
    views = np.zeros(size, dtype=np.int64)
    clicks = np.zeros_like(views)
    x_parts, y_parts, daily = [], [], []

    previous_day_ctr = None

    def ctr(exposures, positives):
        prior = positives.sum() / exposures.sum()
        return (positives + 20 * prior) / (exposures + 20)

    for day in days:
        events = by_day[day]
        ids, labels = flatten(events)
        daily.append({"date": day, "prior_candidate_exposures": int(views.sum()),
                      "fit_rows": len(ids) if views.any() else 0})
        if views.any():
            x_parts.append(features(events, ids, ctr(views, clicks), category, subcategory, previous_day_ctr))
            y_parts.append(labels)
        # Update only after constructing all features for this day.
        day_views = np.bincount(ids, minlength=size)
        day_clicks = np.bincount(ids[labels == 1], minlength=size)
        previous_day_ctr = ctr(day_views, day_clicks)
        views += day_views
        clicks += day_clicks

    x_train, y_train = np.concatenate(x_parts), np.concatenate(y_parts)
    del x_parts, y_parts
    model = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=15, max_iter=60, min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=20261120)
    model.fit(x_train, y_train)
    ids, labels = flatten(validation)
    item_ctr = ctr(views, clicks)
    with np.load(args.root / "ctr" / "per_impression.npz") as check:
        if not np.array_equal(views, check["train_views"]) or not np.array_equal(clicks, check["train_clicks"]):
            raise ValueError("Training CTR counts disagree with the standalone baseline")
    x_val = features(validation, ids, item_ctr, category, subcategory, previous_day_ctr)
    scores = model.decision_function(x_val)
    offsets = np.r_[0, np.cumsum([len(e["c"]) for e in validation])]
    assert len(scores) == evaluation_shape()[1] and np.isfinite(scores).all()
    metrics = np.asarray([impression_metrics(labels[a:b], scores[a:b])
                          for a, b in zip(offsets[:-1], offsets[1:], strict=True)])
    export_scores(args.out, validation, scores)


if __name__ == '__main__':
    main()
