from protocol import evaluation_shape, export_scores
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from protocol import historical_metrics as impression_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8-sig"))
    train, validation = (data["events"][k] for k in ("train", "validation"))
    assert (len(train), len(validation)) == (126695, evaluation_shape()[0])
    assert max(e["time"] for e in train) < min(e["time"] for e in validation)
    titles = [""] * (max(data["ids"].values()) + 1)
    for news_id, index in data["ids"].items():
        titles[index] = data["news"][news_id][0]
    fit_ids = sorted({i for e in train for field in ("h", "c") for i in e[field] if i})
    tfidf = TfidfVectorizer(stop_words="english", min_df=2, norm="l2", dtype=np.float64)
    tfidf.fit(titles[i] for i in fit_ids)
    x = tfidf.transform(titles)
    rows, score_rows = [], []
    all_tied = zero_scores = nonzero_clicked = empty_profiles = 0
    for e in validation:
        h = [i for i in e["h"] if i]
        scores = np.zeros(len(e["c"]))
        if h:
            profile = np.asarray(x[h].sum(axis=0)).ravel()
            norm = np.linalg.norm(profile)
            if norm:
                scores = x[e["c"]] @ (profile / norm)
            else:
                empty_profiles += 1
        else:
            empty_profiles += 1
        rows.append(impression_metrics(e["labels"], scores))
        score_rows.append(scores)
        all_tied += int(np.ptp(scores) == 0)
        zero_scores += int((scores == 0).sum())
        nonzero_clicked += int(np.any(scores[np.asarray(e["labels"]) == 1] > 0))
    metrics = np.asarray(rows)
    export_scores(args.out, validation, score_rows)


if __name__ == '__main__':
    main()
