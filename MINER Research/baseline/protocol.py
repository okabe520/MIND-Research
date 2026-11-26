import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata

METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10")


def historical_metrics(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    p = int(labels.sum())
    n = len(labels) - p
    auc = (rankdata(scores)[labels].sum() - p * (p + 1) / 2) / (p * n)
    order = np.argsort(scores)[::-1]
    ranks = np.flatnonzero(labels[order]) + 1
    return [auc, np.mean(1 / ranks), *ndcg(ranks)]


def ndcg(clicked_ranks):
    return [np.sum(1 / np.log2(clicked_ranks[clicked_ranks <= k] + 1))
            / np.sum(1 / np.log2(np.arange(2, min(k, len(clicked_ranks)) + 2))) for k in (5, 10)]


def official_metrics(labels, scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1)
    clicked = ranks[np.asarray(labels, dtype=bool)]
    p = len(clicked)
    n = len(order) - p
    auc = (np.sum(len(order) - clicked) - p * (p - 1) / 2) / (p * n)
    return [auc, np.mean(1 / clicked), *ndcg(clicked)], ranks


def read_exposures(archive, article_ids):
    with ZipFile(archive) as source, source.open("behaviors.tsv") as rows:
        for raw in rows:
            impression, user, time, history, candidates = raw.decode("utf8").rstrip("\r\n").split("\t")
            parts = [key.rsplit("-", 1) for key in candidates.split()]
            labels = [int(label) for _, label in parts]
            if len(set(key for key, _ in parts)) != len(parts) or set(labels) != {0, 1}:
                raise ValueError(f"Invalid candidate list in impression {impression}")
            yield dict(id=impression, user=user, time=time,
                       h=[article_ids[key] for key in history.split()[-50:]],
                       c=[article_ids[key] for key, _ in parts], labels=labels)


import os
from datetime import datetime
from functools import lru_cache


@lru_cache
def read_view(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_shape():
    split = os.environ["MIND_BASELINE_SPLIT"]
    return (73152, 2740998, "2019-11-15") if split == "dev" else (30270, 1222429, "2019-11-14")


def write_view(assets, split):
    raw = assets / "raw"
    train_zip, dev_zip = (raw / f"MINDsmall_{name}.zip" for name in ("train", "dev"))
    target = assets / f"baseline_{split}.json"
    if target.exists():
        return target
    news = {}
    for archive in (train_zip, dev_zip):
        with ZipFile(archive) as source, source.open("news.tsv") as stream:
            for raw_news in stream:
                nid, category, _, title, *_ = raw_news.decode("utf8").rstrip("\r\n").split("\t")
                if news.setdefault(nid, [title, category]) != [title, category]:
                    raise ValueError(f"Conflicting news metadata for {nid}")
    article_ids = {nid:i for i,nid in enumerate(sorted(news),1)}
    if len(article_ids) != 65238:
        raise ValueError("Expected 65,238 MIND-small news items")
    training, evaluation = [], []
    for row in read_exposures(train_zip, article_ids):
        row["time"] = datetime.strptime(row["time"],"%m/%d/%Y %I:%M:%S %p").isoformat()
        day = row["time"][:10]
        if "2019-11-09" <= day <= "2019-11-13":
            training.append(row)
        elif split == "internal" and day == "2019-11-14":
            evaluation.append(row)
        elif day != "2019-11-14":
            raise ValueError(f"Unexpected training archive date {day}")
    if split == "dev":
        evaluation = list(read_exposures(dev_zip, article_ids))
        for row in evaluation:
            row["time"] = datetime.strptime(row["time"],"%m/%d/%Y %I:%M:%S %p").isoformat()
    impressions, candidates = (73152,2740998) if split == "dev" else (30270,1222429)
    if (len(training),len(evaluation),sum(len(e["c"]) for e in evaluation)) != (126695,impressions,candidates):
        raise ValueError("Incorrect MIND-small training or evaluation cohort")
    categories = sorted({value[1] for value in news.values()})
    payload = dict(events=dict(train=training,validation=evaluation),ids=article_ids,news=news,
                   categories=categories,catids={name:i for i,name in enumerate(categories,1)})
    provisional=target.with_suffix(".tmp")
    provisional.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")),encoding="utf8")
    provisional.replace(target)
    return target


def export_scores(out, events, scores, **extra):
    flat = scores if isinstance(scores,np.ndarray) else np.concatenate(scores)
    offsets = np.r_[0,np.cumsum([len(event["c"]) for event in events])]
    impressions, candidates, _ = evaluation_shape()
    if len(events)!=impressions or flat.shape!=(candidates,) or offsets[-1]!=candidates or not np.isfinite(flat).all():
        raise ValueError("Expected finite scores for every candidate of the selected cohort")
    out.mkdir(parents=True,exist_ok=True)
    output = out/"metrics.json"
    if output.exists():
        raise FileExistsError(output)
    split=os.environ["MIND_BASELINE_SPLIT"]
    values = []
    with (out/"predictions.txt").open("w",encoding="utf8") as file:
        for row,a,b in zip(events,offsets[:-1],offsets[1:],strict=True):
            if split=="dev":
                value,ranks=official_metrics(row["labels"],flat[a:b])
                file.write(f"{row['id']} {json.dumps(ranks.tolist(),separators=(',', ':'))}\n")
            else:
                value=historical_metrics(row["labels"],flat[a:b])
            values.append(value)
    if split=="internal":
        (out/"predictions.txt").unlink()
    values=np.asarray(values)
    np.savez_compressed(out/"per_impression.npz",ids=[e["id"] for e in events],offsets=offsets,
                       scores=flat,metrics=values,**extra)
    result=dict(split=split,impressions=impressions,candidates=candidates,empty_histories=sum(not e["h"] for e in events),
                metrics=dict(zip(METRICS,values.mean(0).tolist())))
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result),flush=True)
