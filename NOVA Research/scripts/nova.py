"""Build historical features and replay the fixed NOVA protocol on MIND-small."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gbdt.features import Features
from gbdt.parsing import raw, z32

METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10")
WEIGHT = np.float32(0.20)

def archive_rows(path, member):
    with ZipFile(path) as archive, archive.open(member) as handle:
        for row in handle:
            yield row.decode("utf-8").rstrip("\r\n")

def feature_rows(path, names, category, subcategory, training):
    articles = []
    labels = []
    coarse = []
    fine = []
    days = []
    lengths = []
    identities = []
    for line in archive_rows(path, "behaviors.tsv"):
        i, u, time, history, candidates = raw(line)
        if training and time.day > 13:
            continue
        assert time.month == 11 and time.year == 2019
        if training:
            assert 9 <= time.day <= 13
        else:
            assert time.day == 15
            identities.append((i,u,[a for a,_ in candidates]))
        current = np.asarray([names[a] for a,_ in candidates], dtype=np.int32)
        y = np.fromiter((int(k) for _,k in candidates), dtype=np.uint8)
        if len(np.unique(current)) != len(current) or not 0 < y.sum() < len(y):
            raise ValueError(f"Invalid candidate set for impression {i}")
        h = np.asarray([names[a] for a in (history[-50:] if training else history)], dtype=np.int32)
        def frequency(tags):
            return np.bincount(tags[h], minlength=int(tags.max())+1)[tags[current]] / max(1,len(h))
        articles.append(current)
        labels.append(y)
        coarse.append(frequency(category))
        fine.append(frequency(subcategory))
        days.append(time.day)
        lengths.append(len(current))
    return dict(article=np.concatenate(articles), y=np.concatenate(labels), coarse=np.concatenate(coarse),
                  fine=np.concatenate(fine), offset=np.r_[0,np.cumsum(lengths)], day=np.asarray(days),
                  ids=np.arange(len(days))), identities

def make_features(train_path, dev_path, with_dev=True):
    about = {}
    for path in (train_path, dev_path):
        for row in archive_rows(path, "news.tsv"):
            id_, category, subcategory, *_ = row.split("\t")
            value = (category, subcategory)
            if about.setdefault(id_, value) != value:
                raise ValueError(f"Conflicting category for {id_}")
    keys = sorted(about)
    names = {a:i for i,a in enumerate(keys)}
    cats = {a:i for i,a in enumerate(sorted({a for a,_ in about.values()}))}
    subs = {a:i for i,a in enumerate(sorted(set(about.values())))}
    c = np.asarray([cats[about[a][0]] for a in keys])
    s = np.asarray([subs[about[a]] for a in keys])
    train, _ = feature_rows(train_path, names, c, s, True)
    if len(train["ids"]) != 126695 or len(keys) != 65238:
        raise ValueError("Expected the official MIND-small Train and Dev archive pair")
    features = Features(train, len(keys))
    if len(features.y) != 4096486:
        raise ValueError("Unexpected number of labelled GBDT training candidate rows")
    if not with_dev:
        return features
    test, identity = feature_rows(dev_path, names, c, s, False)
    if len(identity) != 73152 or len(test["y"]) != 2740998:
        raise ValueError("Expected complete MIND-small official Dev")
    return features.test(test,13)[:,:4], test["y"], test["offset"], identity

def zip_identity(path):
    """Bind the compressed score vector to original Dev impression and candidate order."""
    digest = hashlib.sha256()
    for row in archive_rows(path,"behaviors.tsv"):
        digest.update((row+"\n").encode("utf-8"))
    return digest.hexdigest()

def load_score_bundle(path, dev_path, offsets):
    with np.load(path, allow_pickle=False) as bundle:
        if str(bundle["dev_behaviors_sha256"].item()) != zip_identity(dev_path):
            raise ValueError("Archived scores require the original Dev behavior rows in original order")
        if not np.array_equal(bundle["offsets"], offsets):
            raise ValueError("Archived score offsets do not match the official impression lists")
        return bundle["base"].copy(), bundle["ranks"].copy()

def aligned_neural_scores(path, identity, offsets, labels):
    base = np.empty(offsets[-1], dtype=np.float32)
    ranks = np.empty(offsets[-1], dtype=np.uint16)
    # Match rows by original impression ID and gather candidates into canonical order.
    ix = {i:(j,u,c) for j,(i,u,c) in enumerate(identity)}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            j,user,expected = ix.pop(int(row["impression_id"]))
            a,b = offsets[j:j+2]
            cand = row["candidates"]
            lookup = {c:k for k,c in enumerate(cand)}
            if len(lookup)!=len(expected) or row["user_id"]!=user or set(cand)!=set(expected):
                raise ValueError(f"Candidate/user mismatch for impression {row['impression_id']}")
            index = [lookup[c] for c in expected]
            if not np.array_equal(np.asarray(row["labels"],dtype=np.uint8)[index],labels[a:b]):
                raise ValueError(f"Label mismatch for impression {row['impression_id']}")
            base[a:b] = z32(np.asarray(row["ppl"],np.float32)[index]+np.asarray(row["discriminative"],np.float32)[index])
            rank = np.asarray(row["ranks"])[index]
            if not np.array_equal(np.sort(rank),np.arange(1,len(rank)+1)):
                raise ValueError(f"Invalid ranks for impression {row['impression_id']}")
            ranks[a:b] = rank
    if ix:
        raise ValueError(f"Missing {len(ix)} official Dev impressions in neural score export")
    return base,ranks

def fused_ranks(base, gbdt_raw, ranks, weight=WEIGHT):
    if weight == 0:
        return np.asarray(ranks)
    # Match the original masked array evaluator: float32 sum, float64 population-variance division.
    b = np.asarray(gbdt_raw,dtype=np.float32)
    centered = b - b.sum(dtype=np.float32)/np.float64(len(b))
    denom = max(float((centered*centered).sum(dtype=np.float64))/len(b),1e-12)**.5
    g = np.asarray(centered/denom,np.float32)
    order = np.argsort(-(base + weight*g),kind="stable")
    return np.argsort(order)+1

def calculate(labels, ranks):
    hits = np.sort(np.asarray(ranks, dtype=np.int64)[labels.astype(bool)])
    total = len(ranks)
    p = len(hits)
    auc = (p*total-hits.sum()-p*(p-1)/2)/(p*(total-p))
    discounts = 1/np.log2(hits+1)
    ndcg = [discounts[hits<=k].sum()/(1/np.log2(np.arange(2,min(k,p)+2))).sum() for k in (5,10)]
    return [auc,(1/hits).mean(),*ndcg]

def run(a):
    train_path = a.mind_dir / "MINDsmall_train.zip"
    dev_path = a.mind_dir / "MINDsmall_dev.zip"
    if a.action == "fit-gbdt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        features=make_features(train_path,dev_path,with_dev=False)
        model=HistGradientBoostingClassifier(learning_rate=.1,max_leaf_nodes=15,max_iter=60,
            min_samples_leaf=100,l2_regularization=1.,early_stopping=False,random_state=20261120)
        model.fit(features.x[:,:4],features.y)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(model,a.output)
        return
    x, y, offsets, identity = make_features(train_path,dev_path)
    if a.neural_jsonl is not None:
        base,ranks=aligned_neural_scores(a.neural_jsonl,identity,offsets,y)
    else:
        base,ranks=load_score_bundle(a.score_bundle,dev_path,offsets)
    tree=joblib.load(a.tree)
    tabular=tree.decision_function(x).astype(np.float32)
    if not np.isfinite(base).all() or not np.isfinite(tabular).all():
        raise ValueError("Nonfinite neural or GBDT score")
    # Use the same 256-impression padded blocks and stable ordering as the reference.
    baseline=[]
    combined=[]
    fusion_ranks=np.empty_like(ranks)
    lens=np.diff(offsets)
    for start in range(0,len(lens),256):
        ix=np.arange(start,min(start+256,len(lens)))
        col=np.arange(lens[ix].max())[None,:]
        mask=col<lens[ix,None]
        ii=np.where(mask,offsets[ix,None]+col,0)
        raw_score=tabular[ii]
        n=mask.sum(1)[:,None]
        mu=np.where(mask,raw_score,0).sum(1)[:,None]/n
        centered=np.where(mask,raw_score-mu,0)
        z=np.asarray(centered/np.sqrt(np.maximum((centered*centered).sum(1)[:,None]/n,1e-12)),dtype=np.float32)
        order=np.argsort(-np.where(mask,base[ii]+WEIGHT*z,-np.inf),axis=1,kind="stable")
        fusion_ranks[ii[mask]]=(np.argsort(order,axis=1)+1)[mask]
    for l,r in zip(offsets[:-1],offsets[1:]):
        baseline.append(calculate(y[l:r],ranks[l:r]))
        combined.append(calculate(y[l:r],fusion_ranks[l:r]))
    scores=lambda values:dict(zip(METRICS,(100*np.mean(values,axis=0)).tolist()))
    report=dict(impressions=len(identity),candidates=len(y),weight=0.20,unitrec=scores(baseline),nova=scores(combined))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    with (a.output/"predictions.txt").open("w",encoding="utf-8") as f:
        for (impression,_,_),l,r in zip(identity,offsets[:-1],offsets[1:]):
            f.write(f"{impression} {json.dumps(fusion_ranks[l:r].tolist(),separators=(',',':'))}\n")
    print(json.dumps(report,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit-gbdt","evaluate"))
    parser.add_argument("--mind-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    scores=parser.add_mutually_exclusive_group()
    scores.add_argument("--neural-jsonl",type=Path)
    scores.add_argument("--score-bundle",type=Path,default=ROOT/"results/unitrec_dev_scores.npz")
    parser.add_argument("--tree",type=Path,default=ROOT/"checkpoints/reference_gbdt.joblib")
    run(parser.parse_args())

if __name__=="__main__":
    main()
