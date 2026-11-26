
"""Replay the frozen CEP evaluation or reproduce selection from saved trial scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from cep import check_archive, configuration, metadata, popularity, read_rows, rerank, signals
from evaluation import MET, paired_stats

def load(p):
    with np.load(p,allow_pickle=False) as f:return dict(f.items())

def from_ranks(cache):
    counts=cache["counts"]
    offs=cache["positive_offsets"]
    p=np.diff(offs)
    ideal=np.r_[0,np.cumsum(1/np.log2(np.arange(2,12)))]
    out=[]
    for r in cache["positive_ranks"].astype(np.int64):
        total=lambda values:np.add.reduceat(values,offs[:-1])
        dcg=1/np.log2(r+1)
        out.append(np.column_stack(((p*counts-total(r)-p*(p-1)/2)/(p*(counts-p)),
           total(1/r)/p,*(total(np.where(r<=k,dcg,0))/ideal[np.minimum(k,p)] for k in (5,10)))))
    return np.asarray(out,dtype=np.float32)

def rebuild(args,panel,cfg,evidence):
    train=args.mind_dir/"MINDsmall_train.zip"
    test=args.mind_dir/("MINDsmall_dev.zip" if panel=="small" else "MINDlarge_dev.zip")
    for p in (train,test):check_archive(p,cfg)
    subset=None if panel=="small" else set(load(PROJECT/"data/independent_indices.npz")["indices"])
    news=metadata(train,test); counts=popularity(train)
    data=dict(history=[],y=[],signals=[],offset=[0])
    cache=load(PROJECT/f"results/{panel}/unitrec_scores.npz") if args.predictions is None else None
    scores=[];ordinal=[]
    import contextlib
    stream=args.predictions.open(encoding="utf8") if args.predictions else contextlib.nullcontext(None)
    with stream as f:
        for i,row in enumerate(read_rows(test,subset)):
            key,user,t,h,pairs=row
            labels=[int(y) for a,y in pairs]
            data["history"].append(len(h));data["y"].extend(labels)
            data["signals"].append(signals(row,news,counts,cfg["history_limit"]))
            data["offset"].append(data["offset"][-1]+len(labels))
            if f is not None:
                x=json.loads(next(f))
                assert x["user_id"]==user and x["candidates"]==[a for a,_ in pairs] and x["labels"]==labels
                scores.append(np.array([x["ppl"],x["discriminative"]],np.float32))
                ordinal.extend(x["ranks"])
        if f is not None:assert not f.readline()
    data={k:np.asarray(v) if k!="signals" else np.concatenate(v,axis=1) for k,v in data.items()}
    assert np.array_equal(np.diff(data["offset"]),evidence["counts"])
    if cache is None:
        data.update(scores=np.concatenate(scores,axis=1),ordinal=np.asarray(ordinal))
    else:
        assert np.array_equal(data["offset"],cache["offset"])
        data.update(scores=cache["scores"],ordinal=cache["ordinal"])
    ranks,values=rerank(data,cfg)
    if args.predictions is None:
        np.testing.assert_array_equal(ranks[:,data["y"].astype(bool)],evidence["positive_ranks"])
        np.testing.assert_array_equal(values,from_ranks(evidence))
        actual=hashlib.sha256(np.asarray(ranks,dtype="<u2").tobytes()).hexdigest()
        if actual!=cfg["rank_sha256"][panel]:
            raise ValueError("Full rankings differ from the archived result.")
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.output/f"{panel}_rankings.npz",ranks=ranks,offset=data["offset"])
    return values

def selection(panel):
    import csv
    path=PROJECT/"experiments/selection"
    n="full" if panel=="small" else "2"
    x=load(path/f"per_impression_metrics_gap{n}.npz")
    f="optimized_validation_leaderboard.csv" if n=="full" else "common_1490_optimized_leaderboard.csv"
    with (path/f).open(encoding="utf8",newline="") as f:
        board=list(csv.DictReader(f))
    trial_path=path/"all_validation_trials.csv"
    with trial_path.open(encoding="utf8",newline="") as f:
        groups={}
        for r in csv.DictReader(f):
            c=json.loads(r["configuration"])
            if c["type"]!="alone":groups.setdefault(r["family"],[]).append(r["id"])
    ids={ident:j for j,ident in enumerate(x["trial_ids"])}
    v=x["values"].astype(float)
    days=x["days"]; users=x["users"]
    out=[]
    for row in board:
        jj=[ids[k] for k in groups[row["family"]] if k in ids]
        candidates=v[jj,:,3]
        full=jj[np.argmax(candidates.mean(axis=1))]
        assert x["trial_ids"][full]==row["config_id"]
        pred=np.empty(len(days))
        for d in np.unique(days):
            outer=days==d
            inner=~outer&~np.isin(users,users[outer])
            p=jj[np.argmax(candidates[:,inner].mean(axis=1))]
            pred[outer]=v[p,outer,3]
        score=pred.mean()*100
        np.testing.assert_allclose(score,float(row["nDCG@10_outer"]),atol=1e-5,rtol=0)
        out.append((score,row["family"],row["config_id"]))
    print(json.dumps(sorted(out,key=lambda a:(-a[0],a[1]!="UniTRec",a[1])),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("replay","rebuild","selection"))
    p.add_argument("--panel",choices=("small","large","both"),default="both")
    p.add_argument("--mind-dir",type=Path)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.action=="rebuild" and not args.mind_dir:p.error("rebuild requires --mind-dir")
    if args.predictions and args.panel=="both":p.error("provide exactly one --panel with --predictions")
    cfg=configuration()
    with threadpool_limits(args.threads):
        for panel in ("small","large") if args.panel=="both" else [args.panel]:
            if args.action=="selection":
                print("Full author holdout" if panel=="small" else "Common 1490-impression subset")
                selection(panel)
                continue
            root=PROJECT/f"results/{panel}"
            cache=load(root/"rank_evidence.npz")
            v=from_ranks(cache) if args.action=="replay" else rebuild(args,panel,cfg,cache)
            readings=v.mean(axis=1,dtype=float)*100
            stats=paired_stats((v[1].astype(float)-v[0].astype(float))*100,cache["cluster"],
                               draws=cfg["draws"],seed=cfg["paired_seed"])
            reference=json.loads((root/"metrics.json").read_text(encoding="utf8"))
            result=dict(panel=panel,UniTRec=dict(zip(MET,readings[0])),selected=dict(zip(MET,readings[1])),pairs=stats)
            if args.predictions is None:
                for method in ("UniTRec","selected"):
                    np.testing.assert_allclose(list(result[method].values()),list(reference[method].values()),rtol=0,atol=1e-9)
                for a,b in zip(stats,reference["pairs"],strict=True):
                    for key in ("delta_pp","ci95_low_pp","ci95_high_pp","p_value","adjusted_p"):
                        np.testing.assert_allclose(a[key],b[key],rtol=0,atol=1e-9)
            print(json.dumps(result,indent=2))
            if args.output:
                args.output.mkdir(parents=True,exist_ok=True)
                (args.output/f"{panel}_metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
