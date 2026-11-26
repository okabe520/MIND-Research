"""Author ranks and metrics with resumable exposure-by-exposure output."""
from itertools import zip_longest
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn.functional import log_softmax
from utils.evaluate import scoring
from utils.misc import normalized_average_ranking
from prepare_and_audit import DATA, json_file

METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10", "HR@1", "HR@5", "HR@10")


def score_exposure(compute, row, chunk=64):
    history = [torch.as_tensor(v)[None] for v in row[:4]]
    candidates = [torch.as_tensor(v) for v in row[4:]]
    while True:
        try:
            estimates = []
            for start in range(0, len(candidates[0]), chunk):
                features = (*history, *(v[start:start+chunk] for v in candidates))
                ppl, dis = compute.forward(features)
                estimates.append(torch.stack((ppl, dis), dim=0).cpu())
            break
        except torch.OutOfMemoryError:
            if chunk <= 8:
                raise
            chunk //= 2
        torch.cuda.empty_cache()
    ppl, dis = torch.cat(estimates, dim=1)
    if not torch.isfinite(ppl).all() or not torch.isfinite(dis).all():
        raise ValueError("Nonfinite evaluation branch score")
    ranks = normalized_average_ranking(ppl.tolist(), dis.tolist())
    fused = log_softmax(ppl.float(),0) + log_softmax(dis.float(),0)
    observed = rankdata(-fused.numpy(),method="ordinal").tolist()
    assert observed == ranks and sorted(ranks)==list(range(1,len(ranks)+1))
    return ppl.tolist(), dis.tolist(), fused.tolist(), ranks


def per_impression(labels,ranks):
    actual=np.asarray(ranks,dtype=np.float64)[np.asarray(labels,dtype=bool)]
    positives=len(actual)
    negatives=len(labels)-positives
    auc=(np.sum(len(labels)-actual)-positives*(positives-1)/2)/(positives*negatives)
    mrr=np.mean(1/actual)
    dcg=lambda k: np.sum(1/np.log2(actual[actual<=k]+1))/np.sum(1/np.log2(np.arange(2,min(k,positives)+2)))
    hits=lambda k: np.mean(actual<=k)
    return [auc,mrr,dcg(5),dcg(10),hits(1),hits(5),hits(10)]


def clustered_intervals(values, users, other=None, seed=20261125, draws=2000):
    _, inverse=np.unique(users,return_inverse=True)
    counts=np.bincount(inverse).astype(np.float64)
    inputs=values if other is None else values-other
    sums=np.column_stack([np.bincount(inverse,weights=column) for column in inputs.T])
    rng=np.random.default_rng(seed)
    reps=[]
    for start in range(0,draws,16):
        indices=rng.integers(len(counts),size=(min(16,draws-start),len(counts)))
        reps.append(sums[indices].sum(axis=1)/counts[indices].sum(axis=1,keepdims=True))
    bounds=np.quantile(np.concatenate(reps),[0.025,0.975],axis=0).T*100
    return dict(seed=seed, draws=draws, users=len(counts), intervals={name:bounds[j].tolist() for j,name in enumerate(METRICS[:inputs.shape[1]])})


def evaluate(compute, dataset, split, out, stamp, heartbeat, limit=None, expect_full=True):
    out.mkdir(exist_ok=True,parents=True)
    journal=out/"cursor.json"
    metrics_path=out/"metrics.json"
    if metrics_path.exists():
        completed=json.loads(metrics_path.read_text(encoding="utf8"))
        assert completed["checkpoint"]==stamp
        return completed
    state=json.loads(journal.read_text(encoding="utf8")) if journal.exists() else {
        "checkpoint":stamp,"cursor":0,"offset":0,"seconds":0.0,"peak_allocated":0,"peak_reserved":0
    }
    assert state["checkpoint"]==stamp
    rows_file=out/"exposures.jsonl"
    use_cuda=compute.model.shared.weight.is_cuda
    device_bytes_before=torch.cuda.memory_allocated() if use_cuda else 0
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    compute.model.eval()
    max_rows=len(dataset) if limit is None else min(limit,len(dataset))
    mode="r+b" if journal.exists() else "w+b"
    start=perf_counter()
    with rows_file.open(mode) as file, (DATA/split/"behaviors.tsv").open(encoding="utf8") as raw:
        file.seek(state["offset"])
        file.truncate()
        cursor=state["cursor"]
        with torch.inference_mode():
            for i,line in enumerate(raw):
                if i<cursor:
                    continue
                if i>=max_rows:
                    break
                impression,user,_,history,candidates=line.rstrip("\n").split("\t")
                assert int(impression)==i+1
                ids, labels=zip(*(item.rsplit("-",1) for item in candidates.split()))
                ppl,dis,fused,ranks=score_exposure(compute,dataset[i])
                if len(ranks)!=len(ids):
                    raise ValueError(f"Missing candidates in exposure {i+1}")
                payload=dict(impression_id=int(impression), user_id=user,
                             history_empty=not bool(history.strip()), candidates=ids,
                             labels=list(map(int,labels)), ppl=ppl, discriminative=dis, fused=fused, ranks=ranks)
                file.write((json.dumps(payload,separators=(",",":"),allow_nan=False)+"\n").encode("utf8"))
                if (i+1)%256==0 or i+1==max_rows:
                    file.flush()
                    os.fsync(file.fileno())
                    total=state["seconds"]+perf_counter()-start
                    state.update(cursor=i+1,offset=file.tell(),seconds=total,
                                 peak_allocated=max(state["peak_allocated"],(torch.cuda.max_memory_allocated() if use_cuda else 0)),
                                 peak_reserved=max(state["peak_reserved"],(torch.cuda.max_memory_reserved() if use_cuda else 0)))
                    json_file(journal,state)
                    start=perf_counter()
                    if (i+1)%1024==0 or i+1==max_rows:
                        heartbeat(i+1,max_rows,total)
    assert state["cursor"]==max_rows
    if not expect_full:
        return state
    started=perf_counter()
    authors_ranks=out/"prediction.txt"
    labels_path=Path(dataset.truth_file)
    candidates=ties=empty=0
    values=[]
    users=[]
    with authors_ranks.open("w",encoding="utf8",newline="\n") as predictions, rows_file.open(encoding="utf8") as rows,\
            labels_path.open(encoding="utf8") as truth:
        count=0
        for count,(line,reference) in enumerate(zip_longest(rows,truth),1):
            assert line and reference
            row=json.loads(line)
            identifier,labels=reference.split(maxsplit=1)
            assert row["impression_id"]==int(identifier)==count
            assert row["labels"]==json.loads(labels)
            ranks=row["ranks"]
            fused=np.array(row["fused"],dtype=np.float32)
            assert len(ranks)==len(row["candidates"])==len(row["labels"])
            assert np.all(np.isfinite(fused))
            assert rankdata(-fused,method="ordinal").tolist()==ranks
            ties += len(fused)-len(np.unique(fused))
            empty += row["history_empty"]
            candidates += len(ranks)
            values.append(per_impression(row["labels"],ranks))
            users.append(row["user_id"])
            predictions.write(f"{identifier} {json.dumps(ranks,separators=(',',':'))}\n")
    assert count==max_rows
    with labels_path.open(encoding="utf8") as truth, authors_ranks.open(encoding="utf8") as preds:
        official=np.asarray(scoring(truth,preds),dtype=np.float64)
    values=np.asarray(values)
    assert np.allclose(official,values.mean(axis=0),atol=1e-12,rtol=1e-10)
    np.savez_compressed(out/"per_impression_metrics.npz",values=values,users=np.array(users))
    intervals=clustered_intervals(values[:,:4],users) if split=="test" else None
    results=dict(checkpoint=stamp, split=split, exposure_count=max_rows, candidate_count=candidates,
                 empty_history_exposures=empty, exact_fused_ties=ties, pump_seconds=state["seconds"],
                 metric_seconds=perf_counter()-started, peak_allocated=state["peak_allocated"],
                 peak_reserved=state["peak_reserved"], preceding_gpu_allocated=device_bytes_before,
                 metrics=dict(zip(METRICS,(official*100).tolist())), intervals_95=intervals)
    json_file(metrics_path,results)
    return results
