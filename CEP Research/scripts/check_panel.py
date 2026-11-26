"""Regenerate and verify the preregistered independent panel."""
import argparse,json,sys
from collections import Counter
from hashlib import blake2b
from heapq import heappush,heapreplace
from pathlib import Path
import numpy as np
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from cep import read_rows,metadata,check_archive,configuration

def semantic(row):
    _,u,t,h,p=row
    payload="|".join([u,str(t)," ".join(h)," ".join(sorted(a for a,_ in p))])
    return blake2b(payload.encode(),digest_size=16).digest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mind-dir",type=Path,required=True)
    args=p.parse_args()
    raw_dir=args.mind_dir
    path=raw_dir/"MINDlarge_dev.zip"
    cfg=configuration()
    for f in (raw_dir/"MINDsmall_train.zip",raw_dir/"MINDsmall_dev.zip",path):check_archive(f,cfg)
    rules={"sample_seed":cfg["independent_sampling_seed"]}
    original_users=set(); keys=set()
    for split in ("train","dev"):
        for row in read_rows(raw_dir/f"MINDsmall_{split}.zip"):
            original_users.add(row[1])
            keys.add(semantic(row))
    stats=Counter()
    eligible=set(); users=set(); overlapping=set();priorities=[]
    for j,row in enumerate(read_rows(path)):
        _,uid,t,h,pairs=row
        k=semantic(row);same=k in keys;known=uid in original_users
        stats["raw_rows"]+=1
        if same:stats["overlapping_events"]+=1
        if known:
            stats["rows_with_small_user"]+=1
            overlapping.add(uid)
        if same or known:continue
        if t//86400<14: # timestamps are seconds from November 1, so day 14 is November 15
            stats["too_early_for_frozen_cutoff"]+=1
            continue
        if k in eligible:
            stats["repeated_identical_large_record"]+=1
            continue
        eligible.add(k);users.add(uid)
        priority=int.from_bytes(blake2b(k,digest_size=16,person=rules["sample_seed"].to_bytes(8,"little")).digest(),"big")
        item=(-priority,j)
        if len(priorities)<73152:heappush(priorities,item)
        elif priorities[0]<item:heapreplace(priorities,item)
    indices=sorted(j for _,j in priorities)
    if not indices:raise RuntimeError("No eligible independent labeled rows." )
    meta=metadata(raw_dir/"MINDsmall_train.zip",path)
    used=set(); dates=Counter(); counts=Counter()
    for row in read_rows(path,set(indices)):
        _,u,t,h,pairs=row
        assert u not in original_users and semantic(row) not in keys
        assert all(y in ("0","1") for _,y in pairs)
        actual=sum(y=="1" for _,y in pairs)
        assert 0<actual<len(pairs)
        counts["repeated_candidate_slots"]+=len(pairs)-len({a for a,_ in pairs})
        missing={a for a in h if a not in meta}|{a for a,_ in pairs if a not in meta}
        if missing:raise ValueError(f"Required news metadata is unavailable for {len(missing)} item IDs.")
        used.add(u);dates[t//86400+1]+=1
        counts.update(impressions=1,candidates=len(pairs),clicks=actual,empty_histories=int(not h),
                      short_nonempty_histories=int(0<len(h)<=3))
    with np.load(PROJECT/"data/independent_indices.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["indices"],indices)
    expected=json.loads((PROJECT/"data/independent_panel.json").read_text(encoding="utf8"))
    assert dict(counts)==expected["counts"] and len(used)==expected["sample_users"]
    print("Independent panel locked",counts,"users",len(used),"scan",stats,flush=True)

if __name__=="__main__":
    main()
