
"""Frozen CEP signals, score fusion, and MIND archive helpers."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from evaluation import blocks, metrics, ranked, raw, z

PROJECT=Path(__file__).resolve().parents[1]

def configuration():
    return json.loads((PROJECT/"configs/cep.json").read_text(encoding="utf8"))

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check_archive(path,cfg):
    if sha256(path)!=cfg["raw_archives"][Path(path).name]:
        raise ValueError(f"Archive differs from the recorded MIND release: {path}")

def read_rows(path, indices=None):
    with ZipFile(path) as archive,archive.open("behaviors.tsv") as f:
        for i,l in enumerate(f):
            if indices is None or i in indices:
                yield raw(l.decode("utf8"))

def metadata(*archives):
    out={}
    for path in archives:
        with ZipFile(path) as archive,archive.open("news.tsv") as f:
            for line in f:
                a,c,_,t,_,_,et,eb=line.decode("utf8").rstrip("\r\n").split("\t")
                if a not in out:
                    out[a]=(c,t,{e["WikidataId"] for x in (et,eb) for e in json.loads(x or "[]")})
    return out

def popularity(train):
    result=Counter()
    held=0
    for i,(_,_,t,_,pairs) in enumerate(read_rows(train)):
        if i%100>95 and held<2500:
            held+=1
            continue
        if t//86400<=12: # time is measured from November 1; day 12 is November 13
            result.update(a for a,y in pairs if y=="1")
    assert held==2500
    return result

def signals(row,news,clicks,history_limit):
    _,_,_,history,pairs=row
    history=[news[a] for a in history[-history_limit:]]
    categories=Counter(c for c,_,_ in history)
    entities=set().union(*(e for _,_,e in history))
    return np.asarray([(categories[news[a][0]],len(news[a][2]&entities),clicks[a]) for a,_ in pairs],np.float32).T

def rerank(data,cfg):
    result=np.empty((2,len(data["y"])),dtype=np.uint16)
    quality=np.empty((2,len(data["offset"])-1,4),dtype=np.float32)
    for ix,mask,ii in blocks({"offset":data["offset"]}):
        a,b=data["scores"][:,ii]
        base=z(a+b,mask)
        c,e,p=data["signals"][:,ii]
        enhanced=base.copy()
        enhanced+=cfg["category_weight"]*z(c,mask)
        enhanced+=cfg["entity_weight"]*z(e,mask)
        cold=base+cfg["empty_history_popularity_weight"]*z(p,mask)
        order=ranked(np.where((data["history"][ix]!=0)[:,None],enhanced,cold),mask)
        original=data["ordinal"][ii]
        labels=data["y"][ii].astype(bool)&mask
        for j,r in enumerate((original,order)):
            result[j,ii[mask]]=r[mask]
            quality[j,ix]=metrics(labels,r,mask)
    return result,quality
