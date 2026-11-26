"""Validate cached tensors and reproduce the pinned Small split's impression numbering."""
import hashlib
import json
import os
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer
from safetensors import safe_open
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "author"))

ROOT = Path(os.environ["UNITREC_WORK_DIR"]).resolve()
DATA = ROOT / "textRec_datasets/newsRec/MIND-small"
RAW = Path(os.environ["UNITREC_RAW_EXTRACTED"]).resolve()


def json_file(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


def load_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file)


def setup_data():
    started = perf_counter()
    partition = {"train": [], "dev": [], "test": []}
    for position,line in enumerate((RAW/"train/behaviors.tsv").read_text(encoding="utf8").splitlines()):
        split = "train" if position % 100 <= 95 or len(partition["dev"]) >= 2500 else "dev"
        partition[split].append(line)
    partition["test"] = (RAW/"valid/behaviors.tsv").read_text(encoding="utf8").splitlines()
    ids = json.loads((DATA/"mapping.json").read_text(encoding="utf8"))
    raw_tokens = load_pickle(DATA/"news.pkl")
    titles = load_pickle(DATA/"news_input_ids-64.pkl")
    ends = load_pickle(DATA/"news_cls_indices-64.pkl")
    targets = load_pickle(DATA/"targets-64.pkl")
    tokenizer = Tokenizer.from_file(str(Path(os.environ["UNITREC_BART_DIR"])/"tokenizer.json"))
    assert tokenizer.get_vocab_size() == 50265 and len(ids) == 65238
    assert titles.shape == targets.shape == (65238,64)
    assert np.all(titles[:,0] == 2) and ((targets != -100) & (targets != 1)).any(axis=1).all()
    titles_checked = set()
    for split in ("train","test"):
        with (DATA/split/"news.tsv").open(encoding="utf8") as file:
            for line in file:
                news_id,_,_,title,_ = line.rstrip("\n").split("\t",4)
                if news_id in titles_checked:
                    continue
                titles_checked.add(news_id)
                while True:
                    prior=title
                    title=title.strip().strip(".!,;")
                    while "  " in title:
                        title=title.replace("  "," ")
                    if title==prior:
                        break
                tokens = tokenizer.encode(title, add_special_tokens=False).ids + [2]
                row=ids[news_id]
                assert tokens == raw_tokens[news_id]
                assert ends[row] == len(tokens) and titles[row,1:len(tokens)+1].tolist() == tokens
                assert np.all(titles[row,len(tokens)+1:] == 1)
                live=(targets[row] != -100) & (targets[row] != 1)
                assert np.array_equal(targets[row,live],titles[row,1:][live[:-1]])
    assert len(titles_checked)==len(ids)
    summaries = {}
    for split, raw in partition.items():
        indices = load_pickle(DATA/f"indexing-{split}.pkl")
        histories = load_pickle(DATA/f"history_input_ids-{split}-1024.pkl")
        mask = load_pickle(DATA/f"history_global_attention_mask-{split}-1024.pkl")
        segments = load_pickle(DATA/f"history_segment_ids-{split}-1024.pkl")
        positions = load_pickle(DATA/f"history_local_position_ids-{split}-1024.pkl")
        assert len(raw)==len(indices)==histories.shape[0]
        assert histories.shape==mask.shape==segments.shape==positions.shape==(len(raw),1024)
        root=DATA/split
        positives=candidates=empty=0
        digest=hashlib.sha256()
        with (root/"behaviors.tsv").open("w",encoding="utf8",newline="\n") as behaviors:
            truth = (root/"truth.txt").open("w",encoding="utf8",newline="\n") if split!="train" else None
            with (root/"impression_users.tsv").open("w",encoding="utf8",newline="\n") as users:
                for i,line in enumerate(raw):
                    original,user,ts,hist,impression=line.split("\t")
                    identifier=i+1
                    if split=="test":
                        assert int(original)==identifier
                    retained=hist.split()
                    empty+=not retained
                    if not retained or i%127==0:
                        tokens=[0]
                        segment=[0]
                        local=[0]
                        for j,item in enumerate(reversed(retained),1):
                            seq=raw_tokens[item][:1024-len(tokens)]
                            tokens.extend(seq)
                            segment.extend([j]*len(seq))
                            local.extend(range(len(seq)))
                            if len(tokens)==1024:
                                break
                        n=len(tokens)
                        assert histories[i,:n].tolist()==tokens and mask[i,:n].all() and not mask[i,n:].any()
                        assert np.all(histories[i,n:]==1) and np.all(segments[i,n:]==255)
                        assert segments[i,:n].tolist()==segment and positions[i,:n].tolist()==local
                    items=[item.rsplit("-",1) for item in impression.split()]
                    mapped=[ids[name] for name,_ in items]
                    labels=[int(flag) for _,flag in items]
                    positives+=sum(labels)
                    candidates+=len(items)
                    assert indices[i][0]==i
                    if truth:
                        assert mapped==indices[i][1]
                        assert 0<sum(labels)<len(labels)
                        truth.write(f"{identifier} {json.dumps(labels,separators=(',',':'))}\n")
                    else:
                        assert [k for k,v in zip(mapped,labels) if v]==indices[i][1]
                        assert [k for k,v in zip(mapped,labels) if not v]==indices[i][2]
                    row=f"{identifier}\t{user}\t{ts}\t{hist}\t{impression}\n"
                    digest.update(row.encode("utf8"))
                    behaviors.write(row)
                    users.write(f"{identifier}\t{original}\t{user}\n")
            if truth:
                truth.close()
        summaries[split]=dict(impressions=len(raw), positives=positives, candidates=candidates,
                              empty_histories=empty, data_sha256=digest.hexdigest())
        del indices,histories,mask,segments,positions
    assert summaries["train"]["positives"]==232567
    assert (summaries["dev"]["impressions"],summaries["test"]["impressions"],summaries["test"]["candidates"])==(2500,73152,2740998)
    with safe_open(Path(os.environ["UNITREC_BART_DIR"])/"model.safetensors",framework="pt",device="cpu") as weights:
        keys=list(weights.keys())
    output=dict(splits=summaries,titles_verified=len(titles_checked),tokenizer_vocab=50265,
                backbone_tensors=len(keys),audit_seconds=perf_counter()-started)
    json_file(ROOT/"data_audit.json",output)
    print(json.dumps(output),flush=True)


if __name__=="__main__":
    setup_data()
