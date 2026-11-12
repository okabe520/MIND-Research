"""MIND-small temporal split, category vectors and frozen BERT title features."""

from project_paths import resolve as _project_path
import sys
import os
import json
import urllib.request
import socket
import hashlib
import zipfile
import io
import datetime
import random
import time
from pathlib import Path

ROOT = Path(_project_path("assets/frozen"))
ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "deps"))
socket.setdefaulttimeout(60)


def download(url, path):
    if path.exists():
        return
    print("download", url, flush=True)
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, str(path) + ".partial")
            os.replace(str(path) + ".partial", path)
            return
        except Exception as e:
            print(type(e).__name__, str(e), flush=True)
            if attempt == 2:
                raise


modeldir = ROOT / "bert"
modeldir.mkdir(exist_ok=True)
repo = "google-bert/bert-base-uncased"
if not (modeldir / "revision.json").exists():
    info = json.load(urllib.request.urlopen("https://huggingface.co/api/models/" + repo))
    (modeldir / "revision.json").write_text(json.dumps({"repo": repo, "revision": info["sha"]}))
revision = json.loads((modeldir / "revision.json").read_text())["revision"]
for name in [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "model.safetensors",
]:
    download(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", modeldir / name)
download("https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip", ROOT / "glove.6B.zip")
print("source files ready", flush=True)
import numpy as np

TRAIN = Path(_project_path("assets/frozen/raw/MINDsmall_train.zip"))
DEV = Path(_project_path("assets/frozen/raw/MINDsmall_dev.zip"))
if (ROOT / "raw/MINDsmall_train.zip").exists():
    TRAIN = ROOT / "raw/MINDsmall_train.zip"
if (ROOT / "raw/MINDsmall_dev.zip").exists():
    DEV = ROOT / "raw/MINDsmall_dev.zip"
if not (ROOT / "full_data.json").exists():
    news = {}
    pools = {"train": [], "validation": []}
    # Read news only from dev: absolutely no dev behaviors/labels at this stage.
    for path in [TRAIN, DEV]:
        with zipfile.ZipFile(path) as z:
            for line in io.TextIOWrapper(z.open("news.tsv"), encoding="utf-8"):
                f = line.rstrip("\r\n").split("\t")
                if f[0] in news:
                    assert news[f[0]] == [f[3], f[1]]
                news[f[0]] = [f[3], f[1]]
    # ID 0 is PAD; real news IDs follow sorted identifiers from both news files.
    ids = {n: i + 1 for i, n in enumerate(sorted(news))}
    cats = sorted({v[1] for v in news.values()})
    catids = {n: i + 1 for i, n in enumerate(cats)}
    with zipfile.ZipFile(TRAIN) as z:
        for line in io.TextIOWrapper(z.open("behaviors.tsv"), encoding="utf-8"):
            iid, user, ts, h, c = line.rstrip("\r\n").split("\t")
            dt = datetime.datetime.strptime(ts, "%m/%d/%Y %I:%M:%S %p")
            assert 9 <= dt.day <= 14
            pairs = [x.rsplit("-", 1) for x in c.split()]
            assert len({x[0] for x in pairs}) == len(pairs)
            e = {
                "id": iid,
                "user": user,
                "time": dt.isoformat(),
                "h": [ids[n] for n in h.split()[-50:]],
                "c": [ids[x[0]] for x in pairs],
                "labels": [int(x[1]) for x in pairs],
            }
            pools["validation" if dt.day == 14 else "train"].append(e)
    assert len(pools["train"]) == 126695 and len(pools["validation"]) == 30270
    (ROOT / "full_data.json").write_text(
        json.dumps(
            {"events": pools, "news": news, "ids": ids, "categories": cats, "catids": catids}
        ),
        encoding="utf-8",
    )
data = json.loads((ROOT / "full_data.json").read_text("utf-8"))
if not (ROOT / "category_glove.npy").exists():
    composition = {
        "foodanddrink": ["food", "and", "drink"],
        "middleeast": ["middle", "east"],
        "northamerica": ["north", "america"],
    }
    wordmap = {n: composition.get(n, [n]) for n in data["categories"]}
    wanted = {w for ws in wordmap.values() for w in ws}
    found = {}
    with zipfile.ZipFile(ROOT / "glove.6B.zip") as z:
        for line in io.TextIOWrapper(z.open("glove.6B.300d.txt"), encoding="utf-8"):
            word, vec = line.rstrip().split(" ", 1)
            if word in wanted:
                found[word] = np.fromstring(vec, sep=" ", dtype=np.float32)
            if len(found) == len(wanted):
                break
    missing = sorted(wanted - set(found))
    assert not missing, missing
    catvectors = np.zeros((len(data["categories"]) + 1, 300), dtype=np.float32)
    for n, i in data["catids"].items():
        catvectors[i] = np.mean([found[w] for w in wordmap[n]], axis=0)
    (ROOT / "category_composition.json").write_text(json.dumps(wordmap, indent=2))
    np.save(ROOT / "category_glove.npy", catvectors)
    nc = np.zeros(len(data["ids"]) + 1, dtype=np.int64)
    for n, i in data["ids"].items():
        nc[i] = data["catids"][data["news"][n][1]]
    np.save(ROOT / "news_category.npy", nc)
    print("GloVe coverage", len(found), "/", len(wanted), flush=True)
if not (ROOT / "news_category.npy").exists():
    nc = np.zeros(len(data["ids"]) + 1, dtype=np.int64)
    for n, i in data["ids"].items():
        nc[i] = data["catids"][data["news"][n][1]]
    np.save(ROOT / "news_category.npy", nc)
if os.environ.get("MINER_SKIP_FROZEN") != "1" and not (ROOT / "bert_cls.npy").exists():
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.set_num_threads(1)
    device = os.environ.get("MINER_PREPARE_DEVICE", "cuda")
    encoding_batch = int(os.environ.get("MINER_PREPARE_BATCH", "128"))
    if device == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable; use run.py prepare --device cpu or --skip-frozen"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(modeldir, local_files_only=True)
    model = AutoModel.from_pretrained(modeldir, local_files_only=True).to(device).eval()
    names = sorted(data["ids"])
    emb = np.zeros((len(names) + 1, 768), dtype=np.float32)
    t = time.perf_counter()
    with torch.inference_mode():
        for j in range(0, len(names), encoding_batch):
            ns = names[j : j + encoding_batch]
            batch = tok(
                [data["news"][n][0] for n in ns],
                max_length=20,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            out = model(**batch).last_hidden_state[:, 0, :].cpu().numpy()
            for i, n in enumerate(ns):
                emb[data["ids"][n]] = out[i]
            if j % 4096 == 0:
                print(
                    "BERT encoded",
                    j,
                    "/",
                    len(names),
                    "seconds",
                    round(time.perf_counter() - t, 1),
                    flush=True,
                )
    with (ROOT / "bert_cls.partial").open("wb") as f:
        np.save(f, emb)
    os.replace(ROOT / "bert_cls.partial", ROOT / "bert_cls.npy")
    (ROOT / "encoding.json").write_text(
        json.dumps(
            {
                "repo": repo,
                "revision": revision,
                "frozen": True,
                "pool": "raw last_hidden_state CLS; no L2 normalization",
                "dim": 768,
                "max_tokens_including_specials": 20,
                "encoding_seconds": time.perf_counter() - t,
                "news": len(names),
                "torch": torch.__version__,
                "GPU": torch.cuda.get_device_name() if device == "cuda" else None,
                "device": device,
                "CUDA_peak_allocated_MB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
            },
            indent=2,
        )
    )
print("SUCCESS formal full-data BERT/GloVe preparation", flush=True)
