"""Validate generated MIND inputs independently of historical file byte hashes."""

import hashlib
import json
from pathlib import Path

import numpy as np

from project_paths import ROOT, resolve

INPUTS = [
    "frozen/full_data.json", "frozen/news_category.npy", "frozen/category_glove.npy",
    "frozen/bert/model.safetensors", "frozen/bert/revision.json", "frozen/bert/config.json",
    "frozen/bert/tokenizer.json", "fullbert_inputs/title_ids.npy", "fullbert_inputs/title_masks.npy",
] + [f"frozen/groups_epoch{i}.npy" for i in range(5)]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def path(relative):
    p = Path(resolve("assets/" + relative))
    if not p.is_file():
        source = "Download the original compressed MIND-small archives" if "/raw/" in relative else "Run python run.py prepare first"
        raise FileNotFoundError(f"Missing asset: {relative}\nExpected: {p}\n{source}. See README stages 3-4.")
    return p


def validate_inputs(frozen=False, hash_files=True):
    names = INPUTS + (["frozen/bert_cls.npy", "frozen/encoding.json"] if frozen else [])
    for name in names:
        path(name)
    d = json.loads(path("frozen/full_data.json").read_text(encoding="utf-8"))
    ids, catids = d["ids"], d["catids"]
    n = len(ids) + 1
    assert n == 65239 and list(sorted(ids.values())) == list(range(1, n)), "News IDs must be contiguous, PAD=0"
    assert ids == {k: i + 1 for i, k in enumerate(sorted(d["news"]))}, "News mapping differs from sorted original IDs"
    assert catids == {k: i + 1 for i, k in enumerate(sorted(d["categories"]))}, "Category mapping mismatch"
    cat = np.load(path("frozen/news_category.npy"), allow_pickle=False)
    cv = np.load(path("frozen/category_glove.npy"), allow_pickle=False)
    ti = np.load(path("fullbert_inputs/title_ids.npy"), mmap_mode="r", allow_pickle=False)
    tm = np.load(path("fullbert_inputs/title_masks.npy"), mmap_mode="r", allow_pickle=False)
    assert cat.shape == (n,) and cat.dtype == np.int64 and cat[0] == 0
    for news_id, ix in ids.items():
        assert cat[ix] == catids[d["news"][news_id][1]], "News/category ID mismatch"
    assert cv.shape == (19, 300) and cv.dtype == np.float32 and np.isfinite(cv).all() and not cv[0].any()
    assert ti.shape == tm.shape == (n, 20) and ti.dtype == np.int32 and tm.dtype == np.int8
    assert not ti[0].any() and not tm[0].any() and np.isin(tm, [0, 1]).all()
    assert (ti >= 0).all() and (ti < 30522).all() and (tm[1:].sum(1) >= 2).all()
    assert set(d["events"]) == {"train", "validation"}
    for split, count, days in [("train", 126695, range(9, 14)), ("validation", 30270, [14])]:
        es = d["events"][split]
        assert len(es) == count
        for e in es:
            assert e["time"].startswith("2019-11-") and int(e["time"][8:10]) in days
            assert len(e["h"]) <= 50 and len(e["c"]) == len(e["labels"]) and len(set(e["c"])) == len(e["c"])
            assert all(0 < x < n for x in e["h"] + e["c"])
            assert set(e["labels"]) == {0, 1}, "Each exposure requires both classes"
    assert max(e["time"] for e in d["events"]["train"]) < min(e["time"] for e in d["events"]["validation"])
    train = d["events"]["train"]
    expected_pairs = np.array([(i, p) for i, e in enumerate(train) for p, y in zip(e["c"], e["labels"]) if y], dtype=np.int32)
    for epoch in range(5):
        g = np.load(path(f"frozen/groups_epoch{epoch}.npy"), allow_pickle=False)
        assert g.shape == (189519, 6) and g.dtype == np.int32
        assert np.array_equal(g[:, :2], expected_pairs), "Positive coverage/order changed"
        rng = np.random.default_rng(20261023 + epoch)
        cursor = 0
        for i, e in enumerate(train):
            neg = [v for v, y in zip(e["c"], e["labels"]) if not y]
            for pos, y in zip(e["c"], e["labels"]):
                if y:
                    expected = rng.choice(neg, 4, replace=len(neg) < 4)
                    assert np.array_equal(g[cursor, 2:], expected), "Negative groups differ from pinned seed/sampling policy"
                    cursor += 1
    pin = json.loads((ROOT / "configs/bert_revision.json").read_text())
    assert json.loads(path("frozen/bert/revision.json").read_text()) == pin, "BERT revision mismatch"
    manifest = json.loads((ROOT / "checkpoints/assets_manifest.json").read_text())
    # External pretrained bytes are pinned; generated files are validated structurally and fingerprinted locally.
    pretrained = [x for x in manifest["assets"] if x["id"].startswith("frozen/bert/") and x.get("sha256")]
    for item in pretrained:
        if item["id"] in names:
            assert digest(path(item["id"])) == item["sha256"], "Pinned pretrained file is corrupted: " + item["id"]
    if frozen:
        v = np.load(path("frozen/bert_cls.npy"), mmap_mode="r", allow_pickle=False)
        assert v.shape == (n, 768) and v.dtype == np.float32 and np.isfinite(v).all() and not v[0].any()
        enc = json.loads(path("frozen/encoding.json").read_text())
        assert enc["revision"] == pin["revision"] and enc["max_tokens_including_specials"] == 20 and enc["frozen"]
    return {str(path(x).resolve()): digest(path(x)) for x in names} if hash_files else {"news": n - 1, "groups_per_epoch": 189519, "validation_exposures": 30270}
