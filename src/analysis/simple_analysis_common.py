"""Metrics, paths and paired bootstrap for independent category-pooling comparisons."""

from project_paths import recorded as _recorded_path
from project_paths import resolve as _project_path
import os
import sys
import json
import time
import hashlib
from pathlib import Path

O = Path(os.environ.get("MINER_SIMPLE_ANALYSIS_OUT", _project_path("assets/simplification")))
D = Path(_project_path("assets/frozen"))
OLD = Path(_project_path("assets/fullbert_run"))
NEW = Path(_project_path("assets/simplified_run"))
SIGNAL = Path(_project_path("assets/signal"))
AUDIT = Path(_project_path("assets/audit"))
CODE = Path(_project_path("code/simplified"))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    MINER_FULL_ROOT=str(O),
    MINER_PREFLIGHT_ROOT=str(O),
    HF_HOME=str(O / "cache/hf"),
    TRANSFORMERS_CACHE=str(O / "cache/hf"),
    CUDA_CACHE_PATH=str(O / "cache/cuda"),
    TEMP=str(O / "temp"),
    TMP=str(O / "temp"),
    MPLCONFIGDIR=str(O / "cache/matplotlib"),
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
sys.path.insert(0, str(D / "deps"))
import numpy as np


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, v):
    (O / n).write_text(
        json.dumps(
            v,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
        ),
        encoding="utf-8",
    )


def sha(p):
    p = _recorded_path(p)
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def metric(y, s):
    from scipy.stats import rankdata

    y = np.asarray(y)
    s = np.asarray(s)
    pos = y.sum()
    neg = len(y) - pos
    assert pos > 0 and neg > 0 and np.isfinite(s).all()
    auc = (rankdata(s)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    order = np.argsort(s)[::-1]
    yy = y[order]
    rr = (yy / np.arange(1, len(y) + 1)).sum() / pos
    return np.array(
        [
            auc,
            rr,
            *[
                float(
                    (yy[:k] / np.log2(np.arange(min(k, len(y))) + 2)).sum()
                    / (np.sort(y)[::-1][:k] / np.log2(np.arange(min(k, len(y))) + 2)).sum()
                )
                for k in [5, 10]
            ],
        ]
    )


def boot(values, users, reps=1500, seed=7402026):
    values = np.asarray(values, float)
    values = values[:, None] if values.ndim == 1 else values
    _, inverse = np.unique(users, return_inverse=True)
    n = inverse.max() + 1
    su = np.zeros((n, values.shape[1]))
    np.add.at(su, inverse, values)
    count = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        ix = rng.integers(n, size=n)
        out.append(su[ix].sum(0) / count[ix].sum())
    return np.quantile(out, [0.025, 0.975], axis=0).T.tolist()
