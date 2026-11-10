"""Population-score mixing, within-impression normalization and ranking metrics."""

from project_paths import recorded as _recorded_path
from project_paths import resolve as _project_path
import os
import sys
import json
import time
import hashlib
from pathlib import Path

O = Path(os.environ.get("MINER_SHRINK_OUT", _project_path("assets/shrinkage")))
D = Path(_project_path("assets/frozen"))
S = Path(_project_path("assets/signal"))
R = Path(_project_path("assets/fullbert_run"))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    TEMP=str(O / "temp"),
    TMP=str(O / "temp"),
    MPLCONFIGDIR=str(O / "mpl_cache"),
)
sys.path.insert(0, str(D / "deps"))
import numpy as np


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, x):
    (O / n).write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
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


def metric(y, s, tie_expected=False):
    """Compute full-impression metrics with official argsort or expected ties."""
    from scipy.stats import rankdata

    y = np.asarray(y)
    s = np.asarray(s)
    P = y.sum()
    N = len(y) - P
    assert 0 < P < len(y) and np.isfinite(s).all()
    rank = rankdata(s)
    auc = (rank[y == 1].sum() - P * (P + 1) / 2) / (P * N)
    order = np.argsort(s)[::-1]
    yy = y[order]
    rr = np.sum(yy / np.arange(1, len(y) + 1)) / P
    if tie_expected:
        gains = np.empty(len(y), float)
        a = 0
        while a < len(y):
            b = a + 1
            while b < len(y) and s[order[b]] == s[order[a]]:
                b += 1
            gains[a:b] = yy[a:b].mean()
            a = b
        yy = gains
        rr = np.sum(yy / np.arange(1, len(y) + 1)) / P
    nd = []
    for k in [5, 10]:
        n = min(k, len(y))
        disc = 1 / np.log2(np.arange(n) + 2)
        ideal = (np.sort(y)[::-1][:n] * disc).sum()
        nd.append((yy[:n] * disc).sum() / ideal)
    return np.array([auc, rr, *nd])


def normalized(v):
    v = np.asarray(v, np.float64)
    sd = v.std(ddof=0)
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def mix(s, f, h, k, kind):
    """Combine personal and population scores using history-dependent weights.

    The zero-mixture setting returns the original FP32 scores unchanged."""
    if k == 0:
        return np.asarray(s).copy()
    s = np.asarray(s, np.float64)
    f = np.asarray(f, np.float64)
    if kind == "normalized":
        s = normalized(s)
        f = normalized(f)
    if h == 0:
        return f.astype(np.float32)
    return ((h * s + k * f) / (h + k)).astype(np.float32)


def boot(vals, users, reps=1500, seed=7402026):
    v = np.asarray(vals, float)
    if v.ndim == 1:
        v = v[:, None]
    _, ui = np.unique(users, return_inverse=True)
    G = ui.max() + 1
    su = np.zeros((G, v.shape[1]))
    np.add.at(su, ui, v)
    ct = np.bincount(ui)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        ix = rng.integers(G, size=G)
        out.append(su[ix].sum(0) / ct[ix].sum())
    return np.quantile(out, [0.025, 0.975], axis=0).T.tolist()
