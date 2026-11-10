"""Shared paths, metric definitions and paired user-cluster bootstrap for attribution."""

from project_paths import recorded as _recorded_path
from project_paths import resolve as _project_path
import os
import sys
import json
import time
import hashlib
from pathlib import Path

O = Path(os.environ.get("MINER_SIGNAL_OUT", _project_path("assets/signal")))
R = Path(_project_path("assets/fullbert_run"))
D = Path(_project_path("assets/frozen"))
PREV = Path(_project_path("assets/audit"))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    MINER_FULL_ROOT=str(O),
    MINER_PREFLIGHT_ROOT=str(O),
    TEMP=str(O / "temp"),
    TMP=str(O / "temp"),
)
sys.path.insert(0, str(D / "deps"))
import numpy as np


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, o):
    (O / n).write_text(
        json.dumps(
            o,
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


def metric(y, s):
    from scipy.stats import rankdata

    y = np.asarray(y)
    s = np.asarray(s)
    P = y.sum()
    N = len(y) - P
    assert P > 0 and N > 0 and np.isfinite(s).all()
    yy = y[np.argsort(s)[::-1]]
    auc = (rankdata(s)[y == 1].sum() - P * (P + 1) / 2) / (P * N)
    rr = np.sum(yy / np.arange(1, len(y) + 1)) / P
    nd = []
    for k in [5, 10]:
        n = min(k, len(y))
        disc = 1 / np.log2(np.arange(n) + 2)
        nd.append((yy[:n] * disc).sum() / (np.sort(y)[::-1][:n] * disc).sum())
    return np.array([auc, rr, *nd])


def load_torch():
    sys.path.insert(0, _project_path("code/fullbert"))
    import miner

    miner.torch.set_grad_enabled(False)
    return miner


def entropy(p, torch):
    return -(p * p.clamp_min(1e-15).log()).sum(-1)


def bootstrap(vals, users, reps=1500, seed=7302026):
    vals = np.asarray(vals, float)
    if vals.ndim == 1:
        vals = vals[:, None]
    _, ui = np.unique(users, return_inverse=True)
    G = ui.max() + 1
    sums = np.zeros((G, vals.shape[1]))
    np.add.at(sums, ui, vals)
    cnt = np.bincount(ui)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(reps):
        ix = rng.integers(G, size=G)
        means.append(sums[ix].sum(0) / cnt[ix].sum())
    return np.quantile(means, [0.025, 0.975], axis=0).T.tolist()
