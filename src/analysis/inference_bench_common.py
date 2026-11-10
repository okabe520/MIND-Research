"""Cached scoring and timing primitives: A is weighted MINER; B is category pooling."""

from project_paths import recorded as _recorded_path
from project_paths import resolve as _project_path
import os
import sys
import json
import time
import hashlib
import subprocess
import platform
import gc
from pathlib import Path

O = Path(os.environ.get("MINER_INFERENCE_BENCH_OUT", _project_path("assets/inference_benchmark")))
D = Path(_project_path("assets/frozen"))
RUN = Path(_project_path("assets/fullbert_run"))
CODE = Path(_project_path("code/fullbert"))
OLD = Path(_project_path("assets/signal"))
AUDIT = Path(_project_path("assets/audit"))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    MINER_FULL_ROOT=str(O),
    HF_HOME=str(O / "cache/hf"),
    CUDA_CACHE_PATH=str(O / "cache/cuda"),
    TEMP=str(O / "temp"),
    TMP=str(O / "temp"),
    MPLCONFIGDIR=str(O / "cache/matplotlib"),
    HF_HUB_OFFLINE="1",
)
sys.path[:0] = [str(CODE), str(D / "deps")]
import miner as m

torch, np, F = m.torch, m.np, m.F
torch.set_grad_enabled(False)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(name, value):
    (O / name).write_text(
        json.dumps(
            value,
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
        for x in iter(lambda: f.read(8 * 2**20), b""):
            h.update(x)
    return h.hexdigest()


def resources():
    import psutil

    q = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    return dict(
        RAM_available_MiB=psutil.virtual_memory().available / 2**20,
        RAM_total_MiB=psutil.virtual_memory().total / 2**20,
        process_RSS_MiB=psutil.Process().memory_info().rss / 2**20,
        gpu_csv=q.stdout.strip(),
        gpu_query_error=q.stderr.strip(),
    )


def safe_environment():
    assert (
        torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2500 * 2**20
    ), "Insufficient free GPU memory for inference; no processes will be stopped"
    q = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    foreign = []
    for line in q.stdout.splitlines():
        try:
            pid = int(line.split(",")[0])
        except ValueError:
            continue
        name = Path(line.split(",", 1)[1].strip()).name.lower()
        if pid != os.getpid() and name in ["python.exe", "pythonw.exe", "torchrun.exe"]:
            foreign.append(line)
    assert not foreign, "Unrelated GPU compute process detected: " + repr(foreign)
    idle = resources()
    util = float(idle["gpu_csv"].split(",")[3].strip())
    assert util <= 20, "GPU already busy before benchmark: " + str(idle)
    import psutil

    return dict(
        cpu=platform.processor(),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(),
        OS=platform.platform(),
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        gpu_initial=idle,
        threads=torch.get_num_threads(),
        TF32=False,
        encoder_dtype="BF16; cached vectors/head FP32",
        compute_processes=q.stdout,
    )


class CategoryHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lam = torch.nn.Parameter(head.lam.detach().cpu().clone(), requires_grad=False)
        self.register_buffer("similarity", head.similarity.detach().cpu().clone())


def load_heads():
    """Load weighted MINER and a category-only view of the same learned lam."""
    state = torch.load(
        RUN / "checkpoints" / read(RUN / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    a = m.MINERHead(torch.from_numpy(np.load(D / "category_glove.npy"))).eval()
    a.load_state_dict({k[5:]: v for k, v in state["model"].items() if k.startswith("head.")})
    a.requires_grad_(False)
    b = CategoryHead(a).eval()
    del state
    gc.collect()
    return a, b


def workload(events):
    """Compact news IDs and sort fixed exposure batches by candidate count.

    Batches store original row indices so predictions recover exposure order."""
    ids = np.array(sorted({x for e in events for x in e["h"] + e["c"] if x}), np.int64)
    mapping = np.zeros(len(np.load(D / "news_category.npy")), np.int64)
    mapping[ids] = np.arange(1, len(ids) + 1)
    order = sorted(range(len(events)), key=lambda i: len(events[i]["c"]))
    batches = []
    for a in range(0, len(order), 16):
        ix = order[a : a + 16]
        es = [events[i] for i in ix]
        H = max(1, max(len(e["h"]) for e in es))
        C = max(len(e["c"]) for e in es)
        hi = torch.tensor([mapping[e["h"]].tolist() + [0] * (H - len(e["h"])) for e in es])
        ci = torch.tensor([mapping[e["c"]].tolist() + [0] * (C - len(e["c"])) for e in es])
        batches.append((ix, hi, ci, [len(e["c"]) for e in es]))
    cats = np.zeros(len(ids) + 1, np.int64)
    cats[1:] = np.load(D / "news_category.npy")[ids]
    return dict(ids=ids, batches=batches, cats=cats, n=len(events), events=events)


def cache_vectors(work):
    raw = np.load(AUDIT / "best_news_vectors.npy", mmap_mode="r")
    v = np.zeros((len(work["ids"]) + 1, 768), np.float32)
    v[1:] = raw[work["ids"]]
    return torch.from_numpy(v).cuda()


def prepare(kind, head, V):
    """Cache V [N, D]; weighted MINER also caches Z [N, R] and Q [N, D]."""
    if kind == "A":
        return dict(V=V, Z=torch.tanh(head.wh(V)), Q=F.gelu(head.we(V)))
    return dict(V=V)


def history_A(head, cache, hi, cat):
    """Build weighted-MINER interests [B, G, K, D] from hi [B, H].

    G is the number of news categories. Category-conditioned history
    attention is shared by all candidates in the same category."""
    valid_history = hi != 0
    safe_history_mask = valid_history.clone()
    safe_history_mask[~safe_history_mask.any(-1), 0] = True
    content_logits = head.codes @ cache["Z"][hi].transpose(-1, -2)
    category_bias = head.similarity[:, cat[hi]].permute(1, 0, 2)
    attention_weights = (
        (content_logits[:, None] + head.lam * category_bias[:, :, None])
        .masked_fill(~safe_history_mask[:, None, None], -torch.inf)
        .softmax(-1)
    )
    return torch.einsum("bgkh,bhd->bgkd", attention_weights, cache["V"][hi])


def history_B(head, cache, hi, cat):
    """Build category-only history vectors [B, G, D] from hi [B, H].

    The validity multiplier makes empty histories exactly zero."""
    valid_history = hi != 0
    safe_history_mask = valid_history.clone()
    safe_history_mask[~safe_history_mask.any(-1), 0] = True
    category_bias = head.similarity[:, cat[hi]].permute(1, 0, 2)
    attention_weights = (head.lam * category_bias).masked_fill(
        ~safe_history_mask[:, None, :], -torch.inf
    ).softmax(-1) * valid_history[:, None, :]
    return torch.einsum("bgh,bhd->bgd", attention_weights, cache["V"][hi])


def match_A(head, cache, user, ci, cat):
    """Score ci [B, C] using [B, G, K, D] interests and per-candidate gates."""
    parts = []
    batch_indices = torch.arange(len(ci), device=ci.device)[:, None]
    for j in range(0, ci.shape[1], 32):
        candidate_ids = ci[:, j : j + 32]
        interest_vectors = user[batch_indices, cat[candidate_ids]]
        interest_scores = (interest_vectors * cache["V"][candidate_ids][:, :, None]).sum(-1)
        interest_weights = (
            (interest_vectors * cache["Q"][candidate_ids][:, :, None]).sum(-1).softmax(-1)
        )
        parts.append((interest_weights * interest_scores).sum(-1))
    return torch.cat(parts, -1)


def match_B(head, cache, user, ci, cat):
    """Score ci [B, C] using one pooled vector per history/category."""
    parts = []
    batch_indices = torch.arange(len(ci), device=ci.device)[:, None]
    for j in range(0, ci.shape[1], 32):
        candidate_ids = ci[:, j : j + 32]
        user_vectors = user[batch_indices, cat[candidate_ids]]
        parts.append((user_vectors * cache["V"][candidate_ids]).sum(-1))
    return torch.cat(parts, -1)


def rank_pass(kind, head, cache, work, cat, instrument=False):
    """Time GPU scoring, transfers and CPU sorting; return ordered predictions.

    CUDA event profiling is optional and separate from primary wall timing."""
    history = history_A if kind == "A" else history_B
    matching = match_A if kind == "A" else match_B
    pred = [None] * work["n"]
    pairs = []
    cpu_sort = 0.0
    cpu_transfer = 0.0
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for ix, h, c, lengths in work["batches"]:
        t = time.perf_counter()
        hi = h.cuda()
        ci = c.cuda()
        cpu_transfer += time.perf_counter() - t
        if instrument:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            z = torch.cuda.Event(enable_timing=True)
            a.record()
        u = history(head, cache, hi, cat)
        if instrument:
            b.record()
        scores = matching(head, cache, u, ci, cat)
        if instrument:
            z.record()
            pairs.append((a, b, z))
        array = scores.cpu().numpy()
        t = time.perf_counter()
        for i, row, n in zip(ix, array, lengths):
            v = row[:n].copy()
            order = np.argsort(v)[::-1]
            pred[i] = v
        cpu_sort += time.perf_counter() - t
        del u, scores, hi, ci
    torch.cuda.synchronize()
    wall = time.perf_counter() - begin
    result = dict(
        wall_seconds=wall,
        impressions_per_second=work["n"] / wall,
        cpu_sort_seconds=cpu_sort,
        host_to_device_wall_seconds=cpu_transfer,
        peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
    )
    if instrument:
        result.update(
            history_GPU_seconds=sum(a.elapsed_time(b) for a, b, z in pairs) / 1000,
            matching_GPU_seconds=sum(b.elapsed_time(z) for a, b, z in pairs) / 1000,
        )
    return result, pred


def metric(y, s):
    """Return AUC, clicked-item mean reciprocal rank, nDCG5 and nDCG10."""
    from scipy.stats import rankdata

    y = np.asarray(y)
    s = np.asarray(s)
    P = y.sum()
    N = len(y) - P
    assert P and N and np.isfinite(s).all()
    yy = y[np.argsort(s)[::-1]]
    return np.array(
        [
            (rankdata(s)[y == 1].sum() - P * (P + 1) / 2) / (P * N),
            (yy / np.arange(1, len(y) + 1)).sum() / P,
            *[
                (yy[:k] / np.log2(np.arange(min(k, len(y))) + 2)).sum()
                / (np.sort(y)[::-1][:k] / np.log2(np.arange(min(k, len(y))) + 2)).sum()
                for k in [5, 10]
            ],
        ]
    )


def bootstrap(v, users):
    """Paired user-cluster bootstrap over full-impression metric differences."""
    _, ui = np.unique(users, return_inverse=True)
    n = ui.max() + 1
    su = np.zeros((n, 4))
    np.add.at(su, ui, v)
    ct = np.bincount(ui)
    rng = np.random.default_rng(7402026)
    out = []
    for _ in range(1500):
        ix = rng.integers(n, size=n)
        out.append(su[ix].sum(0) / ct[ix].sum())
    return np.quantile(out, [0.025, 0.975], axis=0).T.tolist()
