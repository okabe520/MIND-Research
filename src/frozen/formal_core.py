"""Frozen-CLS MINER with fixed or history-length-based interest counts."""

from project_paths import resolve as _project_path
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MINER_FORMAL_ROOT", _project_path("assets/frozen")))
sys.path.insert(0, str(ROOT / "deps"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_CACHE_PATH", str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)


def active(n):
    """Return the history-length allocation, clamped to one through 32 heads."""
    return max(1, min(32, int(np.log2(max(1, n)))))


class MINER(nn.Module):
    def __init__(self, vectors, news_categories, category_vectors, R=200, K=32):
        super().__init__()
        D = vectors.shape[1]
        self.D = D
        self.R = R
        self.K = K
        self.register_buffer("vectors", vectors, persistent=False)
        self.register_buffer("nc", news_categories, persistent=False)
        cats = F.normalize(category_vectors, dim=-1)
        self.register_buffer("similarity", cats @ cats.T, persistent=False)
        self.wh = nn.Linear(D, R, bias=False)
        self.codes = nn.Parameter(torch.randn(K, R) * 0.1)
        self.we = nn.Linear(D, D, bias=False)
        self.lam = nn.Parameter(torch.tensor(1.0))
        self._cache = None
        self._user_cache = None

    def prepare_users(self, hi, allocation):
        """Cache interests [B, G, k, D] separately for each active-head group.

        hi is [B, H] news IDs. G is the category count including PAD.
        Candidates of the same category share exactly the same interests."""
        history_vectors = self.vectors[hi]
        projected_history = (
            torch.tanh(self.wh(history_vectors)) if self._cache is None else self._cache[0][hi]
        )
        head_counts = [
            active(n) if allocation == "dynamic" else int(allocation)
            for n in (hi != 0).sum(1).tolist()
        ]
        category_interests = []
        for k in sorted(set(head_counts)):
            batch_indices = torch.tensor(
                [i for i, x in enumerate(head_counts) if x == k], device=hi.device
            )
            content_logits = self.codes[:k] @ projected_history[batch_indices].transpose(1, 2)
            # Category-only bias means exact reuse for all candidates of that category.
            category_bias = self.similarity[:, self.nc[hi[batch_indices]]].permute(1, 0, 2)
            attention_logits = (
                content_logits[:, None, :, :] + self.lam * category_bias[:, :, None, :]
            )
            valid_history = hi[batch_indices] != 0
            valid_history = valid_history.clone()
            valid_history[~valid_history.any(1), 0] = True
            attention_weights = attention_logits.masked_fill(
                ~valid_history[:, None, None, :], -torch.inf
            ).softmax(-1)
            category_interests.append(
                (
                    batch_indices,
                    k,
                    torch.einsum(
                        "bgkh,bhd->bgkd", attention_weights, history_vectors[batch_indices]
                    ),
                )
            )
        self._user_cache = (head_counts, category_interests)

    def forward(self, hi, ci, allocation="4", regularization="pair"):
        """Return scores [B, C], regularization [B] and active counts.

        hi/ci are [B, H] / [B, C] news IDs. Dynamic allocation groups rows
        by k and slices codes before attention, rather than masking 32 heads.
        Pair regularization excludes diagonal cosine terms; paper includes them."""
        if self._user_cache is not None and regularization == "none":
            head_counts, items = self._user_cache
            candidate_vectors = self.vectors[ci]
            candidate_queries = (
                F.gelu(self.we(candidate_vectors)) if self._cache is None else self._cache[1][ci]
            )
            scores = torch.zeros(ci.shape, device=ci.device)
            for batch_indices, k, category_interests in items:
                cats = self.nc[ci[batch_indices]]
                selected_interests = category_interests[
                    torch.arange(len(batch_indices), device=ci.device)[:, None], cats
                ]
                individual = (
                    selected_interests * candidate_vectors[batch_indices][:, :, None, :]
                ).sum(-1)
                weights = (
                    (selected_interests * candidate_queries[batch_indices][:, :, None, :])
                    .sum(-1)
                    .softmax(-1)
                )
                scores[batch_indices] = (individual * weights).sum(-1)
            return scores, torch.zeros(len(hi), device=hi.device), head_counts
        history_vectors = self.vectors[hi]
        candidate_vectors = self.vectors[ci]
        projected_history = (
            torch.tanh(self.wh(history_vectors)) if self._cache is None else self._cache[0][hi]
        )
        candidate_queries = (
            F.gelu(self.we(candidate_vectors)) if self._cache is None else self._cache[1][ci]
        )
        lengths = (hi != 0).sum(1).tolist()
        head_counts = [active(n) if allocation == "dynamic" else int(allocation) for n in lengths]
        scores = torch.zeros(ci.shape, device=hi.device)
        penalty = torch.zeros(len(hi), device=hi.device)
        for k in sorted(set(head_counts)):
            batch_indices = torch.tensor(
                [i for i, x in enumerate(head_counts) if x == k], device=hi.device
            )
            history_batch = history_vectors[batch_indices]
            candidate_batch = candidate_vectors[batch_indices]
            query_batch = candidate_queries[batch_indices]
            content_logits = self.codes[:k] @ projected_history[batch_indices].transpose(1, 2)
            category_bias = self.similarity[
                self.nc[ci[batch_indices]][:, :, None], self.nc[hi[batch_indices]][:, None, :]
            ]
            attention_logits = (
                content_logits[:, None, :, :] + self.lam * category_bias[:, :, None, :]
            )
            valid_history = hi[batch_indices] != 0
            valid_history = valid_history.clone()
            valid_history[~valid_history.any(1), 0] = True
            attention_weights = attention_logits.masked_fill(
                ~valid_history[:, None, None, :], -torch.inf
            ).softmax(-1)
            interest_vectors = torch.einsum("bckh,bhd->bckd", attention_weights, history_batch)
            individual = (interest_vectors * candidate_batch[:, :, None, :]).sum(-1)
            weights = (interest_vectors * query_batch[:, :, None, :]).sum(-1).softmax(-1)
            scores[batch_indices] = (individual * weights).sum(-1)
            if regularization != "none":
                normalized = F.normalize(interest_vectors, dim=-1, eps=1e-8)
                cos = normalized @ normalized.transpose(-1, -2)
                if regularization == "paper":
                    ld = cos.mean((-1, -2))
                elif k > 1:
                    ld = (cos.sum((-1, -2)) - cos.diagonal(dim1=-1, dim2=-2).sum(-1)) / (
                        k * (k - 1)
                    )
                else:
                    ld = cos.sum((-1, -2)) * 0
                cmask = ci[batch_indices] != 0
                penalty[batch_indices] = (ld * cmask).sum(1) / cmask.sum(1).clamp_min(1)
        return scores, penalty, head_counts


def batch(rows, device="cuda"):
    """Pad history/candidate ID lists; empty histories still allocate one PAD slot."""
    h = [x[0] for x in rows]
    c = [x[1] for x in rows]
    H = max(1, max(map(len, h)))
    C = max(map(len, c))
    return torch.tensor([x + [0] * (H - len(x)) for x in h], device=device), torch.tensor(
        [x + [0] * (C - len(x)) for x in c], device=device
    )


def ranking(y, s):
    """Compute full-impression metrics with expected uniformly random tie ranks."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s)
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    ss = s[order]
    if len(ss) < 2 or not np.any(ss[1:] == ss[:-1]):
        pos = y.sum()
        neg = len(y) - pos
        auc = (
            ((ys * (len(y) - np.arange(len(y)))).sum() - pos * (pos + 1) / 2) / (pos * neg)
            if pos and neg
            else float("nan")
        )
        mrr = float((ys / (np.arange(len(y)) + 1)).sum() / pos) if pos else float("nan")

        def fast_ndcg(k):
            ds = 1 / np.log2(np.arange(min(k, len(y))) + 2)
            ideal = ds[: min(k, int(pos))].sum()
            return float((ys[:k] * ds).sum() / ideal) if ideal else float("nan")

        return [float(auc), mrr, fast_ndcg(5), fast_ndcg(10)]
    # Expected ranks/DCG for ties; MIND MRR = mean reciprocal rank over all clicked items.
    i = 0
    expected = ys.copy()
    while i < len(ss):
        j = i + 1
        while j < len(ss) and ss[j] == ss[i]:
            j += 1
        expected[i:j] = ys[i:j].mean()
        i = j
    pos = y.sum()
    neg = len(y) - pos
    if pos and neg:
        ranks = np.empty(len(y))
        i = 0
        while i < len(ss):
            j = i + 1
            while j < len(ss) and ss[j] == ss[i]:
                j += 1
            ranks[order[i:j]] = (len(y) - j + 1 + len(y) - i) / 2
            i = j
        auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    else:
        auc = float("nan")
    mrr = float((expected / (np.arange(len(y)) + 1)).sum() / pos) if pos else float("nan")

    def ndcg(k):
        discounts = 1 / np.log2(np.arange(min(k, len(y))) + 2)
        ideal = discounts[: min(k, int(pos))].sum()
        return float((expected[:k] * discounts).sum() / ideal) if ideal else float("nan")

    return [float(auc), mrr, ndcg(5), ndcg(10)]
