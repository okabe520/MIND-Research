"""Spectral-allocation model with a fixed random reconstruction of interest slots."""

from project_paths import resolve as _project_path
import os
import sys
import math
from pathlib import Path

OLD = Path(_project_path("assets/frozen"))
NEW = Path(os.environ.get("STRUCTURAL_ROOT", _project_path("assets/structural")))
sys.path.insert(0, str(OLD / "deps"))
os.environ.setdefault("CUDA_CACHE_PATH", str(NEW / "cache"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HOME", str(NEW / "cache"))
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)


class StructuralMINER(nn.Module):
    def __init__(
        self, vectors, categories, category_vectors, architecture="reconstruct", M=32, R=200
    ):
        super().__init__()
        D = vectors.shape[1]
        self.M = M
        self.R = R
        self.D = D
        self.architecture = architecture
        self.register_buffer("vectors", vectors, persistent=False)
        self.register_buffer("nc", categories, persistent=False)
        cats = F.normalize(category_vectors, dim=-1)
        self.register_buffer("similarity", cats @ cats.T, persistent=False)
        self.wh = nn.Linear(D, R, bias=False)
        self.codes = nn.Parameter(torch.randn(M, R) * 0.1)
        self.we = nn.Linear(D, D, bias=False)
        self.lam = nn.Parameter(torch.tensor(1.0))
        # One common N(0,1) matrix, independent of optimization seed and all policies.
        gen = torch.Generator(device="cpu").manual_seed(80261024)
        self.register_buffer("projection", torch.randn(M, M, generator=gen))
        self.cache = None

    def encode(self, hi, ks, cats=None):
        """Return (batch_indices, k, interests) groups with interests [b, G, k, D].

        hi is [B, H]; cats is [B, G] (all categories or candidate categories).
        Reconstruction forms the base bank before projecting to k output slots."""
        history_vectors = self.vectors[hi]
        projected_history = (
            torch.tanh(self.wh(history_vectors)) if self.cache is None else self.cache[0][hi]
        )
        if cats is None:
            cats = torch.arange(len(self.similarity), device=hi.device)[None, :].expand(len(hi), -1)
        valid_history = hi != 0
        safe_history_mask = valid_history.clone()
        safe_history_mask[~safe_history_mask.any(1), 0] = True
        interest_groups = []
        for k in sorted(set(ks)):
            batch_indices = torch.tensor([i for i, v in enumerate(ks) if v == k], device=hi.device)
            context = self.codes if self.architecture == "reconstruct" else self.codes[:k]
            content_logits = context @ projected_history[batch_indices].transpose(1, 2)
            category_bias = self.similarity[
                cats[batch_indices][:, :, None], self.nc[hi[batch_indices]][:, None, :]
            ]
            attention_weights = (
                (content_logits[:, None, :, :] + self.lam * category_bias[:, :, None, :])
                .masked_fill(~safe_history_mask[batch_indices, None, None, :], -torch.inf)
                .softmax(-1)
            )
            if self.architecture == "reconstruct":
                # Slice random output rows BEFORE multiplication; never mask a computed full output bank.
                attention_weights = (
                    (self.projection[:k] @ attention_weights)
                    .masked_fill(~safe_history_mask[batch_indices, None, None, :], -torch.inf)
                    .softmax(-1)
                )
            interest_vectors = torch.einsum(
                "bgkh,bhd->bgkd", attention_weights, history_vectors[batch_indices]
            )
            interest_groups.append((batch_indices, k, interest_vectors))
        return interest_groups

    def from_interests(self, parts, ci):
        """Match cached per-category interests to candidates ci [B, C]."""
        candidate_vectors = self.vectors[ci]
        candidate_queries = (
            F.gelu(self.we(candidate_vectors)) if self.cache is None else self.cache[1][ci]
        )
        scores = torch.zeros(ci.shape, device=ci.device)
        for ix, k, interest_vectors in parts:
            interest_vectors = interest_vectors[
                torch.arange(len(ix), device=ci.device)[:, None], self.nc[ci[ix]]
            ]
            interest_scores = (interest_vectors * candidate_vectors[ix, :, None, :]).sum(-1)
            interest_weights = (
                (interest_vectors * candidate_queries[ix, :, None, :]).sum(-1).softmax(-1)
            )
            scores[ix] = (interest_scores * interest_weights).sum(-1)
        return scores

    def forward(self, hi, ci, ks, regularization="pair", details=False):
        """Return candidate scores [B, C] and off-diagonal cosine penalties [B].

        ks contains one active count per row. details additionally returns
        interest vectors, per-interest dot products and predictor weights."""
        parts = self.encode(hi, ks, self.nc[ci])
        candidate_vectors = self.vectors[ci]
        candidate_queries = (
            F.gelu(self.we(candidate_vectors)) if self.cache is None else self.cache[1][ci]
        )
        scores = torch.zeros(ci.shape, device=ci.device)
        penalty = torch.zeros(len(hi), device=ci.device)
        diagnostics = []
        for ix, k, interest_vectors in parts:
            interest_scores = (interest_vectors * candidate_vectors[ix, :, None, :]).sum(-1)
            gate_logits = (interest_vectors * candidate_queries[ix, :, None, :]).sum(-1)
            interest_weights = gate_logits.softmax(-1)
            scores[ix] = (interest_scores * interest_weights).sum(-1)
            if regularization != "none" and k > 1:
                normalized_interests = F.normalize(interest_vectors, dim=-1, eps=1e-8)
                pairwise_cosine = normalized_interests @ normalized_interests.transpose(-1, -2)
                pair_penalty = (
                    pairwise_cosine.sum((-1, -2))
                    - pairwise_cosine.diagonal(dim1=-1, dim2=-2).sum(-1)
                ) / (k * (k - 1))
                mask = ci[ix] != 0
                penalty[ix] = (pair_penalty * mask).sum(1) / mask.sum(1).clamp_min(1)
            if details:
                diagnostics.append(
                    (ix, k, interest_vectors, interest_scores, gate_logits, interest_weights)
                )
        return (scores, penalty, diagnostics) if details else (scores, penalty)


def padded(rows, device="cuda"):
    """Pad variable-length history and candidate news IDs on the requested device."""
    H = max(1, max(len(h) for h, c in rows))
    C = max(len(c) for h, c in rows)
    return (
        torch.tensor([h + [0] * (H - len(h)) for h, c in rows], device=device),
        torch.tensor([c + [0] * (C - len(c)) for h, c in rows], device=device),
    )


def metric(y, s):
    """Compute impression AUC/MRR/nDCG with expected scores within ties."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s)
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    ss = s[o]
    # Algebraically identical fast path avoids Python candidate loops when there are no ties.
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
            d = 1 / np.log2(np.arange(min(k, len(y))) + 2)
            ideal = d[: min(k, int(pos))].sum()
            return float((ys[:k] * d).sum() / ideal) if ideal else float("nan")

        return [float(auc), mrr, fast_ndcg(5), fast_ndcg(10)]
    expected = ys.copy()
    rank = np.empty(len(y))
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and ss[j] == ss[i]:
            j += 1
        expected[i:j] = ys[i:j].mean()
        rank[o[i:j]] = (len(y) - j + 1 + len(y) - i) / 2
        i = j
    pos = y.sum()
    neg = len(y) - pos
    auc = (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else float("nan")
    mrr = float((expected / (np.arange(len(y)) + 1)).sum() / pos) if pos else float("nan")

    def ndcg(k):
        d = 1 / np.log2(np.arange(min(k, len(y))) + 2)
        ideal = d[: min(k, int(pos))].sum()
        return float((expected[:k] * d).sum() / ideal) if ideal else float("nan")

    return [float(auc), mrr, ndcg(5), ndcg(10)]
