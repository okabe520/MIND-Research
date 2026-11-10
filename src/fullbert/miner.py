"""Trainable BERT title encoder and candidate-conditioned, fixed-K MINER head."""

from project_paths import resolve as _project_path
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MINER_FULL_ROOT", _project_path("assets/fullbert_inputs")))
OLD = Path(_project_path("assets/frozen"))
for key, value in {
    "HF_HOME": ROOT / "cache/hf",
    "TRANSFORMERS_CACHE": ROOT / "cache/hf",
    "CUDA_CACHE_PATH": ROOT / "cache/cuda",
    "TEMP": ROOT / "temp",
    "TMP": ROOT / "temp",
}.items():
    os.environ[key] = str(value)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(OLD / "deps"))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class MINERHead(nn.Module):
    def __init__(self, category_vectors, dimension=768, context=200, k=32):
        super().__init__()
        self.k = k
        self.wh = nn.Linear(dimension, context, bias=False)
        self.codes = nn.Parameter(torch.randn(k, context) * 0.1)
        self.we = nn.Linear(dimension, dimension, bias=False)
        self.lam = nn.Parameter(torch.tensor(1.0))
        cats = F.normalize(category_vectors.float(), dim=-1)
        self.register_buffer("similarity", cats @ cats.T)

    def forward(self, h, c, hc, cc, valid):
        # FP32 attention, dot products, and regularizer even with BF16 BERT.
        """Return candidate scores [B, C] and cosine regularization [B].

        h/c: news vectors [B, H, D] / [B, C, D]; hc/cc: category IDs
        [B, H] / [B, C]; valid: non-PAD history mask [B, H].
        K is the interest count and R the context dimension. Attention is
        conditioned on each candidate category, so interests are [B, C, K, D]."""
        h, c = h.float(), c.float()
        # Poly Attention logits: [B, K, H], plus category bias [B, C, H].
        projected_history = torch.tanh(self.wh(h))
        content_logits = torch.einsum("kr,bhr->bkh", self.codes, projected_history)
        category_bias = self.similarity[cc[:, :, None], hc[:, None, :]]
        safe_history_mask = valid.clone()
        safe_history_mask[~safe_history_mask.any(-1), 0] = (
            True  # that location contains an exact zero vector
        )
        attention_logits = content_logits[:, None] + self.lam * category_bias[:, :, None]
        attention_weights = attention_logits.masked_fill(
            ~safe_history_mask[:, None, None], -torch.inf
        ).softmax(-1)
        # Pool each candidate-conditioned head to [B, C, K, D].
        interest_vectors = torch.einsum("bckh,bhd->bckd", attention_weights, h)
        interest_scores = (interest_vectors * c[:, :, None]).sum(-1)
        # Weighted predictor: each candidate distributes weight over its K interests.
        interest_weights = (interest_vectors * F.gelu(self.we(c))[:, :, None]).sum(-1).softmax(-1)
        scores = (interest_weights * interest_scores).sum(-1)
        normalized_interests = F.normalize(interest_vectors, dim=-1, eps=1e-8)
        # Includes diagonal and all K^2 ordered pairs, then mean over candidates.
        disagreement_penalty = (
            (normalized_interests @ normalized_interests.transpose(-1, -2)).mean((-1, -2)).mean(-1)
        )
        return scores, disagreement_penalty


class FullMINER(nn.Module):
    def __init__(self, categories, category_vectors, checkpointing=True):
        super().__init__()
        self.bert = BertModel.from_pretrained(
            OLD / "bert", local_files_only=True, add_pooling_layer=False, attn_implementation="sdpa"
        )
        if checkpointing:
            self.bert.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        assert all(p.requires_grad for p in self.bert.parameters())
        self.head = MINERHead(category_vectors)
        self.register_buffer("nc", categories)

    def forward(self, hi, ci, token_ids, token_mask, amp=True):
        """Encode every non-PAD news occurrence, then score the candidates.

        hi/ci are news IDs [B, H] / [B, C]. token_ids/token_mask are
        [N, T] title arrays, with PAD news ID 0. BERT uses BF16 when amp is
        enabled; its CLS vectors are converted to FP32 before attention."""
        batch_size, history_length = hi.shape
        news_ids = torch.cat([hi, ci], 1)
        flat_news_ids = news_ids.flatten()
        non_padding_mask = flat_news_ids != 0
        # Occurrences are deliberately NOT deduplicated: independent BERT dropout.
        # No fitted news-vector cache is used during training.
        non_padding_ids = flat_news_ids[non_padding_mask].cpu()
        input_ids = token_ids[non_padding_ids].to(hi.device)
        attention_mask = token_mask[non_padding_ids].to(hi.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            encoded_news = self.bert(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state[:, 0]
        embeddings = (
            encoded_news.float()
            .new_zeros((flat_news_ids.numel(), 768))
            .index_copy(0, non_padding_mask.nonzero().flatten(), encoded_news.float())
        )
        embeddings = embeddings.reshape(batch_size, news_ids.shape[1], 768)
        return self.head(
            embeddings[:, :history_length],
            embeddings[:, history_length:],
            self.nc[hi],
            self.nc[ci],
            hi != 0,
        )


def official_metrics(labels, scores):
    """Return impression AUC, mean clicked reciprocal rank, nDCG5 and nDCG10.

    Candidates remain in their original exposure; NumPy argsort defines ties."""
    from sklearn.metrics import roc_auc_score

    y, s = np.asarray(labels), np.asarray(scores)
    # Same NumPy argsort tie handling as msnews/MIND/evaluate.py.
    order = np.argsort(s)[::-1]
    yy = y[order]
    pos = y.sum()
    if not pos or pos == len(y):
        raise ValueError("Undefined impression AUC: record and resolve, never silently drop")
    mrr = (yy / (np.arange(len(y)) + 1)).sum() / pos
    out = [float(roc_auc_score(y, s)), float(mrr)]
    for k in [5, 10]:
        d = np.log2(np.arange(min(k, len(y))) + 2)
        out.append(
            float(((2 ** yy[:k] - 1) / d).sum() / ((2 ** np.sort(y)[::-1][:k] - 1) / d).sum())
        )
    return out
