"""Trainable BERT encoder with a single category-conditioned history pool."""

from project_paths import resolve as _project_path
import os
import sys
from pathlib import Path

ROOT = Path(
    os.environ.get("MINER_FULL_ROOT", _project_path("outputs/simplified_training/preflight_cache"))
)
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
    """Candidate-conditioned single-vector category pooling. Compatibility name only."""

    def __init__(self, category_vectors):
        super().__init__()
        self.lam = nn.Parameter(torch.tensor(1.0))
        cats = F.normalize(category_vectors.float(), dim=-1)
        self.register_buffer("similarity", cats @ cats.T)

    def forward(self, h, c, hc, cc, valid):
        """Return scores [B, C] and a zero placeholder penalty [B].

        h/c: vectors [B, H, D] / [B, C, D]; hc/cc: category IDs
        [B, H] / [B, C]; valid masks PAD history entries. There are no
        interest codes or weighted-predictor parameters in this head."""
        h, c = h.float(), c.float()
        category_bias = self.similarity[cc[:, :, None], hc[:, None, :]]
        safe_history_mask = valid.clone()
        safe_history_mask[~safe_history_mask.any(-1), 0] = True
        attention_weights = (
            (self.lam * category_bias)
            .masked_fill(~safe_history_mask[:, None, :], -torch.inf)
            .softmax(-1)
        )
        attention_weights = (
            attention_weights * valid[:, None, :]
        )  # all PAD => exact zero, including PAD gradients
        history_candidate_scores = torch.einsum("bhd,bcd->bch", h, c)
        scores = (attention_weights * history_candidate_scores).sum(-1)
        # Return shape-compatible zero for reused caller interfaces; never a loss term.
        return scores, scores.new_zeros(scores.shape[0])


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
        """Encode non-PAD occurrences with trainable BERT and category pooling.

        hi/ci are [B, H] / [B, C] news IDs; token arrays are [N, T].
        Repeated occurrences keep independent BERT dropout masks."""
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
    """Return impression AUC, clicked-item mean reciprocal rank, nDCG5 and nDCG10."""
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
