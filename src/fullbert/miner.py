"""Fixed-K MINER-weighted, paper equations 1--7, full pretrained BERT training."""
from project_paths import resolve as _project_path
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('MINER_FULL_ROOT', _project_path('assets/fullbert_inputs')))
OLD = Path(_project_path('assets/frozen'))
for key, value in {'HF_HOME': ROOT/'cache/hf', 'TRANSFORMERS_CACHE': ROOT/'cache/hf',
                   'CUDA_CACHE_PATH': ROOT/'cache/cuda', 'TEMP': ROOT/'temp', 'TMP': ROOT/'temp'}.items():
    os.environ[key] = str(value)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.path.insert(0, str(OLD/'deps'))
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
        self.codes = nn.Parameter(torch.randn(k, context)*.1)
        self.we = nn.Linear(dimension, dimension, bias=False)
        self.lam = nn.Parameter(torch.tensor(1.))
        cats = F.normalize(category_vectors.float(), dim=-1)
        self.register_buffer('similarity', cats@cats.T)

    def forward(self, h, c, hc, cc, valid):
        # FP32 attention, dot products, and regularizer even with BF16 BERT.
        h, c = h.float(), c.float()
        z = torch.tanh(self.wh(h))
        base = torch.einsum('kr,bhr->bkh', self.codes, z)
        bias = self.similarity[cc[:, :, None], hc[:, None, :]]
        safe = valid.clone()
        safe[~safe.any(-1), 0] = True  # that location contains an exact zero vector
        logits = base[:, None] + self.lam*bias[:, :, None]
        a = logits.masked_fill(~safe[:, None, None], -torch.inf).softmax(-1)
        e = torch.einsum('bckh,bhd->bckd', a, h)
        individual = (e*c[:, :, None]).sum(-1)
        gate = (e*F.gelu(self.we(c))[:, :, None]).sum(-1).softmax(-1)
        score = (gate*individual).sum(-1)
        n = F.normalize(e, dim=-1, eps=1e-8)
        # Includes diagonal and all K^2 ordered pairs, then mean over candidates.
        reg = (n@n.transpose(-1, -2)).mean((-1, -2)).mean(-1)
        return score, reg


class FullMINER(nn.Module):
    def __init__(self, categories, category_vectors, checkpointing=True):
        super().__init__()
        self.bert = BertModel.from_pretrained(OLD/'bert', local_files_only=True,
            add_pooling_layer=False, attn_implementation='sdpa')
        if checkpointing:
            self.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        assert all(p.requires_grad for p in self.bert.parameters())
        self.head = MINERHead(category_vectors)
        self.register_buffer('nc', categories)

    def forward(self, hi, ci, token_ids, token_mask, amp=True):
        b, hlen = hi.shape
        all_ids = torch.cat([hi, ci], 1)
        flat = all_ids.flatten()
        valid = flat != 0
        # Occurrences are deliberately NOT deduplicated: independent BERT dropout.
        # No fitted news-vector cache is used during training.
        ids = flat[valid].cpu()
        toks = token_ids[ids].to(hi.device)
        masks = token_mask[ids].to(hi.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            enc = self.bert(input_ids=toks, attention_mask=masks).last_hidden_state[:, 0]
        embeddings = enc.float().new_zeros((flat.numel(), 768)).index_copy(0, valid.nonzero().flatten(), enc.float())
        embeddings = embeddings.reshape(b, all_ids.shape[1], 768)
        return self.head(embeddings[:, :hlen], embeddings[:, hlen:], self.nc[hi], self.nc[ci], hi != 0)


def official_metrics(labels, scores):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(labels), np.asarray(scores)
    # Same NumPy argsort tie handling as msnews/MIND/evaluate.py.
    order = np.argsort(s)[::-1]
    yy = y[order]
    pos = y.sum()
    if not pos or pos == len(y):
        raise ValueError('Undefined impression AUC: record and resolve, never silently drop')
    mrr = (yy/(np.arange(len(y))+1)).sum()/pos
    out = [float(roc_auc_score(y, s)), float(mrr)]
    for k in [5, 10]:
        d = np.log2(np.arange(min(k, len(y)))+2)
        out.append(float(((2**yy[:k]-1)/d).sum()/((2**np.sort(y)[::-1][:k]-1)/d).sum()))
    return out
