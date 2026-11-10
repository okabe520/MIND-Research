"""Simplified category-aware history pooling; accepted BERT encoder unchanged."""
from project_paths import resolve as _project_path
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('MINER_FULL_ROOT', _project_path('outputs/simplified_training/preflight_cache')))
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
    """Candidate-conditioned single-vector category pooling. Compatibility name only."""
    def __init__(self, category_vectors):
        super().__init__()
        self.lam = nn.Parameter(torch.tensor(1.))
        cats = F.normalize(category_vectors.float(), dim=-1)
        self.register_buffer('similarity', cats@cats.T)

    def forward(self, h, c, hc, cc, valid):
        h,c=h.float(),c.float()
        bias=self.similarity[cc[:,:,None],hc[:,None,:]]
        safe=valid.clone();safe[~safe.any(-1),0]=True
        beta=(self.lam*bias).masked_fill(~safe[:,None,:],-torch.inf).softmax(-1)
        beta=beta*valid[:,None,:]  # all PAD => exact zero, including PAD gradients
        dots=torch.einsum('bhd,bcd->bch',h,c)
        score=(beta*dots).sum(-1)
        # Return shape-compatible zero for reused caller interfaces; never a loss term.
        return score,score.new_zeros(score.shape[0])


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
