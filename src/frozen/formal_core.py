"""MINER eq.1-7; frozen raw BERT CLS, candidate-aware GloVe bias."""
from project_paths import resolve as _project_path
import os,sys
from pathlib import Path
ROOT=Path(os.environ.get('MINER_FORMAL_ROOT',_project_path('assets/frozen')))
sys.path.insert(0,str(ROOT/'deps'));os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('CUDA_CACHE_PATH',str(ROOT));os.environ.setdefault('HF_HOME',str(ROOT));os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
def active(n):return max(1,min(32,int(np.log2(max(1,n)))))
class MINER(nn.Module):
 def __init__(self,vectors,news_categories,category_vectors,R=200,K=32):
  super().__init__();D=vectors.shape[1];self.D=D;self.R=R;self.K=K
  self.register_buffer('vectors',vectors,persistent=False);self.register_buffer('nc',news_categories,persistent=False)
  cats=F.normalize(category_vectors,dim=-1);self.register_buffer('similarity',cats@cats.T,persistent=False)
  self.wh=nn.Linear(D,R,bias=False);self.codes=nn.Parameter(torch.randn(K,R)*.1);self.we=nn.Linear(D,D,bias=False);self.lam=nn.Parameter(torch.tensor(1.))
  self._cache=None
  self._user_cache=None
 def prepare_users(self,hi,allocation):
  hist=self.vectors[hi];z=torch.tanh(self.wh(hist)) if self._cache is None else self._cache[0][hi]
  ks=[active(n) if allocation=='dynamic' else int(allocation) for n in (hi!=0).sum(1).tolist()];items=[]
  for k in sorted(set(ks)):
   ix=torch.tensor([i for i,x in enumerate(ks) if x==k],device=hi.device)
   base=self.codes[:k]@z[ix].transpose(1,2)
   # Category-only bias means exact reuse for all candidates of that category.
   bias=self.similarity[:,self.nc[hi[ix]]].permute(1,0,2)
   logits=base[:,None,:,:]+self.lam*bias[:,:,None,:]
   valid=hi[ix]!=0;valid=valid.clone();valid[~valid.any(1),0]=True
   a=logits.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
   items.append((ix,k,torch.einsum('bgkh,bhd->bgkd',a,hist[ix])))
  self._user_cache=(ks,items)
 def forward(self,hi,ci,allocation='4',regularization='pair'):
  if self._user_cache is not None and regularization=='none':
   ks,items=self._user_cache;cand=self.vectors[ci]
   query=F.gelu(self.we(cand)) if self._cache is None else self._cache[1][ci]
   scores=torch.zeros(ci.shape,device=ci.device)
   for ix,k,ecat in items:
    cats=self.nc[ci[ix]];e=ecat[torch.arange(len(ix),device=ci.device)[:,None],cats]
    individual=(e*cand[ix][:,:,None,:]).sum(-1);weights=(e*query[ix][:,:,None,:]).sum(-1).softmax(-1)
    scores[ix]=(individual*weights).sum(-1)
   return scores,torch.zeros(len(hi),device=hi.device),ks
  hist=self.vectors[hi];cand=self.vectors[ci]
  z=torch.tanh(self.wh(hist)) if self._cache is None else self._cache[0][hi]
  query=F.gelu(self.we(cand)) if self._cache is None else self._cache[1][ci]
  lengths=(hi!=0).sum(1).tolist();ks=[active(n) if allocation=='dynamic' else int(allocation) for n in lengths]
  scores=torch.zeros(ci.shape,device=hi.device);penalty=torch.zeros(len(hi),device=hi.device)
  for k in sorted(set(ks)):
   ix=torch.tensor([i for i,x in enumerate(ks) if x==k],device=hi.device)
   h=hist[ix];c=cand[ix];q=query[ix];base=self.codes[:k]@z[ix].transpose(1,2)
   bias=self.similarity[self.nc[ci[ix]][:,:,None],self.nc[hi[ix]][:,None,:]]
   logits=base[:,None,:,:]+self.lam*bias[:,:,None,:]
   valid=hi[ix]!=0;valid=valid.clone();valid[~valid.any(1),0]=True
   a=logits.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
   interests=torch.einsum('bckh,bhd->bckd',a,h)
   individual=(interests*c[:,:,None,:]).sum(-1)
   weights=(interests*q[:,:,None,:]).sum(-1).softmax(-1)
   scores[ix]=(individual*weights).sum(-1)
   if regularization!='none':
    normalized=F.normalize(interests,dim=-1,eps=1e-8);cos=normalized@normalized.transpose(-1,-2)
    if regularization=='paper':ld=cos.mean((-1,-2))
    elif k>1:ld=(cos.sum((-1,-2))-cos.diagonal(dim1=-1,dim2=-2).sum(-1))/(k*(k-1))
    else:ld=cos.sum((-1,-2))*0
    cmask=ci[ix]!=0;penalty[ix]=(ld*cmask).sum(1)/cmask.sum(1).clamp_min(1)
  return scores,penalty,ks
def batch(rows,device='cuda'):
 h=[x[0] for x in rows];c=[x[1] for x in rows];H=max(1,max(map(len,h)));C=max(map(len,c))
 return torch.tensor([x+[0]*(H-len(x)) for x in h],device=device),torch.tensor([x+[0]*(C-len(x)) for x in c],device=device)
def ranking(y,s):
 y=np.asarray(y,dtype=float);s=np.asarray(s);order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order]
 if len(ss)<2 or not np.any(ss[1:]==ss[:-1]):
  pos=y.sum();neg=len(y)-pos
  auc=((ys*(len(y)-np.arange(len(y)))).sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else float('nan')
  mrr=float((ys/(np.arange(len(y))+1)).sum()/pos) if pos else float('nan')
  def fast_ndcg(k):
   ds=1/np.log2(np.arange(min(k,len(y)))+2);ideal=ds[:min(k,int(pos))].sum()
   return float((ys[:k]*ds).sum()/ideal) if ideal else float('nan')
  return [float(auc),mrr,fast_ndcg(5),fast_ndcg(10)]
 # Expected ranks/DCG for ties; MIND MRR = mean reciprocal rank over all clicked items.
 i=0;expected=ys.copy()
 while i<len(ss):
  j=i+1
  while j<len(ss) and ss[j]==ss[i]:j+=1
  expected[i:j]=ys[i:j].mean();i=j
 pos=y.sum();neg=len(y)-pos
 if pos and neg:
  ranks=np.empty(len(y));i=0
  while i<len(ss):
   j=i+1
   while j<len(ss) and ss[j]==ss[i]:j+=1
   ranks[order[i:j]]=(len(y)-j+1+len(y)-i)/2;i=j
  auc=(ranks[y==1].sum()-pos*(pos+1)/2)/(pos*neg)
 else:auc=float('nan')
 mrr=float((expected/(np.arange(len(y))+1)).sum()/pos) if pos else float('nan')
 def ndcg(k):
  discounts=1/np.log2(np.arange(min(k,len(y)))+2);ideal=discounts[:min(k,int(pos))].sum()
  return float((expected[:k]*discounts).sum()/ideal) if ideal else float('nan')
 return [float(auc),mrr,ndcg(5),ndcg(10)]
