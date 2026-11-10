"""AirRec-inspired spectrum allocation + random reconstruction; not atomic AirRec."""
from project_paths import resolve as _project_path
import os, sys, math
from pathlib import Path
OLD=Path(_project_path('assets/frozen'))
NEW=Path(os.environ.get('STRUCTURAL_ROOT',_project_path('assets/structural')))
sys.path.insert(0,str(OLD/'deps'))
os.environ.setdefault('CUDA_CACHE_PATH',str(NEW/'cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HOME',str(NEW/'cache'))
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)

class StructuralMINER(nn.Module):
 def __init__(self,vectors,categories,category_vectors,architecture='reconstruct',M=32,R=200):
  super().__init__(); D=vectors.shape[1]; self.M=M; self.R=R; self.D=D; self.architecture=architecture
  self.register_buffer('vectors',vectors,persistent=False)
  self.register_buffer('nc',categories,persistent=False)
  cats=F.normalize(category_vectors,dim=-1)
  self.register_buffer('similarity',cats@cats.T,persistent=False)
  self.wh=nn.Linear(D,R,bias=False); self.codes=nn.Parameter(torch.randn(M,R)*.1)
  self.we=nn.Linear(D,D,bias=False); self.lam=nn.Parameter(torch.tensor(1.))
  # One common N(0,1) matrix, independent of optimization seed and all policies.
  gen=torch.Generator(device='cpu').manual_seed(80261024)
  self.register_buffer('projection',torch.randn(M,M,generator=gen))
  self.cache=None

 def encode(self,hi,ks,cats=None):
  """Return category-conditioned interests for actual active output slots only."""
  h=self.vectors[hi]; z=torch.tanh(self.wh(h)) if self.cache is None else self.cache[0][hi]
  if cats is None: cats=torch.arange(len(self.similarity),device=hi.device)[None,:].expand(len(hi),-1)
  valid=hi!=0; safe=valid.clone(); safe[~safe.any(1),0]=True
  result=[]
  for k in sorted(set(ks)):
   ix=torch.tensor([i for i,v in enumerate(ks) if v==k],device=hi.device)
   context=self.codes if self.architecture=='reconstruct' else self.codes[:k]
   logits=context@z[ix].transpose(1,2)
   bias=self.similarity[cats[ix][:,:,None],self.nc[hi[ix]][:,None,:]]
   a=(logits[:,None,:,:]+self.lam*bias[:,:,None,:]).masked_fill(~safe[ix,None,None,:],-torch.inf).softmax(-1)
   if self.architecture=='reconstruct':
    # Slice random output rows BEFORE multiplication; never mask a computed full output bank.
    a=(self.projection[:k]@a).masked_fill(~safe[ix,None,None,:],-torch.inf).softmax(-1)
   e=torch.einsum('bgkh,bhd->bgkd',a,h[ix])
   result.append((ix,k,e))
  return result

 def from_interests(self,parts,ci):
  c=self.vectors[ci]; q=F.gelu(self.we(c)) if self.cache is None else self.cache[1][ci]
  score=torch.zeros(ci.shape,device=ci.device)
  for ix,k,e in parts:
   e=e[torch.arange(len(ix),device=ci.device)[:,None],self.nc[ci[ix]]]
   t=(e*c[ix,:,None,:]).sum(-1); gate=(e*q[ix,:,None,:]).sum(-1).softmax(-1)
   score[ix]=(t*gate).sum(-1)
  return score

 def forward(self,hi,ci,ks,regularization='pair',details=False):
  parts=self.encode(hi,ks,self.nc[ci]); c=self.vectors[ci]
  q=F.gelu(self.we(c)) if self.cache is None else self.cache[1][ci]
  score=torch.zeros(ci.shape,device=ci.device); penalty=torch.zeros(len(hi),device=ci.device); extra=[]
  for ix,k,e in parts:
   t=(e*c[ix,:,None,:]).sum(-1); g=(e*q[ix,:,None,:]).sum(-1); p=g.softmax(-1)
   score[ix]=(t*p).sum(-1)
   if regularization!='none' and k>1:
    n=F.normalize(e,dim=-1,eps=1e-8); cos=n@n.transpose(-1,-2)
    ld=(cos.sum((-1,-2))-cos.diagonal(dim1=-1,dim2=-2).sum(-1))/(k*(k-1))
    mask=ci[ix]!=0; penalty[ix]=(ld*mask).sum(1)/mask.sum(1).clamp_min(1)
   if details: extra.append((ix,k,e,t,g,p))
  return (score,penalty,extra) if details else (score,penalty)

def padded(rows,device='cuda'):
 H=max(1,max(len(h) for h,c in rows)); C=max(len(c) for h,c in rows)
 return (torch.tensor([h+[0]*(H-len(h)) for h,c in rows],device=device),
         torch.tensor([c+[0]*(C-len(c)) for h,c in rows],device=device))

def metric(y,s):
 """Full-impression AUC, mean clicked reciprocal rank, nDCG5/10; expected ties."""
 y=np.asarray(y,dtype=float); s=np.asarray(s); o=np.argsort(-s,kind='stable'); ys=y[o]; ss=s[o]
 # Algebraically identical fast path avoids Python candidate loops when there are no ties.
 if len(ss)<2 or not np.any(ss[1:]==ss[:-1]):
  pos=y.sum();neg=len(y)-pos
  auc=((ys*(len(y)-np.arange(len(y)))).sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else float('nan')
  mrr=float((ys/(np.arange(len(y))+1)).sum()/pos) if pos else float('nan')
  def fast_ndcg(k):
   d=1/np.log2(np.arange(min(k,len(y)))+2);ideal=d[:min(k,int(pos))].sum()
   return float((ys[:k]*d).sum()/ideal) if ideal else float('nan')
  return [float(auc),mrr,fast_ndcg(5),fast_ndcg(10)]
 expected=ys.copy(); rank=np.empty(len(y)); i=0
 while i<len(s):
  j=i+1
  while j<len(s) and ss[j]==ss[i]: j+=1
  expected[i:j]=ys[i:j].mean(); rank[o[i:j]]=(len(y)-j+1+len(y)-i)/2; i=j
 pos=y.sum(); neg=len(y)-pos
 auc=(rank[y==1].sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else float('nan')
 mrr=float((expected/(np.arange(len(y))+1)).sum()/pos) if pos else float('nan')
 def ndcg(k):
  d=1/np.log2(np.arange(min(k,len(y)))+2); ideal=d[:min(k,int(pos))].sum()
  return float((expected[:k]*d).sum()/ideal) if ideal else float('nan')
 return [float(auc),mrr,ndcg(5),ndcg(10)]
