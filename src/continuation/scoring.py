"""Four scoring interventions using one freshly encoded checkpoint cache."""
import time,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata
from analysis.shared_attention import SharedAttention
METHODS=['full','category','shared','uniform']
def metric(y,s):
 y=np.asarray(y);n=len(y);p=int(y.sum());assert 0<p<n
 order=np.argsort(s)[::-1];yy=y[order];ss=s[order]
 ranks=rankdata(s) if np.any(ss[1:]==ss[:-1]) else None
 ranksum=(ranks*y).sum() if ranks is not None else (yy*(n-np.arange(n))).sum()
 auc=(ranksum-p*(p+1)/2)/(p*(n-p));mrr=(yy/(np.arange(n)+1)).sum()/p
 nd=[]
 for k in [5,10]:
  discount=1/np.log2(np.arange(min(k,n))+2);nd.append(float((yy[:k]*discount).sum()/discount[:min(k,p)].sum()))
 return [float(auc),float(mrr),*nd]
def evaluate(t,out,step,check):
 import recovery as r
 from miner import official_metrics
 start=time.perf_counter();rng=r.capture_rng();was=t.model.training;t.model.eval();out=Path(out);out.mkdir(exist_ok=True)
 ev=t.data['events']['validation'];offsets=np.cumsum([0]+[len(e['c']) for e in ev]);scores={k:np.zeros(offsets[-1],np.float32) for k in METHODS}
 try:
  with torch.inference_mode():
   V=torch.zeros((len(t.token_ids),768),device='cuda');encstart=time.perf_counter()
   for i in range(1,len(V),128):
    check()
    with torch.autocast('cuda',dtype=torch.bfloat16):v=t.model.bert(input_ids=t.token_ids[i:i+128].cuda(),attention_mask=t.token_masks[i:i+128].cuda()).last_hidden_state[:,0]
    V[i:i+128]=v.float()
   torch.cuda.synchronize();encseconds=time.perf_counter()-encstart
   # Every state receives its own saved vectors; never borrow the old five-epoch cache.
   np.save(out/'news_vectors.npy',V.cpu().numpy());head=t.model.head;shared_attention=SharedAttention(head.codes).eval();Z=torch.tanh(head.wh(V));Q=F.gelu(head.we(V));nc=t.model.nc
   order=sorted(range(len(ev)),key=lambda j:len(ev[j]['c']))
   for a in range(0,len(order),16):
    check();ix=order[a:a+16];ee=[ev[j] for j in ix];H=max(1,max(len(e['h']) for e in ee));C=max(len(e['c']) for e in ee)
    hi=torch.tensor([e['h']+[0]*(H-len(e['h'])) for e in ee],device='cuda');ci=torch.tensor([e['c']+[0]*(C-len(e['c'])) for e in ee],device='cuda');valid=hi!=0;safe=valid.clone();safe[~safe.any(-1),0]=True
    histories=V[hi];shared_base=shared_attention(Z[hi]);base=head.codes@Z[hi].transpose(-1,-2);bias=head.similarity[:,nc[hi]].permute(1,0,2)
    alpha=(base[:,None]+head.lam*bias[:,:,None]).masked_fill(~safe[:,None,None],-torch.inf).softmax(-1)
    interests=torch.einsum('bgkh,bhd->bgkd',alpha,histories);mean=(histories*valid[:,:,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None];parts={k:[] for k in METHODS}
    for j in range(0,C,32):
     ids=ci[:,j:j+32];cand=V[ids];cats=nc[ids];E=interests[torch.arange(len(ix),device='cuda')[:,None],cats]
     parts['full'].append(((E*cand[:,:,None]).sum(-1)*(E*Q[ids][:,:,None]).sum(-1).softmax(-1)).sum(-1))
     cb=head.lam*head.similarity[cats[:,:,None],nc[hi][:,None,:]];dots=torch.einsum('bhd,bcd->bch',histories,cand)
     catweights=cb.masked_fill(~safe[:,None],-torch.inf).softmax(-1);sharedweights=(shared_base[:,None]+cb).masked_fill(~safe[:,None],-torch.inf).softmax(-1)
     parts['category'].append((catweights*dots).sum(-1));parts['shared'].append((sharedweights*dots).sum(-1));parts['uniform'].append((mean[:,None]*cand).sum(-1))
    for k in METHODS:
     batch=torch.cat(parts[k],-1).cpu().numpy()
     for row,event,index in zip(batch,ee,ix):scores[k][offsets[index]:offsets[index+1]]=row[:len(event['c'])]
   del V,Z,Q,interests,alpha,parts,histories,base,bias,mean
  metrics={k:np.array([metric(e['labels'],scores[k][b:c]) for e,b,c in zip(ev,offsets[:-1],offsets[1:])]) for k in METHODS}
  for k in METHODS:
   for i in np.linspace(0,len(ev)-1,32,dtype=int):
    expected=official_metrics(ev[i]['labels'],scores[k][offsets[i]:offsets[i+1]]);assert np.allclose(metrics[k][i],expected,atol=1e-12,rtol=0)
  np.savez_compressed(out/'predictions.npz',offsets=offsets,**scores)
  np.savez_compressed(out/'metrics.npz',**metrics)
  summary=dict(additional_update=step,global_optimizer_step=7405+step,metrics_order=['AUC','MRR','nDCG@5','nDCG@10'],metrics={k:metrics[k].mean(0).tolist() for k in METHODS},encoding_seconds=encseconds,seconds=time.perf_counter()-start,impressions=len(ev),official_dev_labels=False)
  (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print('EVALUATION',json.dumps(summary),flush=True);return metrics,summary
 finally:
  t.model.train(was);r.restore_rng(rng);torch.cuda.empty_cache()
def bootstrap(delta,users,reps=1500,seed=11112026):
 _,inv=np.unique(users,return_inverse=True);counts=np.bincount(inv);a=np.asarray(delta);a=a[:,None] if a.ndim==1 else a
 sums=np.column_stack([np.bincount(inv,weights=a[:,j],minlength=len(counts)) for j in range(a.shape[1])]);rng=np.random.default_rng(seed);vals=np.zeros((reps,a.shape[1]))
 for i in range(reps):
  ix=rng.integers(len(counts),size=len(counts));vals[i]=sums[ix].sum(0)/counts[ix].sum()
 return np.quantile(vals,[.025,.975],axis=0).T.tolist()
