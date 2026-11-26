"""Canonical impression-level evaluation and paired user-cluster inference."""
from datetime import datetime
import numpy as np
from scipy.special import log_softmax
MET=("AUC","MRR","nDCG@5","nDCG@10")

def raw(line):
    i,u,t,h,c=line.rstrip("\r\n").split("\t")
    pairs=[v.rsplit("-",1) for v in c.split()]
    t=datetime.strptime(t,"%m/%d/%Y %I:%M:%S %p")
    return int(i),u,int((t-datetime(2019,11,1)).total_seconds()),h.split(),pairs

def z(x, mask):
    n=mask.sum(1)[:,None]
    mu=np.where(mask,x,0).sum(1)[:,None]/n
    d=np.where(mask,x-mu,0)
    return (d/np.sqrt(np.maximum((d*d).sum(1)[:,None]/n,1e-12))).astype(np.float32)

def ranked(x,mask):
    order=np.argsort(-np.where(mask,x,-np.inf),axis=1,kind="stable")
    r=np.argsort(order,axis=1)+1
    return r

def metrics(y,r,mask):
    r=r.astype(np.int64,copy=False)
    n=mask.sum(1); p=y.sum(1)
    rank_sum=np.where(y,r,0).sum(1)
    auc=(p*n-rank_sum-p*(p-1)/2)/(p*(n-p))
    rr=np.where(y,1/r,0).sum(1)/p
    dc=1/np.log2(r+1)
    norm=np.r_[0,np.cumsum(1/np.log2(np.arange(2,12)))]
    return np.column_stack((auc,rr,*[np.where(y&(r<=k),dc,0).sum(1)/norm[np.minimum(k,p)] for k in [5,10]]))

def blocks(data):
    lens=np.diff(data["offset"])
    for lo in range(0,len(lens),256):
        ix=np.arange(lo,min(lo+256,len(lens)))
        mask=np.arange(lens[ix].max())[None,:]<lens[ix,None]
        ii=np.where(mask,data["offset"][ix,None]+np.arange(mask.shape[1])[None,:],0)
        yield ix,mask,ii

def paired_stats(deltas,users,draws=10000,seed=740432):
    rng=np.random.default_rng(seed)
    _,ix=np.unique(users,return_inverse=True)
    n=np.bincount(ix)
    s=np.stack([np.bincount(ix,weights=v,minlength=len(n)) for v in deltas.T],axis=1)
    observed=s.sum(0)
    B=np.empty((draws,4))
    exceeded=np.zeros(4,dtype=int)
    for j in range(0,draws,32):
        chunk=min(32,draws-j)
        u=rng.integers(len(n),size=(chunk,len(n)))
        W=np.asarray([np.bincount(row,minlength=len(n)) for row in u],dtype=float)
        B[j:j+chunk]=(W@s)/(W@n)[:,None]
        sig=rng.integers(2,size=(chunk,len(n)),dtype=np.int8).astype(float)*2-1
        R=sig@s
        exceeded+=np.sum(abs(R)>=np.maximum(0,abs(observed)-1e-10),axis=0)
    p=(exceeded+1)/(draws+1)
    indices=np.array(sorted(range(3),key=lambda j:p[j]))
    corrected=p.copy()
    corrected[indices]=np.minimum(1,np.maximum.accumulate(p[indices]*np.arange(3,0,-1)))
    ci=np.quantile(B,[.025,.975],axis=0)
    return [dict(metric=m,delta_pp=float(observed[j]/n.sum()),ci95_low_pp=float(ci[0,j]),ci95_high_pp=float(ci[1,j]),
                p_value=float(p[j]),adjusted_p=float(corrected[j]),paired_effect_sd_units=float(np.mean(deltas[:,j])/max(np.std(deltas[:,j],ddof=1),np.finfo(float).eps)),
                users=len(n),bootstrap_draws=draws) for j,m in enumerate(MET)]
