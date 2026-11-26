"""Pinned UniTRec title and history encoding for the independent panel."""
from collections import defaultdict
import numpy as np

def normalize_title(t):
    while True:
        old=t
        t=t.strip().strip(".!,;")
        while "  " in t:t=t.replace("  "," ")
        if t==old:return t

def example_tokens(title,tok):
    return tok.encode(normalize_title(title),add_special_tokens=False).ids+[2]

def stop_lookup(tok):
    # Same English source and case handling as the archived author tokenizer.
    from nltk.corpus import stopwords
    words=stopwords.words("english")
    cases=words+[w[0].upper()+w[1:] for w in words]+[w.upper() for w in words]
    def tables(prefix):
        out=defaultdict(list)
        for word in cases:
            seq=tuple(tok.encode(prefix+word,add_special_tokens=False).ids)
            if seq and seq not in out[seq[0]]:
                out[seq[0]].append(seq)
        return out
    return tables(""),tables(" ")

def encode_target(ids,tok,stop):
    n=len(ids)
    if n+1>64:raise ValueError(f"Candidate needs {n+1} decoder tokens under the original author preprocessing.")
    t=[*ids[:-1],*([-100]*(65-n))]
    for i in range(n-1):
        val=t[i]
        if val in (-100,1):continue
        for seq in stop[bool(i)].get(val,[]):
            end=i+len(seq)
            if end>=n-1 or tuple(t[i:end])!=seq or t[end]==-100:continue
            if tok.id_to_token(t[end]).startswith("Ġ"):
                t[i:end]=[-100]*len(seq)
                break
    assert len(t)==64 and any(a not in (-100,1) for a in t)
    return np.array([2,*ids,*([1]*(63-n))],dtype=np.int32), np.int32(n),np.array(t,dtype=np.int64)

def history_inputs(h,tokens):
    ids=np.full(1024,1,dtype=np.int32); seg=np.full(1024,255,dtype=np.uint8)
    mask=np.zeros(1024,dtype=bool); pos=np.zeros(1024,dtype=np.int32)
    ids[0]=0; seg[0]=0; mask[0]=True
    start=1
    for j,k in enumerate(reversed(h),1):
        x=tokens[k][:1024-start]
        end=start+len(x)
        if j>255:raise ValueError("Author segment index too large")
        ids[start:end]=x;seg[start:end]=j;mask[start:end]=True;pos[start:end]=np.arange(len(x))
        start=end
        if end==1024:break
    return ids,seg,mask,pos
