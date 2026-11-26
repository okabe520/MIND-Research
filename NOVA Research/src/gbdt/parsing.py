from datetime import datetime
import numpy as np

def raw(line):
    i,u,t,h,cs=line.rstrip("\r\n").split("\t")
    clock=datetime.strptime(t,"%m/%d/%Y %I:%M:%S %p")
    pairs=[x.rsplit("-",1) for x in cs.split()]
    return int(i),u,clock,h.split(),pairs

def z32(v):
    mu=v.sum(dtype=np.float32)/np.float64(len(v))
    d=np.asarray(v-mu,dtype=np.float32)
    den=np.sqrt(max(float(np.sum(d*d,dtype=np.float32))/len(v),1e-12))
    return np.asarray(d/den,dtype=np.float32)
