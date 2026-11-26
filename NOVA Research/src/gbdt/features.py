import time
import numpy as np

class Features:
    def __init__(self,d,n,inc=None):
        start=time.perf_counter()
        self.pack=d; self.n=n
        self.history={}
        pieces=[]; labels=[]; day_rows=[]
        vw=np.zeros(n,dtype=np.int64); clk=vw.copy()
        pv=vw.copy();pc=vw.copy()
        self.inc=inc
        for day in range(9,14):
            take=np.flatnonzero((d["day"]==day) & (True if inc is None else inc))
            lengths=np.diff(d["offset"])
            selected=np.zeros(len(d["ids"]),bool);selected[take]=True
            rows=np.flatnonzero(np.repeat(selected,lengths))
            j=d["article"][rows]; y=d["y"][rows]
            if vw.sum()>0:
                pieces.append(self.arr(d,rows,vw,clk,pv,pc))
                labels.append(y)
                day_rows.append(np.full(len(rows),day,dtype=np.uint8))
            old_v=vw.sum()
            pv=np.bincount(j,minlength=n); pc=np.bincount(j[y==1],minlength=n)
            vw+=pv; clk+=pc
            self.history[day]=(vw.copy(),clk.copy(),pv,pc,len(take),int(old_v),len(rows))
        self.x=np.concatenate(pieces); self.y=np.concatenate(labels); self.days=np.concatenate(day_rows)
        self.seconds=time.perf_counter()-start
    @staticmethod
    def arr(d,j,v,c,pv,pc):
        ids=d["article"][j]
        ctr=(c[ids]+20*c.sum()/v.sum())/(v[ids]+20)
        rec=(pc[ids]+20*pc.sum()/max(1,pv.sum()))/(pv[ids]+20)
        return np.column_stack((ctr,d["coarse"][j],d["fine"][j],v[ids],rec))
    def test(self,d,cut):
        v,c,pv,pc,*_=self.history[cut]
        return self.arr(d,slice(None),v,c,pv,pc)
