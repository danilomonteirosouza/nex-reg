from __future__ import annotations
import numpy as np
from scipy import stats

def descriptive(x):
    x=np.asarray(x,dtype=float)
    return {"n":int(len(x)),"mean":float(np.mean(x)),"std":float(np.std(x,ddof=1)) if len(x)>1 else 0.0,
            "median":float(np.median(x)),"min":float(np.min(x)),"max":float(np.max(x))}

def paired_analysis(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float); d=a-b
    out={"difference":descriptive(d)}
    spread=float(np.ptp(d)) if len(d) else 0.0
    if len(d)>=3 and spread>1e-12:
        try:
            sh=stats.shapiro(d); out["shapiro"]={"statistic":float(sh.statistic),"pvalue":float(sh.pvalue)}
        except Exception: pass
    if len(d)>=2:
        sd=float(np.std(d,ddof=1))
        if sd>1e-15:
            t=stats.ttest_rel(a,b); out["paired_t"]={"statistic":float(t.statistic),"pvalue":float(t.pvalue)}
        if np.any(np.abs(d)>0):
            try:
                w=stats.wilcoxon(a,b); out["wilcoxon"]={"statistic":float(w.statistic),"pvalue":float(w.pvalue)}
            except ValueError: pass
        out["cohen_dz"]=float(np.mean(d)/sd) if sd>0 else 0.0
    return out

def holm(pvalues):
    p=np.asarray(pvalues,dtype=float); m=len(p); order=np.argsort(p); adj=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        val=(m-rank)*p[idx]; running=max(running,val); adj[idx]=min(1.0,running)
    return adj
