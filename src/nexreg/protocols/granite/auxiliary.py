from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import adjusted_rand_score
from nexreg.data.loaders import load_dataset
from nexreg.data.splitting import granite_split,granite_subsample_indices
from nexreg.models.training import train_model
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.variance import SobolDisagreementOracle,closed_total_sobol
from nexreg.methods.granite import GraniteRegionalizer
from nexreg.methods.nex_reg import NexRegRegionalizer
from nexreg.protocols.granite.constants import PAPER_ALPHA,SEEDS,DEPTHS
from nexreg.infrastructure.progress import progress, format_duration, heartbeat

ROOT=Path(__file__).resolve().parents[4]

def _group_response(model,X,groups):
    base=np.asarray(model.predict(X),float); mats=[]
    for group in groups:
        R=np.empty((len(X),len(X)))
        # exact unique tuples of grouped feature values
        vals,inv=np.unique(X[:,group],axis=0,return_inverse=True)
        cache=[]
        for v in vals:
            H=X.copy(); H[:,group]=v; cache.append(np.asarray(model.predict(H),float))
        cache=np.asarray(cache); R[:]=cache[inv]; mats.append(R)
    return base,mats

def run_kin8nm_auxiliary(validation=False,out=None):
    started=time.perf_counter(); ds=load_dataset("kin8nm"); rows=[]
    seeds=[0] if validation else SEEDS
    progress(f"Kin8nm START | seeds={len(seeds)}", tag="KIN8NM")
    for pos,seed in enumerate(seeds,1):
        progress(f"[{pos}/{len(seeds)}] seed={seed} START", tag="KIN8NM")
        sp=granite_split(len(ds.X),seed); model=train_model(ds.X[sp.train_idx],ds.y[sp.train_idx],"mlp","kin8nm",seed,tune=not validation,validation=validation)
        idx=granite_subsample_indices(len(sp.train_idx), min(140,len(sp.train_idx)) if validation else 1000, seed)
        X=ds.X[sp.train_idx][idx]; anchor=ds.X[sp.test_idx]
        if validation: anchor=anchor[:min(160,len(anchor))]
        t=ResponseTensor.build(model,X); o=SobolDisagreementOracle(t)
        rng=np.random.default_rng(155921 + int(seed)); ssize=min(len(X),max(2,int(round(.80*len(X)))))
        sid=np.sort(rng.choice(len(X),size=ssize,replace=False)); Xs=X[sid]
        ts=ResponseTensor.build(model,Xs); os=SobolDisagreementOracle(ts)
        for depth in DEPTHS:
            cap=2**depth
            if depth==0:
                zero=lambda Z:np.zeros(len(Z),int)
                parts={"GRANITE":(np.zeros(len(X),int),zero),"NEX-REG":(np.zeros(len(X),int),zero)}
                stable={"GRANITE":zero,"NEX-REG":zero}
            else:
                g=GraniteRegionalizer(depth,PAPER_ALPHA,20,40); gf=g.fit(X,o,cap,ds.feature_types)
                gs=GraniteRegionalizer(depth,PAPER_ALPHA,20,40); gs.fit(Xs,os,cap,ds.feature_types)
                n=NexRegRegionalizer(PAPER_ALPHA,min_samples_leaf=20,seed=seed); nf=n.fit(X,o,cap,ds.feature_types)
                ns=NexRegRegionalizer(PAPER_ALPHA,min_samples_leaf=20,seed=seed); ns.fit(Xs,os,cap,ds.feature_types)
                parts={"GRANITE":(gf.partition.labels,g.assign),"NEX-REG":(nf.partition.labels,n.assign)}
                stable={"GRANITE":gs.assign,"NEX-REG":ns.assign}
            base=o.loss(np.arange(len(X)))
            for method,(labels,assigner) in parts.items():
                loss=sum(o.loss(np.where(labels==r)[0]) for r in np.unique(labels)); rem=100*loss/max(base,1e-15)
                full_anchor=assigner(anchor); stable_anchor=stable[method](anchor)
                stability=float(adjusted_rand_score(full_anchor,stable_anchor))
                rows.append({"dataset":"kin8nm","seed":seed,"depth":depth,"method":method,"remaining_sobol_disagreement":rem,"realized_regions":len(np.unique(labels)),"partition_stability":stability,"stability_resample_fraction":0.80})
        progress(f"[{pos}/{len(seeds)}] seed={seed} DONE", tag="KIN8NM")
    df=pd.DataFrame(rows); p=Path(out or ROOT/"outputs/runs/kin8nm_auxiliary.csv"); p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False)
    progress(f"Kin8nm DONE | rows={len(df)} | elapsed={format_duration(time.perf_counter()-started)}", tag="KIN8NM"); return df

def run_diabetes_auxiliary(validation=False,out=None):
    started=time.perf_counter(); ds=load_dataset("diabetes"); groups=[(0,1),(2,3),(4,5,6,7,8,9)]; names=["Demographics","BodyMetrics","LabMarkers"]; rows=[]
    seeds=[0] if validation else SEEDS
    progress(f"Diabetes START | seeds={len(seeds)}", tag="DIABETES")
    for pos,seed in enumerate(seeds,1):
        progress(f"[{pos}/{len(seeds)}] seed={seed} START", tag="DIABETES")
        sp=granite_split(len(ds.X),seed); model=HistGradientBoostingRegressor(random_state=seed,max_iter=30 if validation else 100).fit(ds.X[sp.train_idx],ds.y[sp.train_idx])
        X=ds.X[sp.test_idx]; base,mats=_group_response(model,X,groups)
        for name,R in zip(names,mats):
            H=R-base[None,:]; closed=float(np.var(H.mean(1))); total=float(np.mean(np.var(H,axis=0)))
            rows.append({"dataset":"diabetes","seed":seed,"group":name,"closed_sobol":closed,"total_sobol":total,"disagreement":abs(total-closed)})
        progress(f"[{pos}/{len(seeds)}] seed={seed} DONE", tag="DIABETES")
    df=pd.DataFrame(rows); p=Path(out or ROOT/"outputs/runs/diabetes_auxiliary.csv"); p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False)
    progress(f"Diabetes DONE | rows={len(df)} | elapsed={format_duration(time.perf_counter()-started)}", tag="DIABETES"); return df
