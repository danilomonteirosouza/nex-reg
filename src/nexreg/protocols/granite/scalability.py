from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle
from nexreg.methods.granite import GraniteRegionalizer
from nexreg.methods.nex_reg import NexRegRegionalizer
from nexreg.protocols.granite.constants import PAPER_ALPHA,SEEDS
from nexreg.infrastructure.progress import progress, format_duration

ROOT=Path(__file__).resolve().parents[4]
def run_scalability(validation=False,out=None):
    started=time.perf_counter(); Ns=[100,200] if validation else list(range(100,1001,100)); Ds=[5,10] if validation else [5,10,15,20,25,30]; depths=[1] if validation else [1,2,3]; seeds=[0] if validation else SEEDS
    rows=[]; total=len(seeds)*len(Ns)*len(Ds)*len(depths)*2; done=0; next_pct=10
    progress(f"Scalability START | fits={total}", tag="SCALE")
    for seed in seeds:
      progress(f"seed={seed} START", tag="SCALE")
      rng=np.random.default_rng(seed)
      for n in Ns:
       for d in Ds:
        X=rng.normal(size=(n,d)); y=X[:,0]*X[:,1]+np.where(X[:,2]>0,2*X[:,3],-2*X[:,3])+rng.normal(scale=.1,size=n)
        model=HistGradientBoostingRegressor(max_iter=20,random_state=seed).fit(X,y); tensor=ResponseTensor.build(model,X); oracle=GraniteLossOracle.build(tensor,y,"PDP_vs_ICE")
        for depth in depths:
          cap=2**depth
          for method,obj in [("GRANITE",GraniteRegionalizer(depth,PAPER_ALPHA,max(5,min(20,n//10)),40)),("NEX-REG",NexRegRegionalizer(PAPER_ALPHA,min_samples_leaf=max(5,min(20,n//10)),seed=seed))]:
            t=time.perf_counter(); fit=obj.fit(X,oracle,cap,tuple("num" for _ in range(d))); elapsed=time.perf_counter()-t
            rows.append({"seed":seed,"n":n,"d":d,"depth":depth,"method":method,"runtime_s":elapsed,"regions":fit.partition.n_regions})
            done+=1
            pct=int(100*done/max(total,1))
            if pct>=next_pct:
                progress(f"{done}/{total} fits | {pct}% | elapsed={format_duration(time.perf_counter()-started)}", tag="SCALE")
                next_pct+=10
    df=pd.DataFrame(rows); p=Path(out or ROOT/"outputs/runs/scalability.csv"); p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False)
    progress(f"Scalability DONE | rows={len(df)} | elapsed={format_duration(time.perf_counter()-started)}", tag="SCALE"); return df
