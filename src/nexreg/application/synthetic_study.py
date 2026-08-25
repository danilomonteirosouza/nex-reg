from pathlib import Path
import time
import numpy as np,pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from nexreg.data.loaders import load_dataset
from nexreg.data.splitting import granite_split
from nexreg.models.training import train_model
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle
from nexreg.methods.granite import GraniteRegionalizer
from nexreg.methods.nex_reg import NexRegRegionalizer
from nexreg.protocols.granite.constants import PAPER_ALPHA,SEEDS
from nexreg.infrastructure.progress import progress, format_duration
ROOT=Path(__file__).resolve().parents[3]


def _true_regimes(name, X):
    """Ground-truth explanatory regimes encoded by the synthetic generators."""
    X=np.asarray(X,dtype=float)
    if name=="synthetic_axis":
        return (X[:,0] > 0).astype(int)
    r=X[:,0]**2 + X[:,1]**2
    if name=="synthetic_curved":
        return (r >= 1.2).astype(int)
    if name=="synthetic_disconnected":
        return ((r < 0.7) | (r > 4.0)).astype(int)
    raise ValueError(name)


def _stability_indices(n,seed,fraction=.80):
    size=min(n,max(2,int(round(float(fraction)*n))))
    rng=np.random.default_rng(130363 + int(seed))
    return np.sort(rng.choice(n,size=size,replace=False))


def run_synthetic_controls(validation=False,out=None):
    started=time.perf_counter(); scenarios=["synthetic_axis","synthetic_curved","synthetic_disconnected"]; seeds=[0] if validation else SEEDS; rows=[]
    total=len(scenarios)*len(seeds); done=0
    progress(f"Synthetic controls START | cases={total}", tag="SYNTH")
    for name in scenarios:
      for seed in seeds:
        done+=1; progress(f"[{done}/{total}] {name} | seed={seed} START", tag="SYNTH")
        ds=load_dataset(name); sp=granite_split(len(ds.X),seed); X=ds.X[sp.train_idx]; y=ds.y[sp.train_idx]
        model=train_model(X,y,"gbt",name,seed,tune=False,validation=True)
        bg=X[:min(250,len(X))]; yb=y[:len(bg)]
        anchor=ds.X[sp.test_idx][:min(250,len(sp.test_idx))]
        truth=_true_regimes(name,anchor)
        tensor=ResponseTensor.build(model,bg); oracle=GraniteLossOracle.build(tensor,yb,"PDP_vs_ICE")
        sid=_stability_indices(len(bg),seed); Xs=bg[sid]; ys=yb[sid]
        stability_tensor=ResponseTensor.build(model,Xs); stability_oracle=GraniteLossOracle.build(stability_tensor,ys,"PDP_vs_ICE")
        for depth in [1,2,3]:
          cap=2**depth
          methods=[
              ("GRANITE",GraniteRegionalizer(depth,PAPER_ALPHA,10,40),GraniteRegionalizer(depth,PAPER_ALPHA,10,40)),
              ("NEX-REG",NexRegRegionalizer(PAPER_ALPHA,min_samples_leaf=10,seed=seed),NexRegRegionalizer(PAPER_ALPHA,min_samples_leaf=10,seed=seed)),
          ]
          for method,r,rs in methods:
            f=r.fit(bg,oracle,cap,ds.feature_types)
            rs.fit(Xs,stability_oracle,cap,ds.feature_types)
            pred=r.assign(anchor); pred_stable=rs.assign(anchor)
            recovery=float(adjusted_rand_score(truth,pred))
            recovery_nmi=float(normalized_mutual_info_score(truth,pred))
            stability=float(adjusted_rand_score(pred,pred_stable))
            rows.append({
                "scenario":name,"seed":seed,"depth":depth,"method":method,
                "train_fidelity":f.fidelity,"objective":f.objective,"regions":f.partition.n_regions,
                "synthetic_region_recovery":recovery,
                "synthetic_region_recovery_nmi":recovery_nmi,
                "partition_stability":stability,
                "stability_resample_fraction":0.80,
            })
        progress(f"[{done}/{total}] {name} | seed={seed} DONE", tag="SYNTH")
    df=pd.DataFrame(rows); p=Path(out or ROOT/"outputs/runs/synthetic_controls.csv"); p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False)
    progress(f"Synthetic controls DONE | rows={len(df)} | elapsed={format_duration(time.perf_counter()-started)}", tag="SYNTH"); return df
