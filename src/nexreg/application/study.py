from __future__ import annotations
from pathlib import Path
import json, os, subprocess, sys, time
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from nexreg.data.loaders import load_dataset
from nexreg.data.splitting import granite_split, granite_subsample_indices
from nexreg.models.training import train_model
from nexreg.models.registry import save_model,load_model,model_fingerprint,file_fingerprint
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle
from nexreg.methods.granite import GraniteRegionalizer
from nexreg.methods.nex_reg import NexRegRegionalizer
from nexreg.evaluation.evaluator import remaining_disagreement,regional_test_loss
from nexreg.audit.checks import fairness_audit,write_json
from nexreg.protocols.granite.constants import *
from nexreg.infrastructure.progress import progress, heartbeat, format_duration

ROOT=Path(__file__).resolve().parents[3]

def _rss_mb():
    """Return process peak resident memory in MiB.

    Windows uses ``GetProcessMemoryInfo`` with explicit 64-bit-safe signatures.
    If the native query is unavailable, psutil supplies a finite observed-RSS
    fallback. POSIX keeps the native ``ru_maxrss`` path and uses the same
    fallback if required.
    """
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            process = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize / (1024 * 1024))
        except Exception:
            pass
    else:
        try:
            import resource
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            value = float(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024)
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass

    try:
        import psutil
        value = float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
        return value if np.isfinite(value) and value > 0 else float("nan")
    except Exception:
        return float("nan")

def _background(X,y,size,seed):
    idx=granite_subsample_indices(len(X),size,seed)
    state=np.random.get_state()
    return X[idx],y[idx],idx,state

def _stability_subset(X, y, seed, fraction=0.80):
    """Deterministic no-replacement resample used only for partition stability."""
    n=len(X); size=max(2, int(round(float(fraction)*n)))
    size=min(n,size)
    rng=np.random.default_rng(104729 + int(seed))
    idx=np.sort(rng.choice(n,size=size,replace=False))
    return X[idx],y[idx],idx

def run_bike_combo(model_name:str,seed:int,pair:str,alpha:float=PAPER_ALPHA,tune:bool=True,
                   validation:bool=False,train_bg_size:int|None=None,test_bg_size:int|None=None,
                   out_file:str|Path|None=None,method_filter:str="both"):
    worker_label=f"{model_name.upper()} | seed={seed} | {pair}"
    worker_started=time.perf_counter()
    progress(f"START {worker_label}", tag="WORKER")
    progress("loading Bike Sharing and reproducing split", tag="WORKER")
    ds=load_dataset("bike"); split=granite_split(len(ds.X),seed)
    Xtr,ytr=ds.X[split.train_idx],ds.y[split.train_idx]; Xte,yte=ds.X[split.test_idx],ds.y[split.test_idx]
    model_path=ROOT/f"outputs/models/bike_{model_name}_seed{seed}.joblib"
    if model_path.exists() and not validation:
        progress(f"model cache HIT: {model_path.name}", tag="WORKER")
        model=load_model(model_path)
    else:
        if tune and not validation:
            progress(f"model tuning START ({model_name.upper()}, seed={seed})", tag="WORKER")
            hb_label=f"model tuning {model_name.upper()} seed={seed}"
        else:
            progress(f"model fit START ({model_name.upper()}, seed={seed})", tag="WORKER")
            hb_label=f"model fit {model_name.upper()} seed={seed}"
        model_started=time.perf_counter()
        with heartbeat(hb_label, every_seconds=60, tag="WORKER"):
            model=train_model(Xtr,ytr,model_name,"bike",seed,tune=tune,validation=validation,n_jobs=8)
        progress(f"model ready | elapsed {format_duration(time.perf_counter()-model_started)}", tag="WORKER")
        if not validation:
            save_model(model,model_path)
            progress(f"model cached: {model_path.name}", tag="WORKER")
    mh=file_fingerprint(model_path) if model_path.exists() and not validation else model_fingerprint(model)
    default_tr,default_te=BACKGROUND_SIZES[model_name]
    trsz=train_bg_size or (min(160,len(Xtr)) if validation else default_tr)
    tesz=test_bg_size or (min(240,len(Xte)) if validation else default_te)
    Xb,yb,bg_tr_idx,train_rng=_background(Xtr,ytr,trsz,seed)
    Xt,yt,bg_te_idx,test_rng=_background(Xte,yte,tesz,seed)
    progress(f"backgrounds ready | train={len(Xb)} | test={len(Xt)}", tag="WORKER")
    np.random.set_state(train_rng)
    tensor_started=time.perf_counter()
    progress("shared response tensor + disagreement oracle START", tag="WORKER")
    with heartbeat("response tensor / disagreement oracle", every_seconds=45, tag="WORKER"):
        tensor=ResponseTensor.build(model,Xb); oracle=GraniteLossOracle.build(tensor,yb,pair,ds.categorical_for_conditioning)
    progress(f"shared evidence ready | elapsed {format_duration(time.perf_counter()-tensor_started)}", tag="WORKER")
    evidence_hash=tensor.hash()
    # Baseline held-out loss is common to all methods/depths for this model/seed/pair.
    baseline_started=time.perf_counter()
    progress("held-out Depth 0 baseline START", tag="WORKER")
    with heartbeat("held-out baseline", every_seconds=45, tag="WORKER"):
        baseline_test = regional_test_loss(model,Xt,yt,np.zeros(len(Xt),dtype=int),pair,ds.categorical_for_conditioning,test_rng)
    progress(f"held-out baseline ready | elapsed {format_duration(time.perf_counter()-baseline_started)}", tag="WORKER")
    # Partition stability: re-fit each regionalizer on the same deterministic
    # 80% resample and compare its held-out assignments with the full-data fit.
    Xs,ys,stability_idx=_stability_subset(Xb,yb,seed)
    np.random.seed(104729 + int(seed))
    stability_tensor=ResponseTensor.build(model,Xs)
    stability_oracle=GraniteLossOracle.build(stability_tensor,ys,pair,ds.categorical_for_conditioning)
    rows=[]
    for depth in DEPTHS:
        cap=2**depth
        progress(f"depth {depth}/{max(DEPTHS)} | capacity={cap} | START", tag="WORKER")
        methods=[]
        if depth==0:
            gfit_labels=np.zeros(len(Xb),int); nfit_labels=np.zeros(len(Xb),int)
            zero=lambda X:np.zeros(len(X),int)
            methods=[("GRANITE",gfit_labels,zero,zero,1,0.0,{}),
                     ("NEX-REG",nfit_labels,zero,zero,1,0.0,{"mode":"null"})]
            if method_filter!="both": methods=[x for x in methods if x[0]==method_filter]
        else:
            methods=[]
            if method_filter in ("both","GRANITE"):
                t=time.perf_counter(); g=GraniteRegionalizer(depth,alpha,MIN_SAMPLES_LEAF,B); gf=g.fit(Xb,oracle,cap,ds.feature_types); gt=time.perf_counter()-t
                gs=GraniteRegionalizer(depth,alpha,MIN_SAMPLES_LEAF,B); gs.fit(Xs,stability_oracle,cap,ds.feature_types)
                methods.append(("GRANITE",gf.partition.labels,g.assign,gs.assign,gf.partition.n_regions,gt,gf.diagnostics))
            if method_filter in ("both","NEX-REG"):
                t=time.perf_counter(); n=NexRegRegionalizer(lambda_boundary=alpha,min_samples_leaf=MIN_SAMPLES_LEAF,seed=seed); nf=n.fit(Xb,oracle,cap,ds.feature_types); nt=time.perf_counter()-t
                ns=NexRegRegionalizer(lambda_boundary=alpha,min_samples_leaf=MIN_SAMPLES_LEAF,seed=seed); ns.fit(Xs,stability_oracle,cap,ds.feature_types)
                methods.append(("NEX-REG",nf.partition.labels,n.assign,ns.assign,nf.partition.n_regions,nt,{**nf.diagnostics,**nf.partition.metadata}))
        for method,train_labels,assigner,stability_assigner,k,fit_s,diag in methods:
            labels_test=assigner(Xt)
            stability_labels=stability_assigner(Xt)
            partition_stability=float(adjusted_rand_score(labels_test,stability_labels))
            ev0=time.perf_counter()
            if depth==0:
                current=baseline_test
            else:
                current=regional_test_loss(model,Xt,yt,labels_test,pair,ds.categorical_for_conditioning,test_rng)
            rem=100.0*current/max(baseline_test,1e-15); evs=time.perf_counter()-ev0
            audit=fairness_audit(split.train_idx,split.test_idx,split.train_idx,split.test_idx,mh,mh,evidence_hash,evidence_hash,cap,cap)
            rows.append({"dataset":"bike","model":model_name,"seed":seed,"pair":pair,"depth":depth,"capacity":cap,"method":method,
                         "realized_regions":int(k),"remaining_disagreement":float(rem),"fit_runtime_s":fit_s,"eval_runtime_s":evs,
                         "peak_rss_mb":_rss_mb(),"partition_stability":partition_stability,"stability_resample_fraction":0.80,
                         "alpha":alpha,"train_background":len(Xb),"test_background":len(Xt),
                         "model_hash":mh,"evidence_hash":evidence_hash,"fairness_pass":audit["pass"],"diagnostics":json.dumps(diag,default=str)})
            progress(f"depth {depth} | {method} | regions={int(k)} | remaining={rem:.2f}% | stability={partition_stability:.3f} | fit={fit_s:.1f}s | eval={evs:.1f}s", tag="WORKER")
    df=pd.DataFrame(rows)
    if out_file:
        p=Path(out_file); p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False)
        progress(f"result saved: {p.name}", tag="WORKER")
    progress(f"DONE {worker_label} | elapsed {format_duration(time.perf_counter()-worker_started)}", tag="WORKER")
    return df

def run_bike_benchmark(method_filter:str="both",alpha:float=PAPER_ALPHA,tune:bool=True,validation:bool=False,
                       models=None,seeds=None,pairs=None,out_dir=None,isolate:bool=True):
    models=models or MODELS; seeds=seeds or SEEDS; pairs=pairs or PAIRS
    out_dir=Path(out_dir or ROOT/"outputs/runs/table5"); out_dir.mkdir(parents=True,exist_ok=True)
    files=[]
    total=len(models)*len(seeds)*len(pairs)
    completed=0
    benchmark_started=time.perf_counter()
    progress(f"Bike/Table-5 benchmark START | combinations={total} | methods={method_filter}", tag="TABLE5")
    if isolate and not validation:
        for m in models:
            for s in seeds:
                for p in pairs:
                    completed+=1
                    f=out_dir/f"bike_{m}_seed{s}_{p}.csv"; files.append(f)
                    combo_started=time.perf_counter()
                    progress(f"[{completed:02d}/{total:02d}] START {m.upper()} | seed={s} | {p}", tag="TABLE5")
                    cmd=[sys.executable,"-m","nexreg.interfaces.cli","worker","--model",m,"--seed",str(s),"--pair",p,"--alpha",str(alpha),"--method",method_filter,"--out",str(f)]
                    subprocess.run(cmd,cwd=ROOT,check=True)
                    combo_elapsed=time.perf_counter()-combo_started
                    elapsed=time.perf_counter()-benchmark_started
                    rate=elapsed/completed
                    eta=rate*(total-completed)
                    pct=100.0*completed/total
                    progress(f"[{completed:02d}/{total:02d}] DONE {m.upper()} | seed={s} | {p} | {pct:5.1f}% | combo={format_duration(combo_elapsed)} | elapsed={format_duration(elapsed)} | ETA~{format_duration(eta)}", tag="TABLE5")
        df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    else:
        frames=[]
        for m in models:
            for s in seeds:
                for p in pairs:
                    frames.append(run_bike_combo(m,s,p,alpha,tune,validation,out_file=out_dir/f"bike_{m}_seed{s}_{p}.csv",method_filter=method_filter))
        df=pd.concat(frames,ignore_index=True)
    if method_filter!="both": df=df[df.method==method_filter]
    df.to_csv(out_dir/"combined.csv",index=False)
    progress(f"Bike/Table-5 benchmark DONE | rows={len(df)} | elapsed={format_duration(time.perf_counter()-benchmark_started)} | combined.csv saved", tag="TABLE5")
    return df
