from __future__ import annotations
import numpy as np
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle


def regional_test_loss(model,X:np.ndarray,y:np.ndarray,labels:np.ndarray,pair:str,categorical_indices=(),rng_state=None):
    X=np.asarray(X); y=np.asarray(y); labels=np.asarray(labels); N=len(X); total=0.0
    if rng_state is not None: np.random.set_state(rng_state)
    for r in sorted(np.unique(labels).tolist()):
        idx=np.where(labels==r)[0]
        if len(idx)==0:continue
        tensor=ResponseTensor.build(model,X[idx])
        oracle=GraniteLossOracle.build(tensor,y[idx],pair,categorical_indices,cache_h=False)
        # Official benchmark: weights[r] * loss(region)/N_total.
        total += (len(idx)/N) * (oracle.loss(np.arange(len(idx)))/N)
    return float(total)

def remaining_disagreement(model,X,y,labels,pair,categorical_indices=(),rng_state=None):
    if rng_state is not None: np.random.set_state(rng_state)
    baseline_labels=np.zeros(len(X),dtype=int)
    baseline=regional_test_loss(model,X,y,baseline_labels,pair,categorical_indices,rng_state)
    current=regional_test_loss(model,X,y,labels,pair,categorical_indices,rng_state)
    if baseline<=1e-15:return 0.0 if current<=1e-15 else float("inf")
    return 100.0*current/baseline
