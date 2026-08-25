from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from nexreg.explainers.response_tensor import ResponseTensor

@dataclass
class SobolDisagreementOracle:
    tensor: ResponseTensor
    @property
    def n(self): return self.tensor.n
    def loss(self,idx):
        idx=np.asarray(idx,dtype=int); vals=[]
        for j in range(self.tensor.d):
            H=self.tensor.H(j)[np.ix_(idx,idx)]
            closed=float(np.var(H.mean(1)))
            total=float(np.mean(np.var(H,axis=0)))
            vals.append((closed-total)**2)
        return float(np.sum(vals))
    def pointwise_signature(self):
        return np.column_stack([self.tensor.H(j).mean(1) for j in range(self.tensor.d)])
    def normalized_partition_fidelity(self,labels):
        all_loss=self.loss(np.arange(self.n)); denom=max(all_loss,1e-15)
        return float(sum(self.loss(np.where(labels==r)[0]) for r in np.unique(labels))/denom)

def closed_total_sobol(tensor:ResponseTensor):
    closed=[]; total=[]
    for j in range(tensor.d):
        H=tensor.H(j); closed.append(float(np.var(H.mean(1)))); total.append(float(np.mean(np.var(H,axis=0))))
    return np.asarray(closed),np.asarray(total)
