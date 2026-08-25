from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.bins import mplot_bins, cfi_bins

PAIRS=("PDP_vs_ICE","PureRisk_vs_FullRisk","PDP_vs_Mplot","PFI_vs_CFI")

def pointwise_squared_risk(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred=np.asarray(pred); y=np.asarray(y)
    return (pred-y[...,None])**2 if pred.ndim>y.ndim else (pred-y)**2

def marginal_conditional_effects(bins: np.ndarray, R: np.ndarray):
    marginal=R.mean(1)
    conditional=np.zeros(len(bins),dtype=float)
    for b in np.unique(bins):
        inside=np.where(bins==b)[0]
        conditional[inside]=R[np.ix_(inside,inside)].mean(1)
    return marginal,conditional

def pure_full_risk_effects(R: np.ndarray, preds: np.ndarray, y: np.ndarray):
    n=len(preds)
    pure=-((R.mean(1)-y)**2 - (preds.mean()*np.ones(n)-y)**2)
    full=-((preds-y)**2 - (R.mean(0)-y)**2)
    return pure,full

def marginal_conditional_full_risk(bins: np.ndarray,R:np.ndarray,y:np.ndarray):
    marginal=float(np.mean((R.mean(0)-y)**2))
    conditional=0.0; n=len(y)
    for b in np.unique(bins):
        inside=np.where(bins==b)[0]; ratio=len(inside)/n
        subset=R[np.ix_(inside,inside)].mean(0)
        conditional += ratio*float(np.mean((subset-y[inside])**2))
    return marginal,conditional

@dataclass
class GraniteLossOracle:
    tensor: ResponseTensor
    y: np.ndarray
    pair: str
    categorical_indices: tuple[int,...]=()
    bins: list[np.ndarray] | None=None

    @classmethod
    def build(cls,tensor:ResponseTensor,y:np.ndarray,pair:str,categorical_indices=(),cache_h:bool=True):
        if pair not in PAIRS: raise ValueError(pair)
        bins=None
        if pair=="PDP_vs_Mplot": bins=mplot_bins(tensor.X,categorical_indices,5)
        if pair=="PFI_vs_CFI": bins=cfi_bins(tensor.X,categorical_indices,5)
        obj=cls(tensor,np.asarray(y,dtype=float),pair,tuple(categorical_indices),bins)
        obj._H_cache=[R-tensor.base[None,:] for R in tensor.R] if pair=="PDP_vs_ICE" and cache_h else None
        return obj

    @property
    def n(self): return self.tensor.n
    @property
    def d(self): return self.tensor.d

    def loss(self, indices: np.ndarray) -> float:
        idx=np.asarray(indices,dtype=int); m=len(idx)
        if m==0:return float("inf")
        if self.pair=="PDP_vs_ICE":
            total=0.0
            for j in range(self.d):
                H=(self._H_cache[j] if self._H_cache is not None else self.tensor.R[j]-self.tensor.base[None,:])[np.ix_(idx,idx)]
                total += np.sum((H.mean(0)+H.mean(1))**2)
            return float(total/self.d)
        if self.pair=="PureRisk_vs_FullRisk":
            pred=self.tensor.base[idx]; y=self.y[idx]; total=0.0
            for j in range(self.d):
                R=self.tensor.R[j][np.ix_(idx,idx)]
                pure,full=pure_full_risk_effects(R,pred,y)
                total += np.sum((full-pure)**2)
            return float(total/self.d)
        if self.pair=="PDP_vs_Mplot":
            total=0.0
            for j in range(self.d):
                R=self.tensor.R[j][np.ix_(idx,idx)]
                b=self.bins[j][idx]
                marginal,conditional=marginal_conditional_effects(b,R)
                total += np.sum((marginal-conditional)**2)
            return float(total)
        if self.pair=="PFI_vs_CFI":
            total=0.0; y=self.y[idx]
            for j in range(self.d):
                R=self.tensor.R[j][np.ix_(idx,idx)]; b=self.bins[j][idx]
                marginal,conditional=marginal_conditional_full_risk(b,R,y)
                total += (marginal-conditional)**2 * m
            return float(total)
        raise AssertionError

    def binary_split_losses(self, indices: np.ndarray, values: np.ndarray, thresholds: np.ndarray):
        """Exact left/right losses for many thresholds; optimized for PDP_vs_ICE.

        Returns list of (threshold, left_idx, right_idx, left_loss, right_loss).
        Other pairs fall back to loss() calls.
        """
        idx=np.asarray(indices,dtype=int); values=np.asarray(values,dtype=float); thresholds=np.asarray(thresholds,dtype=float)
        out=[]
        if self.pair!="PDP_vs_ICE":
            for t in thresholds:
                mask=values<=t; li=idx[mask]; ri=idx[~mask]
                if len(li) and len(ri): out.append((float(t),li,ri,self.loss(li),self.loss(ri)))
            return out
        m=len(idx); order=np.argsort(values); sv=values[order]
        ks=[int(np.searchsorted(sv,t,side="right")) for t in thresholds]
        valid=[(float(t),k) for t,k in zip(thresholds,ks) if 0<k<m]
        if not valid:return []
        ll=np.zeros(len(valid)); rr=np.zeros(len(valid))
        for Hfull in self._H_cache:
            H=Hfull[np.ix_(idx,idx)]; S=H+H.T
            SO=S[:,order]; C=np.cumsum(SO,axis=1); total=C[:,-1]
            for q,(_,k) in enumerate(valid):
                p=C[:,k-1]; left_local=order[:k]; right_local=order[k:]
                ll[q]+=float(np.sum((p[left_local]/k)**2))
                pr=total-p; rr[q]+=float(np.sum((pr[right_local]/(m-k))**2))
        ll/=self.d; rr/=self.d
        for q,(t,k) in enumerate(valid):
            mask=values<=t; out.append((t,idx[mask],idx[~mask],float(ll[q]),float(rr[q])))
        return out

    def pointwise_signature(self) -> np.ndarray:
        """Proposal-only signature. Exact loss() always decides accepted regions."""
        n,d=self.n,self.d; S=np.zeros((n,d),dtype=float); allidx=np.arange(n)
        if self.pair=="PDP_vs_ICE":
            for j in range(d):
                H=self._H_cache[j] if self._H_cache is not None else self.tensor.R[j]-self.tensor.base[None,:]; S[:,j]=H.mean(0)+H.mean(1)
        elif self.pair=="PureRisk_vs_FullRisk":
            for j in range(d):
                pure,full=pure_full_risk_effects(self.tensor.R[j],self.tensor.base,self.y); S[:,j]=full-pure
        elif self.pair=="PDP_vs_Mplot":
            for j in range(d):
                a,b=marginal_conditional_effects(self.bins[j],self.tensor.R[j]); S[:,j]=a-b
        else:
            # local proxy to the regional risk gap; not used for final energy
            for j in range(d):
                R=self.tensor.R[j]; bins=self.bins[j]
                marginal=(R.mean(0)-self.y)**2
                cond=np.zeros(n)
                for b in np.unique(bins):
                    inside=np.where(bins==b)[0]
                    pred=R[np.ix_(inside,inside)].mean(0)
                    cond[inside]=(pred-self.y[inside])**2
                S[:,j]=marginal-cond
        return S

    def normalized_partition_fidelity(self, labels: np.ndarray) -> float:
        labels=np.asarray(labels); init=self.loss(np.arange(self.n))/self.n
        if init<=1e-15:return 0.0
        total=0.0
        for r in np.unique(labels):
            idx=np.where(labels==r)[0]
            total += self.loss(idx)/(init*self.n)
        return float(total)
