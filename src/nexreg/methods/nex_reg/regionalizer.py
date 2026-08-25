from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from nexreg.domain.core import FitResult,Partition
from .fields import Field,build_field_bank

@dataclass
class Solution:
    mode:str
    fields:list[Field]
    thresholds:list
    phase_map:dict
    labels:np.ndarray
    objective:float
    fidelity:float
    boundary:float

class NexRegRegionalizer:
    """Variational regionalizer for explanation disagreement.

    This is a finite-sample Mumford-Shah/Potts-inspired relaxation:
      exact regional disagreement fidelity + lambda * empirical boundary complexity.
    Fields are nonlinear implicit functions; multi-phase solutions combine binary level sets.
    """
    def __init__(self,lambda_boundary:float=.01,roughness_weight:float=.001,min_samples_leaf:int=20,
                 n_proxy_fields:int=12,n_quantiles:int=9,max_kernel_centers:int=32,seed:int=0):
        self.lambda_boundary=lambda_boundary; self.roughness_weight=roughness_weight
        self.min_samples_leaf=min_samples_leaf; self.n_proxy_fields=n_proxy_fields; self.n_quantiles=n_quantiles
        self.max_kernel_centers=max_kernel_centers; self.seed=seed; self.solution_:Solution|None=None

    def _proxy_score(self,v,S):
        # best binary split using within-region signature SSE; only for screening
        order=np.argsort(v); vv=v[order]; SS=S[order]
        candidates=np.unique(np.quantile(v,np.linspace(.1,.9,self.n_quantiles)))
        best=np.inf
        for t in candidates:
            mask=vv<=t; a=SS[mask]; b=SS[~mask]
            if len(a)<self.min_samples_leaf or len(b)<self.min_samples_leaf:continue
            s=((a-a.mean(0))**2).sum()+((b-b.mean(0))**2).sum(); best=min(best,float(s))
        return best

    def _boundary(self,labels,fields,max_regions):
        k=len(np.unique(labels)); phase=(k-1)/max(1,max_regions-1)
        rough=np.mean([np.log1p(max(0,f.roughness)) for f in fields]) if fields else 0.0
        return self.lambda_boundary*(phase+self.roughness_weight*rough)

    def _score(self,oracle,labels,fields,max_regions):
        vals,counts=np.unique(labels,return_counts=True)
        if len(vals)>max_regions or np.any(counts<self.min_samples_leaf): return None
        fidelity=oracle.normalized_partition_fidelity(labels); boundary=self._boundary(labels,fields,max_regions)
        return fidelity+boundary,fidelity,boundary

    @staticmethod
    def _compress(labels):
        _,inv=np.unique(labels,return_inverse=True); return inv.astype(int)

    def _binary_candidates(self,field,oracle,S):
        v=field.values_train
        qs=np.unique(np.quantile(v,np.linspace(.1,.9,self.n_quantiles)))
        # proxy ranks thresholds, exact loss evaluates best few
        ranked=[]
        for t in qs:
            lab=(v>t).astype(int); counts=np.bincount(lab,minlength=2)
            if np.min(counts)<self.min_samples_leaf:continue
            s=0.0
            for r in (0,1):
                a=S[lab==r]; s+=float(((a-a.mean(0))**2).sum())
            ranked.append((s,float(t),lab))
        return sorted(ranked,key=lambda z:z[0])[:3]

    def fit(self,X,loss_oracle,max_regions:int,feature_types=None):
        X=np.asarray(X,dtype=float); n=len(X); max_regions=max(1,int(max_regions)); S=loss_oracle.pointwise_signature()
        fields=build_field_bank(X,S,self.max_kernel_centers,self.seed)
        null=np.zeros(n,dtype=int); sc=self._score(loss_oracle,null,[],max_regions)
        best=Solution("null",[],[],{},null,*sc)
        if max_regions==1: self.solution_=best; return FitResult(Partition(null,1,{"mode":"null"}),best.objective,best.fidelity,best.boundary,{})

        raw=[f for f in fields if f.kind=="raw"]
        proxy=sorted(fields,key=lambda f:self._proxy_score(f.values_train,S))
        short=[]
        seen=set()
        for f in raw+proxy[:self.n_proxy_fields]:
            if f.name not in seen: short.append(f); seen.add(f.name)

        binary_rank=[]
        for f in short:
            for _,t,lab in self._binary_candidates(f,loss_oracle,S):
                score=self._score(loss_oracle,lab,[f],max_regions)
                if score is None:continue
                sol=Solution("single",[f],[t],{},lab,*score)
                binary_rank.append(sol)
                if sol.objective<best.objective:best=sol
        binary_rank=sorted(binary_rank,key=lambda s:s.objective)

        # One implicit field, multiple regions using quantile level sets.
        for f in short[:max(6,self.n_proxy_fields//2)]:
            for k in sorted({min(max_regions,x) for x in (3,4,8) if x<=max_regions}):
                th=np.unique(np.quantile(f.values_train,np.linspace(0,1,k+1)[1:-1]))
                if len(th)!=k-1:continue
                lab=np.digitize(f.values_train,th).astype(int); score=self._score(loss_oracle,lab,[f],max_regions)
                if score:
                    sol=Solution("single_multiregion",[f],list(map(float,th)),{},lab,*score)
                    if sol.objective<best.objective:best=sol

        # Nested multiphase representation: every admissible q is retained when the
        # regional budget grows. This makes the candidate family for K=4 a subset
        # of the family for K=8 instead of replacing q=2 candidates by q=3 only.
        q_max=min(int(math.floor(math.log2(max_regions))),3)
        q_values=[]
        if q_max>=2:
            # Use best distinct-field binary candidates, then small combinations.
            distinct=[]; names=set()
            for s in binary_rank:
                nm=s.fields[0].name
                if nm not in names: distinct.append(s); names.add(nm)
                if len(distinct)>=6:break
            for q in range(2,q_max+1):
                if len(distinct)<q: continue
                q_values.append(q)
                for combo in combinations(distinct,q):
                    codes=np.zeros(n,dtype=int)
                    for bit,s in enumerate(combo): codes |= ((s.fields[0].values_train>s.thresholds[0]).astype(int)<<bit)
                    lab=self._compress(codes); score=self._score(loss_oracle,lab,[s.fields[0] for s in combo],max_regions)
                    if not score:continue
                    phase_map={int(c):int(l) for c,l in zip(codes,lab)}
                    sol=Solution("multiphase",[s.fields[0] for s in combo],[s.thresholds[0] for s in combo],phase_map,lab,*score)
                    if sol.objective<best.objective:best=sol

        self.solution_=best
        part=Partition(best.labels,len(np.unique(best.labels)),{"mode":best.mode,"fields":[f.name for f in best.fields],"thresholds":best.thresholds})
        return FitResult(part,best.objective,best.fidelity,best.boundary,{"mode":best.mode,"candidate_fields":len(fields),"multiphase_q_values":q_values})

    def assign(self,X):
        if self.solution_ is None: raise RuntimeError("fit first")
        X=np.asarray(X,dtype=float); s=self.solution_
        if s.mode=="null": return np.zeros(len(X),dtype=int)
        if s.mode=="single": return (s.fields[0].transform(X)>s.thresholds[0]).astype(int)
        if s.mode=="single_multiregion": return np.digitize(s.fields[0].transform(X),s.thresholds).astype(int)
        if s.mode=="multiphase":
            codes=np.zeros(len(X),dtype=int)
            for bit,(f,t) in enumerate(zip(s.fields,s.thresholds)): codes |= ((f.transform(X)>t).astype(int)<<bit)
            known=np.array(sorted(s.phase_map))
            out=np.empty(len(X),dtype=int)
            for i,c in enumerate(codes):
                if int(c) in s.phase_map: out[i]=s.phase_map[int(c)]
                else:
                    # unseen phase: nearest observed code in Hamming distance
                    k=min(known,key=lambda z:(int(c)^int(z)).bit_count()); out[i]=s.phase_map[int(k)]
            return out
        raise ValueError(s.mode)
