from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

@dataclass
class Field:
    name: str
    kind: str
    params: dict
    values_train: np.ndarray
    roughness: float=0.0

    def transform(self, X: np.ndarray) -> np.ndarray:
        X=np.asarray(X,dtype=float)
        mu=np.asarray(self.params.get("mu",0.0)); scale=np.asarray(self.params.get("scale",1.0))
        Z=(X-mu)/scale
        if self.kind=="raw": return Z[:,self.params["i"]]
        if self.kind=="square": return Z[:,self.params["i"]]**2
        if self.kind=="product": return Z[:,self.params["i"]]*Z[:,self.params["j"]]
        if self.kind=="sum": return Z[:,self.params["i"]]+Z[:,self.params["j"]]
        if self.kind=="diff": return Z[:,self.params["i"]]-Z[:,self.params["j"]]
        if self.kind=="radial": return Z[:,self.params["i"]]**2+Z[:,self.params["j"]]**2
        if self.kind=="rbf":
            centers=np.asarray(self.params["centers"]); gamma=float(self.params["gamma"]); coef=np.asarray(self.params["coef"])
            return rbf_kernel(Z,centers,gamma=gamma)@coef
        raise ValueError(self.kind)

def _standardize(X):
    mu=X.mean(0); scale=X.std(0); scale=np.where(scale<1e-12,1.0,scale); return (X-mu)/scale,mu,scale

def _farthest_centers(Z:np.ndarray,m:int,seed:int=0):
    n=len(Z); m=min(m,n); rng=np.random.default_rng(seed); first=int(rng.integers(n)); ids=[first]
    dist=((Z-Z[first])**2).sum(1)
    for _ in range(1,m):
        nxt=int(np.argmax(dist)); ids.append(nxt); dist=np.minimum(dist,((Z-Z[nxt])**2).sum(1))
    return Z[ids]

def build_field_bank(X:np.ndarray,signature:np.ndarray,max_kernel_centers:int=32,seed:int=0):
    X=np.asarray(X,dtype=float); Z,mu,scale=_standardize(X); n,d=Z.shape; fields=[]
    base={"mu":mu,"scale":scale}
    for i in range(d):
        fields.append(Field(f"x{i}","raw",{**base,"i":i},Z[:,i],1.0))
        fields.append(Field(f"x{i}^2","square",{**base,"i":i},Z[:,i]**2,2.0))
    for i in range(d):
        for j in range(i+1,d):
            fields.append(Field(f"x{i}*x{j}","product",{**base,"i":i,"j":j},Z[:,i]*Z[:,j],2.0))
            fields.append(Field(f"x{i}+x{j}","sum",{**base,"i":i,"j":j},Z[:,i]+Z[:,j],1.4))
            fields.append(Field(f"x{i}-x{j}","diff",{**base,"i":i,"j":j},Z[:,i]-Z[:,j],1.4))
            fields.append(Field(f"r2({i},{j})","radial",{**base,"i":i,"j":j},Z[:,i]**2+Z[:,j]**2,2.5))
    # Disagreement-aware RKHS field: proposal only; exact loss chooses final partition.
    target=np.linalg.norm(np.asarray(signature,dtype=float),axis=1)
    target=(target-target.mean())/(target.std()+1e-12)
    centers=_farthest_centers(Z,max_kernel_centers,seed)
    if len(centers)>1:
        sample=centers[:min(16,len(centers))]
        D=np.sqrt(np.maximum(0,((sample[:,None,:]-sample[None,:,:])**2).sum(2)))
        med=np.median(D[D>0]) if np.any(D>0) else 1.0
    else: med=1.0
    gamma=1.0/(2*max(med,1e-6)**2)
    K=rbf_kernel(Z,centers,gamma=gamma); Kcc=rbf_kernel(centers,centers,gamma=gamma)
    reg=1e-3
    coef=np.linalg.solve(K.T@K+reg*Kcc+1e-8*np.eye(len(centers)),K.T@target)
    vals=K@coef; rough=float(coef@Kcc@coef)
    fields.append(Field("rbf_disagreement","rbf",{**base,"centers":centers,"gamma":gamma,"coef":coef},vals,rough))
    return fields
