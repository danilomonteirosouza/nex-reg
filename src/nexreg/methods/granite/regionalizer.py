from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from nexreg.domain.core import FitResult,Partition

@dataclass
class Node:
    indices: np.ndarray
    depth: int
    feature: int|None=None
    threshold: float|None=None
    left: "Node|None"=None
    right: "Node|None"=None
    leaf_id: int|None=None

class GraniteRegionalizer:
    """Clean-room greedy FD-tree regionalizer matching GRANITE's public objective/candidate rules.

    With branching_per_node=1 this keeps the best split per feature and then the best feature.
    """
    def __init__(self,max_depth:int=3,alpha:float=.01,min_samples_leaf:int=20,n_candidates:int=40):
        self.max_depth=max_depth; self.alpha=alpha; self.min_samples_leaf=min_samples_leaf; self.n_candidates=n_candidates
        self.root=None; self._feature_types=None; self.init_loss_=None; self.X_train_=None

    def _thresholds(self,x:np.ndarray,kind:str):
        u=np.unique(x)
        if len(u)<2:return np.array([])
        if kind=="bool": return np.array([(u[0]+u[-1])/2])
        if kind in ("ordinal","num_int"):
            return (u[:-1]+u[1:])/2
        qs=np.arange(1,self.n_candidates)/self.n_candidates
        return np.unique(np.quantile(x,qs))

    def fit(self,X,loss_oracle,max_regions=None,feature_types=None):
        X=np.asarray(X,dtype=float); n,d=X.shape; self.X_train_=X
        self._feature_types=feature_types or tuple("num" for _ in range(d))
        if max_regions is not None:
            depth=int(np.floor(np.log2(max(1,max_regions))))
            self.max_depth=min(self.max_depth,depth) if self.max_depth is not None else depth
        allidx=np.arange(n); init_raw=loss_oracle.loss(allidx); self.init_loss_=init_raw/n
        denom=max(init_raw,1e-15)
        self.root=Node(allidx,0)
        leaves=[self.root]
        while True:
            best=None
            for node in leaves:
                if node.depth>=self.max_depth or len(node.indices)<2*self.min_samples_leaf:continue
                parent_norm=loss_oracle.loss(node.indices)/denom
                best_per_feature=[]
                for j in range(d):
                    x=X[node.indices,j]; local_best=None
                    thresholds=self._thresholds(x,self._feature_types[j])
                    split_rows=loss_oracle.binary_split_losses(node.indices,x,thresholds) if hasattr(loss_oracle,"binary_split_losses") else []
                    if not split_rows:
                        split_rows=[]
                        for t in thresholds:
                            mask=x<=t; li=node.indices[mask]; ri=node.indices[~mask]
                            if len(li) and len(ri): split_rows.append((float(t),li,ri,loss_oracle.loss(li),loss_oracle.loss(ri)))
                    for t,li,ri,lloss,rloss in split_rows:
                        if len(li)<self.min_samples_leaf or len(ri)<self.min_samples_leaf:continue
                        child_norm=(lloss+rloss)/denom
                        score=child_norm-parent_norm+self.alpha
                        if local_best is None or score<local_best[0]: local_best=(score,j,float(t),li,ri,child_norm,parent_norm)
                    if local_best is not None: best_per_feature.append(local_best)
                if best_per_feature:
                    cand=min(best_per_feature,key=lambda z:z[0])
                    if best is None or cand[0]<best[0]: best=(cand[0],node,*cand[1:])
            if best is None or best[0]>=-1e-12 or len(leaves)>=2**self.max_depth: break
            _,node,j,t,li,ri,_,_=best
            node.feature=j; node.threshold=t; node.left=Node(li,node.depth+1); node.right=Node(ri,node.depth+1)
            leaves = [leaf for leaf in leaves if leaf is not node]
            leaves.extend([node.left,node.right])
            if len(leaves)>=2**self.max_depth: break
        for k,node in enumerate(leaves): node.leaf_id=k
        labels=np.empty(n,dtype=int)
        for node in leaves: labels[node.indices]=node.leaf_id
        fidelity=loss_oracle.normalized_partition_fidelity(labels)
        obj=fidelity+self.alpha*len(leaves)
        return FitResult(Partition(labels,len(leaves),{"max_depth":self.max_depth}),obj,fidelity,self.alpha*len(leaves),{"leaves":len(leaves)})

    def _assign_one(self,x,node):
        while node.leaf_id is None:
            node=node.left if x[node.feature]<=node.threshold else node.right
        return node.leaf_id
    def assign(self,X):
        if self.root is None: raise RuntimeError("fit first")
        X=np.asarray(X,dtype=float)
        return np.array([self._assign_one(x,self.root) for x in X],dtype=int)
