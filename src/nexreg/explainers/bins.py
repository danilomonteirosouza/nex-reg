from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def mplot_bins(X: np.ndarray, categorical_indices=(), n_bins: int=5) -> list[np.ndarray]:
    X=np.asarray(X)
    cats=set(categorical_indices)
    out=[]
    for j in range(X.shape[1]):
        x=X[:,j]
        if j in cats:
            _, lab=np.unique(x, return_inverse=True)
            out.append(lab.astype(int)); continue
        q=np.quantile(x, np.linspace(0,1,n_bins+1))
        edges=np.unique(q)
        if len(edges)<=2:
            _,lab=np.unique(x,return_inverse=True)
        else:
            lab=np.digitize(x, edges[1:-1], right=True)
        out.append(np.asarray(lab,dtype=int))
    return out

def cfi_bins(X: np.ndarray, categorical_indices=(), max_leaf_nodes: int=5) -> list[np.ndarray]:
    X=np.asarray(X)
    cats=set(categorical_indices); n,d=X.shape; out=[]
    for j in range(d):
        others=np.delete(X,j,axis=1)
        if j in cats:
            target=X[:,j].astype(str)
            tree=DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes, criterion="entropy")
        else:
            target=X[:,j]
            tree=DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, criterion="squared_error")
        tree.fit(others,target)
        leaves=tree.apply(others)
        _,lab=np.unique(leaves,return_inverse=True)
        out.append(lab.astype(int))
    return out
