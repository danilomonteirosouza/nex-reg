import numpy as np
from nexreg.methods.granite import GraniteRegionalizer

class O:
    def __init__(self,y):self.y=y;self.n=len(y)
    def loss(self,idx):return float(len(idx)*np.var(self.y[idx]))
    def normalized_partition_fidelity(self,l):
        d=self.loss(np.arange(self.n));return sum(self.loss(np.where(l==r)[0]) for r in np.unique(l))/max(d,1e-12)

def test_granite_axis_split():
    rng=np.random.default_rng(0); X=rng.normal(size=(250,2)); y=(X[:,0]>0).astype(float); g=GraniteRegionalizer(1,0,10,40); f=g.fit(X,O(y),2,("num","num"));
    assert f.partition.n_regions==2; pred=g.assign(X); assert max(np.mean(pred==y),np.mean(1-pred==y))>.9

def test_granite_respects_capacity():
    rng=np.random.default_rng(1); X=rng.normal(size=(300,3)); y=np.digitize(X[:,0],[-.7,0,.7]); g=GraniteRegionalizer(2,0,10,40); f=g.fit(X,O(y),4,("num",)*3); assert f.partition.n_regions<=4
