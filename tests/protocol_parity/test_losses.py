import numpy as np
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle,pure_full_risk_effects,marginal_conditional_effects,marginal_conditional_full_risk
from nexreg.explainers.bins import mplot_bins,cfi_bins

class F:
    def predict(self,X): return 1+X[:,0]*X[:,1]+.5*X[:,2]

def fixture():
    rng=np.random.default_rng(3); X=rng.normal(size=(30,3)); y=F().predict(X)+rng.normal(scale=.1,size=30); return X,y,ResponseTensor.build(F(),X)

def test_pdp_ice_formula_independent():
    X,y,t=fixture(); o=GraniteLossOracle.build(t,y,"PDP_vs_ICE"); idx=np.arange(5,25)
    expected=0
    for j in range(3):
        H=t.H(j)[np.ix_(idx,idx)]; expected+=np.sum((H.mean(0)+H.mean(1))**2)
    assert np.isclose(o.loss(idx),expected/3)

def test_pure_full_risk_formula():
    X,y,t=fixture(); o=GraniteLossOracle.build(t,y,"PureRisk_vs_FullRisk"); idx=np.arange(4,26); expected=0
    for j in range(3):
        R=t.R[j][np.ix_(idx,idx)]; pred=t.base[idx]; yy=y[idx]
        pure=-((R.mean(1)-yy)**2-(pred.mean()-yy)**2); full=-((pred-yy)**2-(R.mean(0)-yy)**2)
        expected+=np.sum((full-pure)**2)
    assert np.isclose(o.loss(idx),expected/3)

def test_mplot_formula():
    X,y,t=fixture(); o=GraniteLossOracle.build(t,y,"PDP_vs_Mplot"); idx=np.arange(3,28); expected=0
    for j in range(3):
        R=t.R[j][np.ix_(idx,idx)]; b=o.bins[j][idx]
        m=R.mean(1); c=np.zeros(len(idx))
        for z in np.unique(b):
            inside=np.where(b==z)[0]; c[inside]=R[np.ix_(inside,inside)].mean(1)
        expected+=np.sum((m-c)**2)
    assert np.isclose(o.loss(idx),expected)

def test_cfi_formula():
    np.random.seed(9); X,y,t=fixture(); o=GraniteLossOracle.build(t,y,"PFI_vs_CFI"); idx=np.arange(2,27); expected=0
    for j in range(3):
        R=t.R[j][np.ix_(idx,idx)]; b=o.bins[j][idx]; yy=y[idx]
        mr=float(np.mean((R.mean(0)-yy)**2)); cr=0
        for z in np.unique(b):
            inside=np.where(b==z)[0]; cr+=(len(inside)/len(idx))*float(np.mean((R[np.ix_(inside,inside)].mean(0)-yy[inside])**2))
        expected+=(mr-cr)**2*len(idx)
    assert np.isclose(o.loss(idx),expected)

def test_mplot_has_five_or_fewer_quantile_bins():
    X,_,_=fixture(); bins=mplot_bins(X,(),5); assert all(1<=len(np.unique(b))<=5 for b in bins)

def test_cfi_tree_max_five_leaves():
    X,_,_=fixture(); np.random.seed(0); bins=cfi_bins(X,(),5); assert all(len(np.unique(b))<=5 for b in bins)
