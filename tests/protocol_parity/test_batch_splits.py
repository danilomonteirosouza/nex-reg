import numpy as np
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle
class F:
    def predict(self,X):return X[:,0]*X[:,1]+X[:,2]
def test_optimized_pdp_split_losses_equal_bruteforce():
    rng=np.random.default_rng(11);X=rng.normal(size=(90,3));y=F().predict(X);t=ResponseTensor.build(F(),X);o=GraniteLossOracle.build(t,y,"PDP_vs_ICE")
    idx=np.arange(10,80);v=X[idx,0];ths=np.quantile(v,[.25,.5,.75]);rows=o.binary_split_losses(idx,v,ths)
    for _,li,ri,ll,rl in rows:
        assert np.isclose(ll,o.loss(li));assert np.isclose(rl,o.loss(ri))
