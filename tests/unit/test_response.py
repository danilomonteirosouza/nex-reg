import numpy as np
from sklearn.linear_model import LinearRegression
from nexreg.explainers.response_tensor import ResponseTensor

class F:
    def predict(self,X): return X[:,0]+2*X[:,1]**2-X[:,2]

def test_response_tensor_matches_bruteforce():
    rng=np.random.default_rng(0); X=rng.normal(size=(12,3)); t=ResponseTensor.build(F(),X)
    for j in range(3):
        brute=np.empty((12,12))
        for i in range(12):
            H=X.copy(); H[:,j]=X[i,j]; brute[i]=F().predict(H)
        assert np.allclose(t.R[j],brute)
        assert np.allclose(t.H(j),brute-t.base[None,:])

def test_tensor_hash_deterministic():
    X=np.arange(30,dtype=float).reshape(10,3); assert ResponseTensor.build(F(),X).hash()==ResponseTensor.build(F(),X).hash()
