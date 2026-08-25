import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle,PAIRS
from nexreg.evaluation.evaluator import remaining_disagreement

def test_one_region_is_100_for_all_losses():
    rng=np.random.default_rng(7); X=rng.normal(size=(70,4)); y=X[:,0]*X[:,1]+X[:,2]+rng.normal(scale=.1,size=70); model=HistGradientBoostingRegressor(max_iter=20,random_state=7).fit(X,y)
    labels=np.zeros(len(X),int)
    for pair in PAIRS:
        np.random.seed(7); state=np.random.get_state(); r=remaining_disagreement(model,X,y,labels,pair,(),state); assert np.isclose(r,100.0)
