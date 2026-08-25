from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV

@dataclass(frozen=True)
class ModelSpec:
    name: str
    repetitions: int

SPECS = {"gbt": ModelSpec("gbt",80), "rf": ModelSpec("rf",20), "mlp": ModelSpec("mlp",20)}

def estimator(name: str, seed: int, validation: bool=False):
    if name == "gbt":
        return HistGradientBoostingRegressor(random_state=seed, max_iter=50 if validation else 100)
    if name == "rf":
        return RandomForestRegressor(random_state=seed, n_estimators=30 if validation else 100, n_jobs=1)
    if name == "mlp":
        return MLPRegressor(random_state=seed, max_iter=100 if validation else 1000, hidden_layer_sizes=(20,10))
    raise ValueError(name)

def hp_grid(dataset: str, model: str) -> dict[str, Any]:
    if model == "gbt":
        return {
            "learning_rate": np.logspace(-2,0,10).tolist(),
            "max_depth": [3,4,5,6,7], "max_iter":[50,100,150,200],
            "min_samples_leaf":[1,20,40,60,80,100],
        }
    if model == "rf":
        return {"max_depth":[12,14,16,18,None], "min_samples_leaf":list(range(1,7)),
                "n_estimators":list(range(100,500,50)), "max_samples":[.8,.85,.9,.95,.99]}
    if model == "mlp":
        hidden = [(10,5),(20,10),(30,15)] if dataset == "bike" else [(10,5),(20,10),(30,15),(40,20),(40,30,20,10),(30,30,20,10)]
        grid = {"hidden_layer_sizes":hidden, "learning_rate_init":np.logspace(-4,-1,10).tolist(),
                "alpha":np.logspace(-4,-1,10).tolist(), "momentum":[.75,.9,.99,.999]}
        if dataset == "kin8nm": grid["activation"]=["relu","tanh"]
        return grid
    raise ValueError(model)

def train_model(X: np.ndarray, y: np.ndarray, model_name: str, dataset: str, seed: int,
                tune: bool=True, validation: bool=False, n_jobs: int=8):
    base = estimator(model_name, seed, validation=validation)
    if validation or not tune:
        if validation and model_name=="mlp":
            import warnings
            from sklearn.exceptions import ConvergenceWarning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                return base.fit(X,y)
        return base.fit(X,y)
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    n_iter = SPECS[model_name].repetitions
    search = RandomizedSearchCV(base, hp_grid(dataset,model_name), n_iter=n_iter,
                                scoring="neg_root_mean_squared_error", cv=cv,
                                random_state=seed, n_jobs=n_jobs, refit=True)
    search.fit(X,y)
    return search.best_estimator_
