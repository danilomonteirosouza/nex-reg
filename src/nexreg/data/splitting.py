import numpy as np
from sklearn.model_selection import train_test_split
from nexreg.domain.core import DataSplit

def granite_split(n: int, seed: int, test_size: float=.2) -> DataSplit:
    idx = np.arange(n)
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
    return DataSplit(np.asarray(tr), np.asarray(te))

def granite_subsample_indices(n: int, size: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    if size > n:
        return np.arange(n)
    return np.random.choice(range(n), size, replace=False)

def subsample_with_rng_state(X: np.ndarray, y: np.ndarray, size: int, seed: int):
    idx = granite_subsample_indices(len(X), size, seed)
    return X[idx], y[idx], idx
