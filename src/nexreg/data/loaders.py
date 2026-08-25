from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from nexreg.domain.core import DatasetBundle

ROOT = Path(__file__).resolve().parents[3]

BIKE_FEATURES = ("yr","mnth","hr","holiday","weekday","workingday","weathersit","temp","hum","windspeed")
BIKE_TYPES = ("ordinal","ordinal","num_int","bool","ordinal","bool","num_int","num","num","num")
BIKE_CAT_CONDITIONING = (0,1,3,4,5,6)

def load_bike(path: str | Path | None = None) -> DatasetBundle:
    path = Path(path) if path else ROOT / "datasets/raw/bike/hour.csv"
    if not path.exists():
        raise FileNotFoundError(f"Bike Sharing dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"cnt","temp","mnth"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected Bike schema: missing {sorted(required-set(df.columns))}")
    for c in ["dteday","casual","registered","instant","atemp","season"]:
        if c in df.columns:
            df = df.drop(columns=c)
    df["temp"] = df["temp"] * 41.0
    df["mnth"] = df["mnth"] - 1
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    X = df.loc[:, BIKE_FEATURES].to_numpy(dtype=float)
    y = df["cnt"].to_numpy(dtype=float)
    return DatasetBundle("bike", X, y, BIKE_FEATURES, BIKE_TYPES, BIKE_CAT_CONDITIONING)

def load_kin8nm(path: str | Path | None = None) -> DatasetBundle:
    path = Path(path) if path else ROOT / "datasets/raw/kin8nm/kin8nm.csv"
    if not path.exists():
        raise FileNotFoundError(f"Kin8nm dataset not found: {path}")
    df = pd.read_csv(path)
    target = "y" if "y" in df.columns else df.columns[-1]
    feature_names = tuple(c for c in df.columns if c != target)
    X = df.loc[:, feature_names].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    return DatasetBundle("kin8nm", X, y, feature_names, tuple("num" for _ in feature_names), ())

def load_diabetes_dataset() -> DatasetBundle:
    ds = load_diabetes()
    X = np.asarray(ds.data, dtype=float)
    y = np.asarray(ds.target, dtype=float)
    names = tuple(str(x) for x in ds.feature_names)
    return DatasetBundle("diabetes", X, y, names, tuple("num" for _ in names), ())

def synthetic_axis_aligned(n: int = 600, seed: int = 0) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 2*X[:,0] + X[:,1] + 3*(X[:,0] > 0)*X[:,2] + rng.normal(scale=.1,size=n)
    return DatasetBundle("synthetic_axis",X,y,tuple(f"x{i}" for i in range(4)),tuple("num" for _ in range(4)))

def synthetic_curved(n: int = 800, seed: int = 0) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2,2,size=(n,4))
    r = X[:,0]**2 + X[:,1]**2
    y = X[:,2] + np.where(r < 1.2, 4*X[:,0]*X[:,1], -3*X[:,0]*X[:,1]) + rng.normal(scale=.1,size=n)
    return DatasetBundle("synthetic_curved",X,y,tuple(f"x{i}" for i in range(4)),tuple("num" for _ in range(4)))

def synthetic_disconnected(n: int = 800, seed: int = 0) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.5,2.5,size=(n,4))
    r = X[:,0]**2+X[:,1]**2
    same = (r<0.7) | (r>4.0)
    y = X[:,2] + np.where(same, 3*X[:,0]*X[:,1], -2*X[:,0]*X[:,1]) + rng.normal(scale=.1,size=n)
    return DatasetBundle("synthetic_disconnected",X,y,tuple(f"x{i}" for i in range(4)),tuple("num" for _ in range(4)))

LOADERS = {"bike": load_bike, "kin8nm": load_kin8nm, "diabetes": load_diabetes_dataset,
           "synthetic_axis": synthetic_axis_aligned, "synthetic_curved": synthetic_curved,
           "synthetic_disconnected": synthetic_disconnected}

def load_dataset(name: str) -> DatasetBundle:
    try:
        return LOADERS[name]()
    except KeyError as e:
        raise ValueError(f"Unknown dataset {name!r}; choices={sorted(LOADERS)}") from e
