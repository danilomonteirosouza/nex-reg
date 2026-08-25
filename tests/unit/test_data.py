import numpy as np
from nexreg.data.loaders import load_bike,load_kin8nm,load_diabetes_dataset
from nexreg.data.splitting import granite_split,granite_subsample_indices

def test_bike_loader_official_shape_and_preprocess():
    d=load_bike(); assert d.X.shape==(17379,10); assert len(d.y)==17379; assert d.feature_names[0]=="yr"
    assert d.X[:,7].max()>20  # temp multiplied by 41
    assert d.X[:,1].min()==0  # month decremented

def test_kin_loader():
    d=load_kin8nm(); assert d.X.shape==(8192,8); assert len(d.y)==8192

def test_diabetes_loader():
    d=load_diabetes_dataset(); assert d.X.shape==(442,10)

def test_split_deterministic():
    a=granite_split(100,3); b=granite_split(100,3); assert np.array_equal(a.train_idx,b.train_idx); assert len(a.test_idx)==20

def test_subsample_matches_numpy_protocol():
    np.random.seed(7); exp=np.random.choice(range(20),5,replace=False)
    got=granite_subsample_indices(20,5,7); assert np.array_equal(exp,got)
