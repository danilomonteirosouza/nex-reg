import numpy as np
from nexreg.methods.nex_reg.fields import build_field_bank
from nexreg.methods.nex_reg import NexRegRegionalizer

class Oracle:
    def __init__(self,X,target): self.X=X; self.target=np.asarray(target); self.n=len(X)
    def pointwise_signature(self): return self.target[:,None].astype(float)
    def loss(self,idx):
        y=self.target[idx]; return float(len(idx)*np.var(y))
    def normalized_partition_fidelity(self,lab):
        den=self.loss(np.arange(self.n));
        return sum(self.loss(np.where(lab==r)[0]) for r in np.unique(lab))/max(den,1e-12)

def test_field_bank_has_raw_radial_kernel():
    rng=np.random.default_rng(0); X=rng.normal(size=(80,3)); S=rng.normal(size=(80,2)); names=[f.name for f in build_field_bank(X,S,8,0)]
    assert "x0" in names and "r2(0,1)" in names and "rbf_disagreement" in names

def test_nexreg_finds_axis_aligned_regime():
    rng=np.random.default_rng(1); X=rng.normal(size=(200,2)); target=(X[:,0]>0).astype(float)
    o=Oracle(X,target); m=NexRegRegionalizer(lambda_boundary=.001,min_samples_leaf=10,seed=1); f=m.fit(X,o,2)
    lab=m.assign(X); purity=max(np.mean(lab==target),np.mean(1-lab==target)); assert purity>.9; assert f.partition.n_regions==2

def test_nexreg_can_represent_radial_regime():
    rng=np.random.default_rng(2); X=rng.uniform(-2,2,size=(300,2)); target=((X[:,0]**2+X[:,1]**2)>1.5).astype(float)
    o=Oracle(X,target); m=NexRegRegionalizer(lambda_boundary=.0001,min_samples_leaf=10,seed=2); m.fit(X,o,2); lab=m.assign(X)
    purity=max(np.mean(lab==target),np.mean(1-lab==target)); assert purity>.82

def test_multiphase_can_use_up_to_four_regions():
    rng=np.random.default_rng(4); X=rng.normal(size=(400,2)); target=(X[:,0]>0).astype(int)+2*(X[:,1]>0).astype(int)
    o=Oracle(X,target); m=NexRegRegionalizer(lambda_boundary=0,min_samples_leaf=10,seed=4); f=m.fit(X,o,4)
    assert f.partition.n_regions<=4; assert len(np.unique(m.assign(X)))<=4

def test_unseen_phase_routing_is_defined():
    rng=np.random.default_rng(5); X=rng.normal(size=(180,3)); t=(X[:,0]>0).astype(int)+2*(X[:,1]>0).astype(int)
    m=NexRegRegionalizer(lambda_boundary=0,min_samples_leaf=8,seed=5); m.fit(X,Oracle(X,t),4); out=m.assign(np.array([[10,10,10],[-10,-10,-10.]])); assert out.shape==(2,)

def test_multiphase_candidate_family_is_nested_at_eight_regions():
    rng=np.random.default_rng(11)
    X=rng.normal(size=(500,3))
    target=(X[:,0]>0).astype(int)+2*(X[:,1]>0).astype(int)+4*(X[:,2]>0).astype(int)
    o=Oracle(X,target)
    m4=NexRegRegionalizer(lambda_boundary=.001,min_samples_leaf=10,seed=11); f4=m4.fit(X,o,4)
    m8=NexRegRegionalizer(lambda_boundary=.001,min_samples_leaf=10,seed=11); f8=m8.fit(X,o,8)
    assert 2 in f8.diagnostics["multiphase_q_values"]
    assert 3 in f8.diagnostics["multiphase_q_values"]
    assert f8.objective <= f4.objective + 1e-12
