from nexreg.protocols.granite.auxiliary import run_diabetes_auxiliary,run_kin8nm_auxiliary
from nexreg.protocols.granite.scalability import run_scalability

def test_diabetes_auxiliary_validation(tmp_path):
    d=run_diabetes_auxiliary(True,tmp_path/'d.csv'); assert len(d)==3; assert set(d.group)=={'Demographics','BodyMetrics','LabMarkers'}

def test_kin8nm_auxiliary_validation(tmp_path):
    d=run_kin8nm_auxiliary(True,tmp_path/'k.csv'); assert {'GRANITE','NEX-REG'}==set(d.method); assert len(d)>0

def test_scalability_validation(tmp_path):
    d=run_scalability(True,tmp_path/'s.csv'); assert {'GRANITE','NEX-REG'}==set(d.method); assert len(d)==8

def test_auxiliary_default_roots_point_to_project():
    from pathlib import Path
    import nexreg.protocols.granite.auxiliary as auxiliary
    import nexreg.protocols.granite.scalability as scalability
    project_root=Path(__file__).resolve().parents[2]
    assert auxiliary.ROOT==project_root
    assert scalability.ROOT==project_root


def test_kin8nm_validation_reports_partition_stability(tmp_path):
    d=run_kin8nm_auxiliary(True,tmp_path/'ks.csv')
    assert 'partition_stability' in d.columns
    assert d.partition_stability.notna().all()
    assert d.partition_stability.between(-1,1).all()


def test_full_protocol_uses_thirty_seeds():
    from nexreg.protocols.granite.constants import SEEDS
    assert SEEDS == list(range(30))


def test_synthetic_validation_reports_recovery_and_stability(tmp_path):
    from nexreg.application.synthetic_study import run_synthetic_controls
    d=run_synthetic_controls(True,tmp_path/'synthetic.csv')
    assert len(d)==18
    for col in ['synthetic_region_recovery','synthetic_region_recovery_nmi','partition_stability']:
        assert col in d.columns
        assert d[col].notna().all()
    assert d.synthetic_region_recovery.between(-1,1).all()
    assert d.synthetic_region_recovery_nmi.between(0,1).all()
    assert d.partition_stability.between(-1,1).all()


def test_bike_validation_reports_memory_and_partition_stability(tmp_path):
    import numpy as np
    from nexreg.application.study import run_bike_combo
    from nexreg.protocols.granite.constants import PAPER_ALPHA
    d=run_bike_combo('gbt',0,'PDP_vs_ICE',PAPER_ALPHA,False,True,70,80,tmp_path/'bike.csv')
    assert d.peak_rss_mb.notna().all()
    assert (d.peak_rss_mb > 0).all()
    assert d.partition_stability.notna().all()
    assert d.partition_stability.between(-1,1).all()
    assert np.allclose(d.loc[d.depth==0,'remaining_disagreement'],100.0)


def test_rss_probe_is_finite():
    import numpy as np
    from nexreg.application.study import _rss_mb
    value=_rss_mb()
    assert np.isfinite(value) and value>0
