from pathlib import Path
import numpy as np
from nexreg.audit.checks import fairness_audit,architecture_audit

def test_fairness_pass_and_fail():
    a=np.arange(4); b=np.arange(2); ok=fairness_audit(a,b,a.copy(),b.copy(),"m","m","e","e",4,4); assert ok["pass"]
    bad=fairness_audit(a,b,a,b,"m","x","e","e",4,4); assert not bad["pass"]

def test_nexreg_core_does_not_import_evaluation():
    root=Path(__file__).resolve().parents[2]; assert architecture_audit(root)["pass"]
