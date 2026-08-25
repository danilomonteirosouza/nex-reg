import numpy as np
from nexreg.evaluation.statistics import descriptive,paired_analysis,holm

def test_descriptive_and_paired():
    x=np.array([1,2,3,4.]); y=np.array([2,3,3,5.]); assert descriptive(x)["n"]==4; assert "paired_t" in paired_analysis(x,y)

def test_holm_monotone_bounds():
    a=holm([.01,.04,.2]); assert np.all((a>=0)&(a<=1)); assert a[0]<=a[1]<=a[2]
