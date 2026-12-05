import numpy as np
from e1.associations import pearson, spearman, cramers_v_bergsma, vif_from_correlation

def test_correlations():
    x=np.arange(10)
    assert np.isclose(pearson(x,2*x),1)
    assert np.isclose(spearman(x,2*x),1)

def test_cramers_v_independent_near_zero_corrected():
    x=["a","a","b","b"]*20
    y=["u","v","u","v"]*20
    assert cramers_v_bergsma(x,y) < .2

def test_vif_identity_for_uncorrelated():
    rng=np.random.default_rng(1)
    X=rng.normal(size=(1000,3))
    out=vif_from_correlation(X)
    assert all(0.8 < v < 1.2 for v in out["vif"])
