import numpy as np
from e1.profile import RunningMoments, quantile_type7, quantile_type8

def test_welford_matches_numpy():
    x = np.array([1.,2.,3.,4.,5.])
    s = RunningMoments().update(x)
    assert np.isclose(s.mean, np.mean(x))
    assert np.isclose(s.variance, np.var(x, ddof=1))

def test_merge_matches_direct():
    x = np.arange(100., dtype=float)
    a = RunningMoments().update(x[:40])
    b = RunningMoments().update(x[40:])
    a.merge(b)
    assert np.isclose(a.mean, x.mean())
    assert np.isclose(a.variance, x.var(ddof=1))

def test_quantile_conventions():
    x = [1,2,3,4,5]
    assert np.isclose(quantile_type7(x,.5), 3)
    assert np.isclose(quantile_type8(x,.5), 3)


def test_merge_higher_moments_matches_direct():
    rng = np.random.default_rng(123)
    x = rng.normal(loc=1e4, scale=3.0, size=20000)
    a = RunningMoments().update(x[:7000])
    b = RunningMoments().update(x[7000:])
    a.merge(b)
    centered = x-x.mean()
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    m4 = np.mean(centered**4)
    assert np.isclose(a.m2, m2, rtol=1e-7, atol=1e-8)
    assert np.isclose(a.m3, m3, rtol=1e-5, atol=1e-7)
    assert np.isclose(a.m4, m4, rtol=1e-5, atol=1e-6)
