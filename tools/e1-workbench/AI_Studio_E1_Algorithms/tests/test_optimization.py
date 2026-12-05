from e1.optimization import dkw_required_sample_size, nested_cv_fit_count, amdahl_speedup

def test_dkw_example():
    assert dkw_required_sample_size(.01,.05) == 18445

def test_nested_cv_cost():
    assert nested_cv_fit_count(5,4,6) == 125

def test_amdahl():
    assert amdahl_speedup(0,4) == 4
