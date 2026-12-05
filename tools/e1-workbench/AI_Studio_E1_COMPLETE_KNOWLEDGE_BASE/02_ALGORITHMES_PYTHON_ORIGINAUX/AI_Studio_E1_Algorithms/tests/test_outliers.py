import numpy as np
from e1.outliers import tukey_flags, modified_zscore_flags

def test_tukey_flags_extreme():
    flags, _ = tukey_flags([1,2,3,4,100])
    assert flags[-1]

def test_modified_zscore_flags_extreme():
    flags, _ = modified_zscore_flags([1,2,3,4,100])
    assert flags[-1]
