
import numpy as np
import pandas as pd
from e1.preprocessing import build_tabular_preprocessor, additive_target_encoding_crossfit

def test_preprocessor_fit_transform_train_then_transform_test():
    train = pd.DataFrame({"age":[20.,30.,None,40.],"city":["A","B","A","C"]})
    test = pd.DataFrame({"age":[1000.],"city":["UNSEEN"]})
    p = build_tabular_preprocessor()
    a = p.fit_transform(train)
    b = p.transform(test)
    assert a.shape[1] == b.shape[1]
    assert b.shape[0] == 1

def test_target_encoding_oof_shape_and_mapping():
    X = pd.Series(["a","b"]*20)
    y = pd.Series([0,1]*20)
    oof, mapping, prior = additive_target_encoding_crossfit(X,y,n_splits=2,smoothing=5)
    assert len(oof) == len(y)
    assert set(mapping) == {"a","b"}
    assert 0 <= prior <= 1
