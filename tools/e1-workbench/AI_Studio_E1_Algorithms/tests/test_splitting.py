import pandas as pd
from e1.splitting import stratified_counts_largest_remainder, duplicate_contamination_probability

def test_largest_remainder_preserves_class_totals():
    y = ["a"]*7 + ["b"]*3
    result = stratified_counts_largest_remainder(y, {"train":.7,"validation":.1})
    for cls in ["a","b"]:
        assert result["train"][cls]+result["validation"][cls]+result["test"][cls] == y.count(cls)

def test_duplicate_probability_known_case():
    assert abs(duplicate_contamination_probability(2)-.21) < .01
