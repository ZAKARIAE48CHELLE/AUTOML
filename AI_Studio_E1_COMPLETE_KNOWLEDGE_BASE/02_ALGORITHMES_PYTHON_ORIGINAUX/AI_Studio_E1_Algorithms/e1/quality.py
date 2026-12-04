"""Data quality aggregation proposed by E1; weights are project configuration."""
def weighted_harmonic_quality(scores, weights):
    """Q = sum(w_i) / sum(w_i/S_i); returns 0 if any component score is zero."""
    if set(scores) != set(weights):
        raise ValueError("scores and weights must have identical keys")
    if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("weights must be non-negative with positive total")
    if any((s < 0 or s > 1) for s in scores.values()):
        raise ValueError("component scores must lie in [0,1]")
    if any(s == 0 and weights[k] > 0 for k,s in scores.items()):
        return 0.0
    denom = sum(weights[k]/scores[k] for k in scores if scores[k] > 0)
    return float(sum(weights.values())/denom) if denom else 0.0

def completeness_score(missing_cells, n_rows, n_columns):
    total = n_rows*n_columns
    return float(1-missing_cells/total) if total else float("nan")

def uniqueness_score(duplicate_rows, n_rows):
    return float(1-duplicate_rows/n_rows) if n_rows else float("nan")
