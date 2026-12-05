"""E1 optimization helpers: DKW sample size, nested-CV budget, hashes, Amdahl."""
import hashlib, json, math

def dkw_required_sample_size(epsilon=.01, delta=.05):
    if not (0 < epsilon < 1 and 0 < delta < 1):
        raise ValueError("epsilon and delta must be between 0 and 1")
    return math.ceil(math.log(2/delta)/(2*epsilon**2))

def nested_cv_fit_count(k_outer, k_inner, n_configurations):
    return int(k_outer*(k_inner*n_configurations+1))

def canonical_pipeline_hash(steps, parameters, seed, library_versions):
    payload = {"steps":steps,"parameters":parameters,"seed":seed,
               "library_versions":library_versions}
    canonical = json.dumps(payload, sort_keys=True, separators=(",",":"),
                           ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def amdahl_speedup(serial_fraction, processors):
    if not 0 <= serial_fraction <= 1 or processors < 1:
        raise ValueError("serial_fraction in [0,1], processors >= 1")
    return 1/(serial_fraction+(1-serial_fraction)/processors)
