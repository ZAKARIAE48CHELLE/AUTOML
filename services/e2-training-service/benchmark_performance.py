"""Performance Benchmark for E2 Model Training Service.

Measures:
1. Real-time inference latency (P50, P95, P99, Mean) on /inference/predict (target < 20ms).
2. Training execution duration across Scikit-learn, XGBoost and PyTorch MLP models.
3. Memory footprint and peak RAM allocation.
"""

import os
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np

# Set environment
os.environ["DATABASE_URL"] = "sqlite:///./benchmark_perf.db"
os.environ["GATE_DL_OPEN"] = "true"
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///./benchmark_mlflow.db"

_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent.parent
sys.path.insert(0, str(_CURRENT_DIR))
sys.path.insert(0, str(_REPO_ROOT / "packages" / "contracts" / "py"))

from fastapi.testclient import TestClient
from app.main import app
from app.database import init_db

def run_benchmarks():
    print("=" * 65)
    print("  AI Studio - E2 Training Service Performance Benchmark")
    print("=" * 65)

    tracemalloc.start()
    init_db()

    with TestClient(app) as client:
        # Step 1: Healthcheck latency
        t0 = time.perf_counter()
        res_health = client.get("/health/live")
        t_health = (time.perf_counter() - t0) * 1000.0
        assert res_health.status_code == 200
        print(f"[*] GET /health/live Latency: {t_health:.2f} ms")

        # Step 2: Training speed benchmarks
        print("\n--- Model Training Duration Benchmarks ---")
        models_to_test = [
            ("logistic_regression", {"max_iter": 100}),
            ("random_forest", {"n_estimators": 50}),
            ("gradient_boosting", {"n_estimators": 50}),
            ("mlp", {"epochs": 10, "hidden_layers": "64,32"})
        ]

        run_ids = []
        for model_id, params in models_to_test:
            t_start = time.perf_counter()
            res_train = client.post("/training/jobs", json={
                "project_id": "bench_proj",
                "model_id": model_id,
                "task": "classification",
                "primary_metric": "f1",
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01",
                "seed": 42,
                "params": params
            })
            duration = (time.perf_counter() - t_start)
            assert res_train.status_code == 200, res_train.text
            job_data = res_train.json()
            run_ids.append(job_data["run_id"])
            f1 = job_data["metrics"].get("f1", 0.0)
            print(f"  - Model: {model_id:<20} | Time: {duration:6.3f}s | Val F1: {f1:.4f}")

        # Step 3: Register winning model for inference benchmarking
        winning_run_id = run_ids[1]  # Random Forest
        reg_res = client.post("/models/register", json={
            "project_id": "bench_proj",
            "run_id": winning_run_id,
            "name": "Benchmark Registered Model",
            "alias": "production"
        })
        assert reg_res.status_code == 200
        model_version_id = reg_res.json()["id"]

        # Step 4: Real-time inference latency benchmark (100 iterations)
        print("\n--- Real-Time Inference Latency Benchmarks (POST /inference/predict) ---")
        latencies_ms = []
        payload = {
            "model_version_id": model_version_id,
            "inputs": [{"x1": 0.5, "x2": 1.2, "x3": -0.8, "x4": 0.3, "x5": 1.0, "x6": 0.2}]
        }

        # Warm-up call (loads artifact into LRU memory cache)
        client.post("/inference/predict", json=payload)

        # 100 timed iterations
        N = 100
        for _ in range(N):
            t_call = time.perf_counter()
            r = client.post("/inference/predict", json=payload)
            lat = (time.perf_counter() - t_call) * 1000.0
            assert r.status_code == 200
            latencies_ms.append(lat)

        p50 = np.percentile(latencies_ms, 50)
        p95 = np.percentile(latencies_ms, 95)
        p99 = np.percentile(latencies_ms, 99)
        mean = np.mean(latencies_ms)
        min_lat = np.min(latencies_ms)
        max_lat = np.max(latencies_ms)

        print(f"  - Total requests:    {N}")
        print(f"  - Mean Latency:      {mean:6.2f} ms")
        print(f"  - Median (P50):      {p50:6.2f} ms")
        print(f"  - P95 Latency:       {p95:6.2f} ms")
        print(f"  - P99 Latency:       {p99:6.2f} ms")
        print(f"  - Min / Max:         {min_lat:6.2f} ms / {max_lat:6.2f} ms")
        
        target_met = p95 < 20.0
        print(f"  - Status Target < 20ms: {'[PASS] CONFORME' if target_met else '[FAIL] NON-CONFORME'}")

        # Step 5: Memory measurement
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print("\n--- Memory Footprint ---")
        print(f"  - Current RAM allocation: {current_mem / 1024 / 1024:.2f} MB")
        print(f"  - Peak RAM allocation:    {peak_mem / 1024 / 1024:.2f} MB")
        print("=" * 65)

    # Cleanup test benchmark DB files
    for f in ["benchmark_perf.db", "benchmark_mlflow.db"]:
        if os.path.exists(f):
            try:
                os.remove(f)
            except Exception:
                pass

if __name__ == "__main__":
    run_benchmarks()
