"""Latency and load measurements of the serving path on the measurement machine."""

import csv
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_features
from src.service import FoldedLinear, MemoryLoadStore, Settings, create_app
from src.train import predict

REPORTS = Path("reports")


def _frames(count, seed=2026):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "distance_km": rng.uniform(0, 1000, count),
            "load": rng.uniform(0, 1, count),
            "rain": rng.integers(0, 2, count).astype(float),
            "prior_orders_30d": rng.integers(0, 15, count).astype(float),
            "warehouse": np.array(["A", "B", "C"])[rng.integers(0, 3, count)],
        }
    )


def measure(function, frames, warmup, repeats):
    rows = [frames.iloc[[index]] for index in range(len(frames))]
    for index in range(warmup):
        function(rows[index % len(rows)])
    samples = []
    for index in range(repeats):
        frame = rows[index % len(rows)]
        started = time.perf_counter_ns()
        function(frame)
        samples.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return samples


def summary(samples):
    values = np.asarray(samples, dtype=float)
    return {
        "median_ms": float(np.quantile(values, 0.5)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "p99_ms": float(np.quantile(values, 0.99)),
        "mean_ms": float(values.mean()),
        "repeats": int(len(values)),
    }


def _service_payload(index):
    rng = np.random.default_rng(1000 + index)
    return {
        "order_id": f"o{index + 1:07d}",
        "distance_km": float(rng.uniform(0, 1000)),
        "rain": index % 5 == 0,
        "prior_orders_30d": index % 9,
        "warehouse": "ABC"[index % 3],
    }


def run(bundle, config, folder=REPORTS, warmup=200, repeats=3000, service_repeats=600, load_seconds=30):
    from fastapi.testclient import TestClient

    folder = Path(folder)
    frames = build_features(_frames(256))
    handle = {"model": bundle["model"], "transformer": bundle["transformer"]}
    folded = FoldedLinear(bundle)
    parity = float(np.max(np.abs(predict(handle, frames) - folded.predict(build_features(frames)))))
    before = measure(lambda frame: predict(handle, frame), frames, warmup, repeats)
    after = measure(lambda frame: folded.predict(frame), frames, warmup, repeats)
    service = {}
    for name, fast in (("before", False), ("after", True)):
        app = create_app(bundle, settings=Settings(), fast_path=fast)
        with TestClient(app) as client:
            for index in range(50):
                client.post("/predict", json=_service_payload(index))
            times = []
            for index in range(service_repeats):
                begin = time.perf_counter()
                response = client.post("/predict", json=_service_payload(index))
                times.append((time.perf_counter() - begin) * 1000.0)
                assert response.status_code == 200, response.text
            service[name] = summary(times)
    load = run_load(bundle, config["service"]["target_rps"], seconds=load_seconds)
    result = {
        "note": "measured on the measurement machine; on another machine the numbers will differ",
        "machine": {"cpu_count": os.cpu_count()},
        "warmup": warmup,
        "timer_boundaries": {
            "model_only": "frame -> sklearn transform -> predict (single order, in-process)",
            "service_testclient": "full TestClient call: validation, feature store wait, handler, JSON",
            "load": "client-side wall time of full TestClient calls at fixed request rate",
        },
        "model_only": {"before_sklearn_pipeline": summary(before), "after_folded_linear": summary(after)},
        "service_testclient": service,
        "parity_max_abs_hours": parity,
        "load": load,
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "benchmark_raw.csv").open("w", encoding="utf-8", newline="") as handle_csv:
        writer = csv.writer(handle_csv, lineterminator="\n")
        writer.writerow(["path", "sample_ms"])
        writer.writerows([("before", value) for value in before] + [("after", value) for value in after])
    (folder / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_load(bundle, target_rps, seconds=30):
    from fastapi.testclient import TestClient

    app = create_app(bundle, store=MemoryLoadStore({}, delay_s=0.002), settings=Settings())
    latencies, rejected, lock = [], [], threading.Lock()
    total = int(target_rps * seconds)
    with TestClient(app) as client:
        start = time.perf_counter()
        for index in range(total):
            delay = start + index / target_rps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

            def hit(index=index):
                begin = time.perf_counter()
                response = client.post(
                    "/predict",
                    json={
                        "order_id": f"o{index + 1:07d}",
                        "distance_km": 100.0 + index % 900,
                        "rain": index % 5 == 0,
                        "prior_orders_30d": index % 9,
                        "warehouse": "ABC"[index % 3],
                    },
                )
                elapsed = (time.perf_counter() - begin) * 1000.0
                with lock:
                    if response.status_code == 200:
                        latencies.append(elapsed)
                    else:
                        rejected.append(response.status_code)

            threading.Thread(target=hit).start()
        while len(latencies) + len(rejected) < total:
            time.sleep(0.05)
        elapsed = time.perf_counter() - start
    return {
        "target_rps": target_rps,
        "seconds": seconds,
        "requests": total,
        "ok": len(latencies),
        "rejected": len(rejected),
        "achieved_rps": len(latencies) / elapsed,
        **summary(latencies),
    }
