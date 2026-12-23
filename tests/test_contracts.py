import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features import build_features
from src.service import FoldedLinear, MemoryLoadStore, ModelRegistry, Settings, create_app
from src.train import make_bundle, predict

PAYLOAD = {
    "order_id": "o0000001",
    "distance_km": 250.0,
    "rain": False,
    "prior_orders_30d": 3,
    "warehouse": "B",
}


@pytest.fixture(scope="module")
def bundle(config, trained):
    return make_bundle(
        "linear", trained["ladder"]["linear"], trained["intervals"]["linear"], config, len(trained["train"])
    )


def test_unknown_category_is_served_with_a_reason(bundle):
    store = MemoryLoadStore({"o0000001": 0.4})
    with TestClient(create_app(bundle, store=store)) as client:
        response = client.post("/predict", json={**PAYLOAD, "warehouse": "Z"}).json()
    assert response["degraded"] and response["reasons"] == ["unknown_category:warehouse"]
    assert response["promised_hours"] == pytest.approx(
        response["predicted_hours"] + bundle["interval"]["upper"]
    )
    assert np.isfinite(response["predicted_hours"])


@pytest.mark.parametrize(
    "change",
    [
        {"rain": None},
        {"warehouse": None},
        {"distance_km": 2000.0},
        {"distance_km": -1.0},
        {"extra": 1.0},
        {"order_id": "x"},
    ],
)
def test_invalid_requests_are_rejected_before_the_model(bundle, change):
    with TestClient(create_app(bundle)) as client:
        response = client.post("/predict", json={**PAYLOAD, **change})
    assert response.status_code == 422


def test_features_are_name_based_not_position_based(bundle):
    frame = pd.DataFrame([{**PAYLOAD, "load": 0.4}])
    straight = predict(bundle, build_features(frame))
    permuted = predict(bundle, build_features(frame[list(reversed(frame.columns))]))
    np.testing.assert_allclose(straight, permuted, rtol=0, atol=1e-12)


def test_folded_fast_path_matches_sklearn_bundle(bundle):
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "distance_km": rng.uniform(0, 1000, 500),
            "load": rng.uniform(0, 1, 500),
            "rain": rng.integers(0, 2, 500).astype(float),
            "prior_orders_30d": rng.integers(0, 12, 500).astype(float),
            "warehouse": np.array(["A", "B", "C", "Z"])[rng.integers(0, 4, 500)],
        }
    )
    features = build_features(frame)
    np.testing.assert_allclose(
        FoldedLinear(bundle).predict(features), predict(bundle, features), rtol=0, atol=1e-9
    )
    frame["load"] = np.nan
    features = build_features(frame)
    np.testing.assert_allclose(
        FoldedLinear(bundle).predict(features), predict(bundle, features), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize(
    "store,reason",
    [
        (MemoryLoadStore({"o0000001": 0.9}, delay_s=0.2), "feature_timeout:load"),
        (MemoryLoadStore({"o0000001": 0.9}, fail=True), "feature_unavailable:load"),
        (MemoryLoadStore({}, delay_s=0.0), "feature_missing:load"),
        (MemoryLoadStore({"o0000001": 42.0}), "contract_violation:load"),
    ],
)
def test_feature_store_failures_use_the_declared_degraded_answer(bundle, store, reason):
    with TestClient(create_app(bundle, store=store, settings=Settings(load_timeout_s=0.02))) as client:
        import time

        started = time.perf_counter()
        response = client.post("/predict", json=PAYLOAD)
        elapsed = time.perf_counter() - started
    assert response.status_code == 200
    body = response.json()
    assert body["reasons"] == [reason] and body["degraded"]
    assert body["promised_hours"] == pytest.approx(body["predicted_hours"] + bundle["interval"]["upper"])
    assert elapsed < 0.1


def test_healthy_request_is_not_degraded_and_matches_offline_prediction(bundle):
    expected = float(predict(bundle, build_features(pd.DataFrame([{**PAYLOAD, "load": 0.4}])))[0])
    with TestClient(create_app(bundle, store=MemoryLoadStore({"o0000001": 0.4}))) as client:
        body = client.post("/predict", json=PAYLOAD).json()
        assert client.get("/health/ready").json() == {"ready": True, "version": bundle["version"]}
    assert not body["degraded"] and body["promised_hours"] == pytest.approx(expected, abs=1e-9)


def test_queue_limit_returns_503_instead_of_waiting(bundle):
    with TestClient(create_app(bundle, settings=Settings(max_queue=0))) as client:
        response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 503 and response.json()["error"] == "queue_full"


def test_rollback_restores_a_compatible_artifact_set(config, trained):
    first = make_bundle("linear", trained["ladder"]["linear"], trained["intervals"]["linear"], config, 1)
    second = make_bundle(
        "boosting", trained["ladder"]["boosting"], trained["intervals"]["boosting"], config, 1
    )
    registry = ModelRegistry()
    registry.register(first)
    registry.register(second)
    registry.activate(second["version"])
    restored = registry.rollback()
    assert restored is first and restored["version"] == first["version"]
    assert restored["transformer"] is trained["ladder"]["linear"]["transformer"]
    with pytest.raises(RuntimeError):
        registry.rollback()
    with pytest.raises(ValueError):
        registry.register({"name": "broken"})
