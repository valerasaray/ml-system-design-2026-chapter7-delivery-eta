"""Serving contract, degraded path, bounded queue, version registry and the folded fast path."""

import asyncio
import math
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.features import CATEGORICAL, NUMERIC, build_features
from src.train import bundle_is_compatible, predict

KNOWN_WAREHOUSES = ("A", "B", "C")


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    order_id: str = Field(pattern=r"^o[0-9]{7}$")
    distance_km: float = Field(ge=0.0, le=1000.0)
    rain: bool
    prior_orders_30d: int = Field(ge=0, le=1000)
    warehouse: str = Field(min_length=1, max_length=8)


class Settings:
    def __init__(self, load_timeout_s=0.02, max_queue=32):
        self.load_timeout_s = load_timeout_s
        self.max_queue = max_queue


class MemoryLoadStore:
    def __init__(self, values=None, delay_s=0.0, fail=False):
        self.values = dict(values or {})
        self.delay_s = delay_s
        self.fail = fail
        self.calls = 0

    async def get(self, order_id):
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise ConnectionError("feature store unavailable")
        return self.values.get(order_id)


class ModelRegistry:
    def __init__(self):
        self.bundles = {}
        self.active = None
        self.history = []

    def register(self, bundle):
        if not bundle_is_compatible(bundle):
            raise ValueError("bundle is not a compatible model artifact set")
        self.bundles[bundle["version"]] = bundle
        if self.active is None:
            self.active = bundle["version"]

    @property
    def current(self):
        return None if self.active is None else self.bundles[self.active]

    def activate(self, version):
        if version not in self.bundles:
            raise KeyError(version)
        self.history.append(self.active)
        self.active = version
        return self.current

    def rollback(self):
        if not self.history:
            raise RuntimeError("no previous version to roll back to")
        self.active = self.history.pop()
        return self.current


class FoldedLinear:
    def __init__(self, bundle):
        transformer = bundle["transformer"]
        numeric = transformer.named_transformers_["num"]
        categorical = transformer.named_transformers_["cat"]
        self.medians = numeric["impute"].statistics_.astype(float)
        self.mean = numeric["scale"].mean_.astype(float)
        self.scale = numeric["scale"].scale_.astype(float)
        self.categories = list(categorical["onehot"].categories_[0])
        self.fallback = categorical["impute"].statistics_[0]
        self.coef = bundle["model"].coef_.astype(float)
        self.intercept = float(bundle["model"].intercept_)

    def predict(self, frame):
        values = frame[NUMERIC].to_numpy(dtype=float)
        values = np.where(np.isnan(values), self.medians, values)
        numeric = (values - self.mean) / self.scale
        warehouses = frame[CATEGORICAL[0]].to_numpy(dtype=object)
        columns = np.zeros((len(frame), len(self.categories)))
        for row, warehouse in enumerate(warehouses):
            if warehouse in self.categories:
                columns[row, self.categories.index(warehouse)] = 1.0
        matrix = np.hstack([numeric, columns])
        return matrix @ self.coef + self.intercept


def create_app(bundle, store=None, settings=None, fast_path=True):
    settings = settings or Settings()
    store = store or MemoryLoadStore()
    registry = ModelRegistry()
    registry.register(bundle)
    queue = asyncio.Semaphore(settings.max_queue)
    app = FastAPI()
    app.state.registry = registry
    app.state.store = store
    app.state.settings = settings
    app.state.predictor = FoldedLinear(bundle) if fast_path and bundle["name"] == "linear" else None
    app.state.journal = []

    @app.get("/health/ready")
    def ready():
        current = registry.current
        return {"ready": current is not None, "version": None if current is None else current["version"]}

    @app.get("/version")
    def version():
        current = registry.current
        return {"version": current["version"], "code_version": current["code_version"]}

    @app.post("/predict")
    async def predict_order(order: Order):
        if queue.locked():
            return JSONResponse(status_code=503, content={"error": "queue_full", "order_id": order.order_id})
        async with queue:
            started = time.perf_counter()
            current = registry.current
            reasons = []
            load = math.nan
            try:
                value = await asyncio.wait_for(store.get(order.order_id), settings.load_timeout_s)
                if value is None:
                    reasons.append("feature_missing:load")
                elif not 0.0 <= value <= 1.0:
                    reasons.append("contract_violation:load")
                else:
                    load = float(value)
            except asyncio.TimeoutError:
                reasons.append("feature_timeout:load")
            except ConnectionError:
                reasons.append("feature_unavailable:load")
            if order.warehouse not in KNOWN_WAREHOUSES:
                reasons.append("unknown_category:warehouse")
            raw = pd.DataFrame(
                [
                    {
                        "distance_km": order.distance_km,
                        "load": load,
                        "rain": float(order.rain),
                        "prior_orders_30d": float(order.prior_orders_30d),
                        "warehouse": order.warehouse,
                    }
                ]
            )
            frame = build_features(raw)
            point = (
                float(app.state.predictor.predict(frame)[0])
                if app.state.predictor
                else float(
                    predict({"model": current["model"], "transformer": current["transformer"]}, raw)[0]
                )
            )
            degraded = bool(reasons)
            promise = point + current["interval"]["upper"] if degraded else point
            body = {
                "order_id": order.order_id,
                "model_version": current["version"],
                "predicted_hours": point,
                "promised_hours": promise,
                "interval_hours": [
                    point + current["interval"]["lower"],
                    point + current["interval"]["upper"],
                ],
                "degraded": degraded,
                "reasons": reasons,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
            if degraded:
                app.state.journal.append(body)
            return JSONResponse(content=body)

    return app


def frame_from_request(request):
    return build_features(pd.DataFrame([request]))
