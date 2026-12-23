"""Model ladder, interval calibration and versioned bundles."""

import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.features import FEATURES, build_features, make_transformer

ARTIFACT_DIR = Path("artifacts")
LADDER = ("constant", "linear", "boosting")


def code_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class ConstantModel:
    def fit(self, X, y):
        self.median_ = float(np.median(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return np.full(len(X), self.median_)


def fit_ladder(frame, seed):
    features = build_features(frame)
    target = frame["delivered_hours"].to_numpy(dtype=float)
    transformer = make_transformer().fit(features)
    matrix = transformer.transform(features)
    linear = Ridge(alpha=1.0).fit(matrix, target)
    boosting = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed
    ).fit(matrix, target)
    return {
        "constant": {"model": ConstantModel().fit(features, target), "transformer": None},
        "linear": {"model": linear, "transformer": transformer},
        "boosting": {"model": boosting, "transformer": transformer},
    }


def predict(handle, frame):
    if handle["transformer"] is None:
        return handle["model"].predict(build_features(frame))
    return handle["model"].predict(handle["transformer"].transform(build_features(frame)))


def calibrate_interval(handle, frame, level):
    target = frame["delivered_hours"].to_numpy(dtype=float)
    residuals = target - predict(handle, frame)
    tail = (1.0 - level) / 2.0
    return {
        "lower": float(np.quantile(residuals, tail)),
        "upper": float(np.quantile(residuals, 1.0 - tail)),
        "level": level,
    }


def make_bundle(name, handle, interval, config, train_rows):
    return {
        "name": name,
        "version": f"{name}-{code_version()[:8]}",
        "code_version": code_version(),
        "model": handle["model"],
        "transformer": handle["transformer"],
        "features": list(FEATURES),
        "interval": interval,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "train_rows": int(train_rows),
    }


def save_bundle(bundle, folder=ARTIFACT_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{bundle['name']}.joblib"
    joblib.dump(bundle, path)
    return path


def load_bundle(path):
    return joblib.load(path)


def bundle_is_compatible(bundle):
    expected = {"name", "version", "model", "transformer", "features", "interval"}
    return expected <= set(bundle) and bundle["version"].startswith(bundle["name"])
