"""Offline metrics, slice report, bootstrap intervals and prediction-interval coverage."""

import numpy as np
import pandas as pd


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    error = pred - y
    return {
        "n": int(len(y)),
        "mae_hours": float(np.mean(np.abs(error))),
        "underestimation_hours": float(np.mean(np.maximum(-error, 0.0))),
        "overestimation_hours": float(np.mean(np.maximum(error, 0.0))),
        "rmse_hours": float(np.sqrt(np.mean(error**2))),
    }


def bootstrap_difference(y, candidate, baseline, groups, reps=1000, seed=2026):
    y = np.asarray(y, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    frame = pd.DataFrame({"y": y, "c": candidate, "b": baseline, "g": np.asarray(groups)})
    per_group = frame.groupby("g")[["y", "c", "b"]].apply(
        lambda part: pd.Series(
            {
                "abs_err": np.sum(np.abs(part["c"] - part["y"])),
                "abs_base": np.sum(np.abs(part["b"] - part["y"])),
                "n": len(part),
            }
        )
    )
    values = per_group.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(reps, len(values)))
    sums = values[draws].sum(axis=1)
    diffs = sums[:, 0] / sums[:, 2] - sums[:, 1] / sums[:, 2]
    return {
        "difference_mae_hours": float(np.mean(np.abs(candidate - y)) - np.mean(np.abs(baseline - y))),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "groups": int(len(values)),
        "reps": int(reps),
    }


def slice_report(frame, y, pred, far_km):
    frame = frame.reset_index(drop=True)
    report = {}
    masks = {
        "far_route": frame["distance_km"] >= far_km,
        "near_route": frame["distance_km"] < far_km,
        "rain": frame["rain"] == 1,
        "no_rain": frame["rain"] == 0,
    }
    for warehouse in sorted(frame["warehouse"].unique()):
        masks[f"warehouse_{warehouse}"] = frame["warehouse"] == warehouse
    for name, mask in masks.items():
        if mask.sum():
            report[name] = metrics(np.asarray(y)[mask.to_numpy()], np.asarray(pred)[mask.to_numpy()])
    return report


def interval_report(y, pred, interval):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    lower = pred + interval["lower"]
    upper = pred + interval["upper"]
    return {
        "level": interval["level"],
        "coverage": float(np.mean((y >= lower) & (y <= upper))),
        "mean_width_hours": float(np.mean(upper - lower)),
        "lower_miss_rate": float(np.mean(y < lower)),
        "upper_miss_rate": float(np.mean(y > upper)),
    }


def to_markdown(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
