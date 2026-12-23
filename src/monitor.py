"""Immediate signals, mature cohort quality and the replayed data incident."""

import numpy as np
import pandas as pd

from src.evaluate import metrics

HOLD_ACTION = "hold release; fix the feature contract at the source; drop window from training"
DRIFT_ACTION = "verify inputs (contract intact), then check mature cohorts before retraining"


def psi(reference, current, bins=10):
    edges = np.unique(np.quantile(np.asarray(reference, dtype=float), np.arange(1, bins) / bins))
    cuts = np.concatenate(([-np.inf], edges, [np.inf]))
    base = np.bincount(np.searchsorted(cuts, reference, side="right") - 1, minlength=len(cuts) - 1)
    now = np.bincount(np.searchsorted(cuts, current, side="right") - 1, minlength=len(cuts) - 1) + 0.5
    base = base + 0.5
    p, q = base / base.sum(), now / now.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def immediate_signals(window, reference_distance, config):
    limit = config["monitoring"]
    n = len(window)
    load_bad = ~window["load"].between(0.0, 1.0)
    signals = {
        "n": n,
        "contract_violation_pct": float(100.0 * load_bad.mean()) if n else None,
        "missing_feature_pct": float(100.0 * window["rain"].isna().mean()) if n else None,
        "psi_distance": psi(reference_distance, window["distance_km"]) if n else None,
        "rain_share": float(window["rain"].mean()) if n else None,
    }
    signals["data_quality"] = bool(
        (signals["contract_violation_pct"] or 0) > limit["missing_limit_pct"]
        or (signals["missing_feature_pct"] or 0) > limit["missing_limit_pct"]
    )
    signals["drift"] = bool(
        signals["psi_distance"] is not None and signals["psi_distance"] > limit["psi_threshold"]
    )
    return signals


def cohort_quality(frame, prediction_column, as_of, config):
    day = frame["order_at"].dt.floor("D")
    closes_at = (
        day
        + pd.Timedelta(days=config["labels"]["cohort_days"])
        + pd.Timedelta(hours=config["labels"]["arrival_extra_hours"])
    )
    known = frame["label_available_at"] <= pd.Timestamp(as_of)
    rows = []
    for cohort, group in frame.assign(cohort=day, known=known, closes_at=closes_at).groupby("cohort"):
        if pd.Timestamp(as_of) < group["closes_at"].iloc[0]:
            status = "immature"
        elif not group["known"].all():
            status = "incomplete"
        else:
            status = "ready"
        part = metrics(group["delivered_hours"], group[prediction_column]) if status == "ready" else {}
        rows.append(
            {
                "cohort": str(cohort.date()),
                "n": int(len(group)),
                "known": int(group["known"].sum()),
                "status": status,
                "mae_hours": part.get("mae_hours"),
            }
        )
    return pd.DataFrame(rows)


def build_incident_stream(replay, config, rng_seed=2026):
    """Return a copy of the replay period with a contract break and a composition shift."""
    start = pd.Timestamp(config["start"])
    frame = replay.copy()
    day = ((frame["order_at"] - start).dt.days).to_numpy()
    first, last = config["incident"]["contract_break_days"]
    break_mask = (day >= first) & (day <= last)
    frame["load_reported"] = frame["load"]
    frame.loc[break_mask, "load_reported"] = frame.loc[break_mask, "load"] * 100.0
    frame["rain_reported"] = frame["rain"].astype(float)
    frame.loc[break_mask & (day == last), "rain_reported"] = np.nan
    shift_from = config["incident"]["composition_shift_from_day"]
    rng = np.random.default_rng(rng_seed)
    shifted = frame["distance_km"].to_numpy().copy()
    hours = frame["delivered_hours"].to_numpy().copy()
    mask = day >= shift_from
    low, high = config["incident"]["shifted_distance_km"]
    shifted[mask] = rng.uniform(low, high, int(mask.sum()))
    truth = config["truth"]
    noise = rng.normal(0.0, truth["noise_std_hours"], int(mask.sum()))
    hours[mask] = np.clip(
        truth["base_hours"]
        + truth["km_hours"] * shifted[mask]
        + truth["load_hours"] * frame["load_true"].to_numpy()[mask]
        + truth["rain_hours"] * frame["rain"].to_numpy()[mask]
        + noise,
        truth["min_hours"],
        truth["max_hours"],
    )
    frame["distance_km"] = shifted
    frame["delivered_hours"] = hours
    return frame


def run_incident(replay_with_predictions, reference_distance, config):
    limit = config["monitoring"]
    frame = replay_with_predictions.sort_values("order_at").reset_index(drop=True)
    size = limit["window_orders"]
    windows, actions = [], []
    shift_day = config["incident"]["composition_shift_from_day"]
    start = pd.Timestamp(config["start"])
    for index in range(0, len(frame), size):
        window = frame.iloc[index : index + size]
        signals = immediate_signals(
            pd.DataFrame(
                {
                    "load": window["load_reported"],
                    "rain": window["rain_reported"],
                    "distance_km": window["distance_km"],
                }
            ),
            reference_distance,
            config,
        )
        signals["window"] = index // size
        signals["orders_seen"] = index + len(window)
        signals["day"] = int((window["order_at"].iloc[0] - start).days)
        windows.append(signals)
    quality = cohort_quality(frame, "predicted_hours", config["snapshots"]["replay_as_of"], config)
    early = cohort_quality(frame, "predicted_hours", config["snapshots"]["replay_early_as_of"], config)
    shifted = frame[window_day(frame, start) >= shift_day]
    stable = frame[
        (window_day(frame, start) < shift_day)
        & (window_day(frame, start) > config["incident"]["contract_break_days"][1])
    ]
    mature_mae = metrics(shifted["delivered_hours"], shifted["predicted_hours"]) if len(shifted) else {}
    stable_mae = metrics(stable["delivered_hours"], stable["predicted_hours"]) if len(stable) else {}
    far = shifted["distance_km"] >= config["far_route_km"]
    for signals in windows:
        if signals["data_quality"]:
            actions.append(
                {
                    "signal": "data_quality",
                    "window": signals["window"],
                    "observations": signals["orders_seen"],
                    "action": HOLD_ACTION,
                }
            )
        elif signals["drift"] and not any(a["signal"] == "drift" for a in actions):
            actions.append(
                {
                    "signal": "drift",
                    "window": signals["window"],
                    "observations": signals["orders_seen"],
                    "action": DRIFT_ACTION,
                }
            )
    enough = bool(mature_mae and stable_mae)
    change = mature_mae["mae_hours"] - stable_mae["mae_hours"] if enough else None
    decision = (
        "quality_within_tolerance"
        if enough and change <= limit["mae_shift_tolerance_hours"]
        else "needs_retraining_review"
    )
    return {
        "windows": windows,
        "actions": actions,
        "shifted_period": mature_mae,
        "stable_period_after_contract_fix": stable_mae,
        "mae_change_hours": change,
        "far_route_shifted": metrics(shifted.loc[far, "delivered_hours"], shifted.loc[far, "predicted_hours"])
        if far.any()
        else {},
        "decision": decision,
        "cohorts": quality.to_dict("records"),
        "early_cohorts": early.to_dict("records"),
    }


def window_day(frame, start):
    return ((frame["order_at"] - start).dt.days).to_numpy()
