"""Shadow mode, sticky canary share and automatic rollback on a reproducible stream."""

import hashlib
import math


def route(user_id, share):
    bucket = int.from_bytes(hashlib.sha256(user_id.encode("utf-8")).digest()[:8], "big") / 2**64
    return "v2" if bucket < share else "v1"


def _hash_unit(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") / 2**32


def stage_for(minute, config):
    start = config["stages"]["shadow_minutes"]
    canary5_end = start + config["stages"]["canary5_minutes"]
    canary50_end = canary5_end + config["stages"]["canary50_minutes"]
    full_end = canary50_end + config["stages"]["full_minutes"]
    if minute < start:
        return "shadow", 0.0
    if minute < canary5_end:
        return "canary_5", 0.05
    if minute < canary50_end:
        return "canary_50", 0.50
    if minute < full_end:
        return "full", 1.0
    return "tail", 1.0


def p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def window_stats(rows):
    errors = sum(row["error"] for row in rows)
    return {
        "n": len(rows),
        "errors": errors,
        "error_pct": 100.0 * errors / len(rows) if rows else None,
        "p95_ms": p95([row["latency_ms"] for row in rows]),
    }


def within_limits(stats, config):
    return (
        stats["n"] >= config["min_requests_in_window"]
        and stats["error_pct"] <= config["error_limit_pct"]
        and stats["p95_ms"] <= config["p95_limit_ms"]
    )


def evaluate_candidate(stats, config):
    enough = stats["n"] >= config["min_requests_in_window"]
    return {
        "enough": enough,
        "error_bad": bool(enough and stats["error_pct"] > config["error_limit_pct"]),
        "latency_bad": bool(enough and stats["p95_ms"] > config["p95_limit_ms"]),
    }


def simulate(orders, predictions, config, kinds=("errors", "latency")):
    """orders: replay rows ordered by time with user_id; predictions: {version: array aligned}."""
    faults = config["faults"]
    per_minute = config["orders_per_minute"]
    rolled_back = False
    streak = {"errors": 0, "latency": 0}
    stable_streak = 0
    journal = [{"type": "start", "versions": sorted(predictions), "active_version": "v1"}]
    for minute in range(math.ceil(len(orders) / per_minute)):
        stage, share = stage_for(minute, config)
        if rolled_back:
            share = 0.0
            stage = "after_rollback"
        journal.append({"type": "stage", "minute": minute, "stage": stage, "share": share})
        window = {"v1": [], "v2": []}
        shadow_diffs = []
        for position in range(minute * per_minute, min((minute + 1) * per_minute, len(orders))):
            assigned = route(orders[position]["user_id"], share)
            if stage == "shadow":
                assigned = "v1"
                shadow_diffs.append(abs(predictions["v2"][position] - predictions["v1"][position]))
            latency = config["healthy_latency_ms"][assigned] + 3.0 * _hash_unit(f"lat{position}")
            error = False
            if assigned == "v2":
                if "errors" in kinds and faults["error_minutes"][0] <= minute < faults["error_minutes"][1]:
                    error = _hash_unit(f"err{position}") < faults["error_rate"]
                if (
                    "latency" in kinds
                    and faults["latency_minutes"][0] <= minute < faults["latency_minutes"][1]
                ):
                    latency = faults["latency_ms"]
            window[assigned].append({"error": error, "latency_ms": latency})
        stats = {version: window_stats(rows) for version, rows in window.items()}
        entry = {"type": "window", "minute": minute, "stage": stage, "stats": stats}
        if shadow_diffs:
            entry["shadow_mean_abs_diff_hours"] = sum(shadow_diffs) / len(shadow_diffs)
        journal.append(entry)
        if share > 0:
            verdict = evaluate_candidate(stats["v2"], config)
            entry["candidate_window"] = verdict
            streak["errors"] = streak["errors"] + 1 if verdict["error_bad"] else 0
            streak["latency"] = streak["latency"] + 1 if verdict["latency_bad"] else 0
            reasons = [
                name
                for name, key in (("error_rate", "errors"), ("latency_p95", "latency"))
                if streak[key] >= config["consecutive_windows"]
            ]
            if reasons:
                rolled_back = True
                streak = {"errors": 0, "latency": 0}
                journal.append(
                    {
                        "type": "rollback",
                        "minute": minute,
                        "reasons": reasons,
                        "rule": "two consecutive windows with >= min requests outside limits",
                        "min_requests_in_window": config["min_requests_in_window"],
                        "observations": stats["v2"],
                        "active_version": "v1",
                    }
                )
        elif rolled_back and not any(item.get("type") == "recovery_confirmed" for item in journal):
            stable_streak = stable_streak + 1 if within_limits(stats["v1"], config) else 0
            if stable_streak >= config["consecutive_windows"]:
                journal.append({"type": "recovery_confirmed", "minute": minute, "observations": stats["v1"]})
    stages_reached = [item["stage"] for item in journal if item.get("type") == "stage"]
    outcome = "rolled_back" if rolled_back else "promoted" if "full" in stages_reached else "v1_only"
    journal.append({"type": "end", "outcome": outcome, "active_version": "v1" if rolled_back else "v2"})
    return journal
