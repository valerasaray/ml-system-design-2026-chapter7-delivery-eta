import numpy as np
import pandas as pd

from src.monitor import build_incident_stream, cohort_quality, psi, run_incident
from src.replay import route, simulate


def release_config(config):
    return {**config["release"], "orders_per_minute": 3000, "min_requests_in_window": 1000}


def orders_for(config, minutes=20):
    return [{"user_id": f"u{index:05d}"} for index in range(minutes * 3000)]


def test_routing_is_sticky_and_nested(config):
    assert route("u00001", 0.0) == "v1" and route("u00001", 1.0) == "v2"
    small = {user for user in (f"u{i}" for i in range(4000)) if route(user, 0.05) == "v2"}
    large = {user for user in (f"u{i}" for i in range(4000)) if route(user, 0.5) == "v2"}
    assert small <= large and 0.03 < len(small) / 4000 < 0.07


def test_errors_fault_rolls_back_after_two_windows_and_recovers(config):
    release = release_config(config)
    orders = orders_for(config)
    zeros = {"v1": np.zeros(len(orders)), "v2": np.zeros(len(orders))}
    journal = simulate(orders, zeros, release, kinds=("errors",))
    rollback = next(item for item in journal if item["type"] == "rollback")
    assert rollback["minute"] == 10 and rollback["reasons"] == ["error_rate"]
    assert 1350 < rollback["observations"]["n"] <= 1500 and rollback["observations"]["error_pct"] > 1.0
    assert journal[-1]["outcome"] == "rolled_back" and journal[-1]["active_version"] == "v1"
    recovery = next(item for item in journal if item["type"] == "recovery_confirmed")
    assert recovery["minute"] == 12 and recovery["observations"]["n"] == 3000
    after = [item for item in journal if item["type"] == "window" and item["minute"] > 10]
    assert all(item["stats"]["v2"]["n"] == 0 for item in after)


def test_latency_fault_rolls_back_on_the_latency_rule(config):
    release = release_config(config)
    orders = orders_for(config)
    zeros = {"v1": np.zeros(len(orders)), "v2": np.zeros(len(orders))}
    journal = simulate(orders, zeros, release, kinds=("latency",))
    rollback = next(item for item in journal if item["type"] == "rollback")
    assert rollback["reasons"] == ["latency_p95"] and rollback["minute"] == 13
    assert rollback["observations"]["p95_ms"] > release["p95_limit_ms"]


def test_healthy_candidate_is_promoted_and_small_windows_are_not_passes(config):
    release = release_config(config)
    orders = orders_for(config)
    zeros = {"v1": np.zeros(len(orders)), "v2": np.zeros(len(orders))}
    journal = simulate(orders, zeros, release, kinds=())
    assert journal[-1]["outcome"] == "promoted"
    assert not any(item["type"] == "rollback" for item in journal)
    small = [item for item in journal if item["type"] == "window" and item["stage"] == "canary_5"]
    assert small and all(
        not item["candidate_window"]["enough"] and "passed" not in item["candidate_window"] for item in small
    )


def test_psi_is_zero_for_identical_windows_and_large_for_shifted(config):
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 1000, 5000)
    assert psi(base, base) == 0.0
    assert psi(base, rng.uniform(500, 1000, 5000)) > 0.25


def test_incident_separates_contract_break_from_drift_and_checks_mature_cohorts(config, data):
    orders, _ = data
    start = pd.Timestamp(config["start"])
    first, last = config["periods_days"]["replay"]
    replay = orders.loc[
        (orders["order_at"] >= start + pd.Timedelta(days=first))
        & (orders["order_at"] < start + pd.Timedelta(days=last + 1))
    ].reset_index(drop=True)
    replay["load"] = replay["load_true"]
    stream = build_incident_stream(replay, config)
    stream["predicted_hours"] = stream["delivered_hours"]
    report = run_incident(stream, replay["distance_km"].to_numpy(), config)
    quality = [item for item in report["actions"] if item["signal"] == "data_quality"]
    drift = [item for item in report["actions"] if item["signal"] == "drift"]
    size = config["monitoring"]["window_orders"]
    per_day = config["orders_per_day"] // size
    assert quality[0]["window"] == 3 * per_day and quality[0]["observations"] == (3 * per_day + 1) * size
    assert drift[0]["window"] == 8 * per_day
    assert report["decision"] == "quality_within_tolerance"
    early = pd.DataFrame(report["early_cohorts"])
    assert set(early["status"]) == {"ready", "immature"} and early["status"].eq("immature").sum() >= 1
    final = pd.DataFrame(report["cohorts"])
    assert final["status"].eq("ready").all()


def test_unknown_outcomes_are_not_counted_as_absent(config, data):
    orders, _ = data
    start = pd.Timestamp(config["start"])
    day = orders.loc[
        (orders["order_at"] >= start + pd.Timedelta(days=50))
        & (orders["order_at"] < start + pd.Timedelta(days=51))
    ]
    early = cohort_quality(day, "delivered_hours", start + pd.Timedelta(days=55), config)
    late = cohort_quality(day, "delivered_hours", start + pd.Timedelta(days=58, hours=1), config)
    assert early["status"].eq("immature").all() and early["mae_hours"].isna().all()
    assert late["status"].eq("ready").all() and late["mae_hours"].notna().all()
