import numpy as np
import pandas as pd

from data.generate import generate
from src.features import maturity_mask, point_in_time_load, split_period


def test_generator_is_deterministic(config):
    first, second = generate(config), generate(config)
    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left, right)


def test_labels_of_a_cohort_are_ready_only_after_seven_days_and_an_hour(config, data):
    orders, _ = data
    start = pd.Timestamp(config["start"])
    day = orders.loc[
        (orders["order_at"] >= start + pd.Timedelta(days=3))
        & (orders["order_at"] < start + pd.Timedelta(days=4))
    ]
    closes_at = start + pd.Timedelta(days=10, hours=1)
    assert (day["label_available_at"] <= closes_at).all()
    assert day["label_available_at"].max() > day["order_at"].min() + pd.Timedelta(days=2)
    just_before = day["label_available_at"].max() - pd.Timedelta(seconds=1)
    assert maturity_mask(day, just_before).sum() < len(day)
    assert maturity_mask(day, closes_at).sum() == len(day)


def test_late_event_does_not_change_historical_features(config, data):
    orders, events = data
    delay = config["decision_delay_seconds"]
    observed = point_in_time_load(orders, events, delay)
    extra = events.assign(arrived_at=events["arrived_at"] + pd.Timedelta(days=30), load=1.0 - events["load"])
    with_extra = point_in_time_load(orders, pd.concat([events, extra], ignore_index=True), delay)
    np.testing.assert_array_equal(np.isnan(observed), np.isnan(with_extra))
    np.testing.assert_allclose(observed, with_extra, equal_nan=True)
    arrival = events.merge(orders[["order_id", "order_at"]], on="order_id")
    late = arrival.loc[
        arrival["arrived_at"] - arrival["order_at"] > pd.Timedelta(hours=1),
        ["order_id", "arrived_at", "load"],
    ]
    assert len(late) == len(orders)
    late_only = point_in_time_load(orders, late, delay)
    assert np.isnan(late_only).all()
    known = ~np.isnan(observed)
    assert np.mean(np.abs(orders["load_true"].to_numpy()[known] - observed[known]) > 0.05) > 0.3


def test_training_split_excludes_immature_rows(config, data):
    orders, _ = data
    start = pd.Timestamp(config["start"])
    as_of = pd.Timestamp(config["snapshots"]["train_as_of"])
    part, mature = split_period(orders, config, "train", as_of, include_immature=True)
    assert 0 < (~mature).sum() < 8 * config["orders_per_day"]
    assert (part.loc[~mature, "label_available_at"] > as_of).all()
    assert (part.loc[mature, "label_available_at"] <= as_of).all()
    assert (part.loc[~mature, "order_at"] >= start + pd.Timedelta(days=20)).all()
