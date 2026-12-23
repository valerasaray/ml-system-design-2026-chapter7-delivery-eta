import pandas as pd
import pytest

from src.features import point_in_time_load
from src.pipeline import load_config
from src.train import calibrate_interval, fit_ladder


@pytest.fixture(scope="session")
def config():
    config = load_config(quick=True)
    config["orders_per_day"] = 600
    return config


@pytest.fixture(scope="session")
def data(config):
    from data.generate import generate

    return generate(config)


@pytest.fixture(scope="session")
def trained(config, data):
    orders, events = data
    orders = orders.copy()
    orders["load"] = point_in_time_load(orders, events, config["decision_delay_seconds"])
    train = orders.loc[orders["label_available_at"] <= pd.Timestamp(config["snapshots"]["train_as_of"])]
    train = train.reset_index(drop=True)
    rest = orders.loc[orders["label_available_at"] <= pd.Timestamp(config["snapshots"]["validation_as_of"])]
    ladder = fit_ladder(train, config["seed"])
    level = config["evaluation"]["interval_level"]
    calibration = rest.tail(300)
    return {
        "orders": orders,
        "train": train,
        "calibration": calibration,
        "ladder": ladder,
        "intervals": {
            name: calibrate_interval(handle, calibration, level) for name, handle in ladder.items()
        },
    }
