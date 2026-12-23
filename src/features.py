"""Shared feature assembly used by training and by the serving path."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["distance_km", "log_distance", "load", "rain", "prior_orders_30d"]
CATEGORICAL = ["warehouse"]
FEATURES = NUMERIC + CATEGORICAL
HIDDEN = ["load_true", "delivered_hours", "delivered_at", "label_available_at"]


def build_features(frame):
    features = pd.DataFrame(index=frame.index)
    features["distance_km"] = pd.to_numeric(frame["distance_km"], errors="coerce").astype(float)
    features["log_distance"] = np.log1p(features["distance_km"])
    features["load"] = pd.to_numeric(frame["load"], errors="coerce").astype(float)
    features["rain"] = pd.to_numeric(frame["rain"], errors="coerce").astype(float)
    features["prior_orders_30d"] = pd.to_numeric(frame["prior_orders_30d"], errors="coerce").astype(float)
    features["warehouse"] = frame["warehouse"].astype(str)
    return features[FEATURES]


def point_in_time_load(orders, load_events, decision_delay):
    decision_at = orders["order_at"] + pd.Timedelta(seconds=decision_delay)
    lookup = pd.DataFrame({"order_id": orders["order_id"], "decision_at": decision_at})
    merged = lookup.merge(load_events, on="order_id", how="left")
    merged = merged[merged["arrived_at"] <= merged["decision_at"]]
    merged = merged.sort_values("arrived_at").drop_duplicates("order_id", keep="last")
    observed = orders[["order_id"]].merge(merged[["order_id", "load"]], on="order_id", how="left")
    return observed["load"].to_numpy()


def make_transformer():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def maturity_mask(orders, as_of):
    return (orders["label_available_at"] <= pd.Timestamp(as_of)).to_numpy()


def split_period(orders, config, name, as_of, include_immature=False):
    start, end = period_bounds_local(config, name)
    in_period = (orders["order_at"] >= start) & (orders["order_at"] < end)
    part = orders.loc[in_period].reset_index(drop=True)
    mature = maturity_mask(part, as_of)
    if include_immature:
        return part, mature
    return part.loc[mature].reset_index(drop=True)


def period_bounds_local(config, name):
    start = pd.Timestamp(config["start"])
    first, last = config["periods_days"][name]
    return start + pd.Timedelta(days=int(first)), start + pd.Timedelta(days=int(last) + 1)


def cohort_status(orders, as_of, cohort_days, extra_hours):
    day = orders["order_at"].dt.floor("D")
    closes_at = day + pd.Timedelta(days=cohort_days) + pd.Timedelta(hours=extra_hours)
    known = orders["label_available_at"] <= pd.Timestamp(as_of)
    frame = pd.DataFrame({"cohort": day, "closes_at": closes_at, "known": known})
    rows = []
    for cohort, group in frame.groupby("cohort"):
        if pd.Timestamp(as_of) < group["closes_at"].iloc[0]:
            status = "immature"
        elif not group["known"].all():
            status = "incomplete"
        else:
            status = "ready"
        rows.append(
            {
                "cohort": str(cohort),
                "n": int(len(group)),
                "known": int(group["known"].sum()),
                "status": status,
            }
        )
    return pd.DataFrame(rows)
