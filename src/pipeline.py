"""One command: data, model ladder, evaluation, artifact, benchmark, release, monitoring, retraining."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from data.generate import DATA_DIR, read_load_events, read_orders, sha256, write
from src import benchmark as benchmark_module
from src import replay as replay_module
from src.evaluate import bootstrap_difference, interval_report, metrics, slice_report, to_markdown
from src.features import point_in_time_load, split_period
from src.monitor import build_incident_stream, run_incident
from src.retrain import run_cycle
from src.service import ModelRegistry
from src.train import (
    LADDER,
    bundle_is_compatible,
    calibrate_interval,
    fit_ladder,
    make_bundle,
    predict,
    save_bundle,
)

CONFIG_PATH = Path("configs/delivery.json")


def load_config(quick):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if quick:
        config["orders_per_day"] = 300
        config["users"] = 180
        config["release"]["orders_per_minute"] = 300
        config["monitoring"]["window_orders"] = 300
        config["release"]["min_requests_in_window"] = 100
        config["evaluation"]["bootstrap_reps"] = 200
    return config


def load_data(config, regenerate):
    if regenerate or not (DATA_DIR / "orders.csv").exists():
        write(config)
    checksums = json.loads((DATA_DIR / "checksums.json").read_text(encoding="utf-8"))
    actual = {name: sha256(DATA_DIR / name) for name in checksums}
    orders = read_orders()
    events = read_load_events()
    orders["load"] = point_in_time_load(orders, events, config["decision_delay_seconds"])
    return orders, {"expected": checksums, "actual": actual, "match": checksums == actual}


def run(quick=False, regenerate=False, artifacts="artifacts", reports="reports"):
    artifacts, reports = Path(artifacts), Path(reports)
    reports.mkdir(parents=True, exist_ok=True)
    config = load_config(quick)
    orders, checksums = load_data(config, regenerate)
    snapshots = config["snapshots"]
    splits, excluded = {}, {}
    for name in ("train", "validation", "test", "replay"):
        part, mature = split_period(orders, config, name, snapshots[f"{name}_as_of"], include_immature=True)
        excluded[name] = int((~mature).sum())
        splits[name] = part.loc[mature].reset_index(drop=True)
    train, validation, test, replay_part = (
        splits[name] for name in ("train", "validation", "test", "replay")
    )
    bounds = {}
    start = pd.Timestamp(config["start"])
    for name, (first, last) in config["periods_days"].items():
        part = splits[name]
        bounds[name] = {
            "days": [first, last],
            "rows": int(len(part)),
            "excluded_immature": excluded[name],
            "as_of": snapshots[f"{name}_as_of"],
            "first_order_at": str(part["order_at"].min()) if len(part) else None,
            "last_order_at": str(part["order_at"].max()) if len(part) else None,
        }

    ladder = fit_ladder(train, config["seed"])
    level = config["evaluation"]["interval_level"]
    validation_start = start + pd.Timedelta(days=config["periods_days"]["validation"][0])
    calib_mask = (validation["order_at"] < validation_start + pd.Timedelta(days=3)).to_numpy()
    calibration, selection = (
        validation.loc[calib_mask].reset_index(drop=True),
        validation.loc[~calib_mask].reset_index(drop=True),
    )
    truth_test = test["delivered_hours"].to_numpy(dtype=float)
    rows, handles, bundles = [], {}, {}
    for name in LADDER:
        interval = calibrate_interval(ladder[name], calibration, level)
        select_metrics = metrics(selection["delivered_hours"], predict(ladder[name], selection))
        test_metrics = metrics(truth_test, predict(ladder[name], test))
        handles[name] = {**ladder[name], "interval": interval}
        bundles[name] = make_bundle(name, ladder[name], interval, config, len(train))
        rows.append(
            {
                "model": name,
                "select_mae_hours": select_metrics["mae_hours"],
                "test_mae_hours": test_metrics["mae_hours"],
                "test_underestimation_hours": test_metrics["underestimation_hours"],
                "test_rmse_hours": test_metrics["rmse_hours"],
                "test_n": test_metrics["n"],
            }
        )
    table = pd.DataFrame(rows)
    chosen_name = str(table.sort_values("select_mae_hours").iloc[0]["model"])
    runner_up = "boosting" if chosen_name == "linear" else "linear"
    for name in LADDER:
        save_bundle(bundles[name], artifacts)
    chosen = bundles[chosen_name]
    evaluation = {
        "ladder": rows,
        "chosen": chosen_name,
        "reason": "lowest MAE on the selection half of validation; test opened once afterwards",
        "bootstrap_difference_vs_constant": bootstrap_difference(
            truth_test,
            predict(chosen, test),
            predict(bundles["constant"], test),
            test["order_at"].dt.floor("D"),
            reps=config["evaluation"]["bootstrap_reps"],
            seed=config["seed"],
        ),
        "slices": slice_report(test, truth_test, predict(chosen, test), config["far_route_km"]),
        "interval": interval_report(truth_test, predict(chosen, test), chosen["interval"]),
        "interval_calibration_rows": int(len(calibration)),
        "selection_rows": int(len(selection)),
        "validation_rows": int(len(validation)),
    }
    predictions = {name: predict(bundles[name], replay_part) for name in (chosen_name, runner_up)}
    release_orders = replay_part[["user_id"]].to_dict("records")
    release = {}
    for scenario, kinds in (("healthy", ()), ("errors", ("errors",)), ("latency", ("latency",))):
        journal = replay_module.simulate(
            release_orders,
            {"v1": predictions[chosen_name], "v2": predictions[runner_up]},
            config["release"],
            kinds=kinds,
        )
        with (reports / f"release_{scenario}.jsonl").open("w", encoding="utf-8") as handle:
            for item in journal:
                handle.write(json.dumps(item) + "\n")
        release[scenario] = {
            "outcome": journal[-1]["outcome"],
            "events": [item for item in journal if item["type"] in ("rollback", "recovery_confirmed")],
            "insufficient_candidate_windows": [
                item["minute"]
                for item in journal
                if item.get("candidate_window") and not item["candidate_window"]["enough"]
            ],
            "shadow_mean_abs_diff_hours": [
                round(item["shadow_mean_abs_diff_hours"], 4)
                for item in journal
                if "shadow_mean_abs_diff_hours" in item
            ],
        }
    registry = ModelRegistry()
    registry.register(bundles[chosen_name])
    registry.register(bundles[runner_up])
    registry.activate(bundles[runner_up]["version"])
    restored = registry.rollback()
    release["artifact_set_after_rollback"] = {
        "active_version": restored["version"],
        "compatible": bundle_is_compatible(restored),
        "same_bundle_object": restored is bundles[chosen_name],
        "model_and_transformer_from_one_bundle": restored["transformer"]
        is handles[chosen_name]["transformer"],
    }
    incident = build_incident_stream(replay_part, config)
    incident["predicted_hours"] = predict(chosen, incident)
    monitoring = run_incident(incident, train["distance_km"].to_numpy(), config)
    bench = benchmark_module.run(
        chosen,
        config,
        folder=reports,
        warmup=50 if quick else 200,
        repeats=300 if quick else 3000,
        service_repeats=100 if quick else 600,
        load_seconds=5 if quick else 30,
    )
    retraining = run_cycle(
        config, pd.concat([train, validation], ignore_index=True), test, chosen, name=chosen_name
    )
    result = {
        "quick": quick,
        "code_version": chosen["code_version"],
        "config_hash": chosen["config_hash"],
        "data_checksums": checksums,
        "splits": bounds,
        "evaluation": evaluation,
        "release": release,
        "monitoring": monitoring,
        "benchmark": bench,
        "retraining": retraining,
        "artifact_files": sorted(p.name for p in artifacts.glob("*.joblib")),
    }
    (reports / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    manifest = {
        "active_version": chosen["version"],
        "code_version": chosen["code_version"],
        "config_hash": chosen["config_hash"],
        "data_checksums": checksums,
        "train_rows": chosen["train_rows"],
        "interval": chosen["interval"],
        "files": result["artifact_files"],
    }
    (artifacts / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tables = [
        "## Ladder (validation select half / closed test)",
        "",
        to_markdown(
            rows,
            [
                "model",
                "select_mae_hours",
                "test_mae_hours",
                "test_underestimation_hours",
                "test_rmse_hours",
                "test_n",
            ],
        ),
        "",
        "## Slices on test (chosen model)",
        "",
        to_markdown(
            [{"slice": name, **values} for name, values in evaluation["slices"].items()],
            ["slice", "n", "mae_hours", "underestimation_hours", "overestimation_hours"],
        ),
        "",
        "## Cohorts of the incident stream at the final snapshot",
        "",
        to_markdown(monitoring["cohorts"], ["cohort", "n", "known", "status", "mae_hours"]),
    ]
    (reports / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--workdir", default=".")
    args = parser.parse_args()
    os.chdir(args.workdir)
    result = run(
        quick=args.quick,
        regenerate=args.regenerate,
        artifacts="quick/artifacts" if args.quick else "artifacts",
        reports="quick/reports" if args.quick else "reports",
    )
    print(
        json.dumps(
            {
                "chosen": result["evaluation"]["chosen"],
                "release": {
                    name: result["release"][name]["outcome"] for name in ("healthy", "errors", "latency")
                },
                "retraining": result["retraining"]["decision"],
                "monitoring": result["monitoring"]["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
