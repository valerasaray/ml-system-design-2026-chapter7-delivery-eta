"""One local retraining cycle: candidate versus the running model on the closed test period."""

from src.evaluate import bootstrap_difference, metrics
from src.train import fit_ladder, predict


def run_cycle(config, train_part, test_part, current, name="linear", tolerance=None):
    tolerance = config["retrain"]["mae_tolerance_hours"] if tolerance is None else tolerance
    ladder = fit_ladder(train_part, config["seed"])
    candidate = ladder[name]
    truth = test_part["delivered_hours"].to_numpy(dtype=float)
    baseline = predict(current, test_part)
    proposal = predict(candidate, test_part)
    base_metrics, new_metrics = metrics(truth, baseline), metrics(truth, proposal)
    difference = bootstrap_difference(
        truth, proposal, baseline, test_part["order_at"].dt.floor("D"), reps=200
    )
    passed = bool(new_metrics["mae_hours"] <= base_metrics["mae_hours"] + tolerance)
    return {
        "candidate": name,
        "current_metrics": base_metrics,
        "candidate_metrics": new_metrics,
        "difference": difference,
        "tolerance_mae_hours": tolerance,
        "decision": "promote" if passed else "keep_current",
        "train_rows": int(len(train_part)),
        "test_rows": int(len(test_part)),
    }
