"""Compare low-variance calibration candidates on a strict chronological holdout.

This is a diagnostic only: it never changes or persists the production calibrator.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from prediction_feedback_learning import (
    CLASSES, OOF_PATH, _chronological_split, load_walk_forward_oof_forecasts,
    load_completed_forecasts, combine_archived_and_oof_forecasts,
    log_features, metrics, _model_predictions,
)


def softmax(values):
    values = np.asarray(values, dtype=float)
    values = values - np.max(values, axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def temperature_fit(train):
    x = np.asarray([log_features(r["probs"]) for r in train], dtype=float)
    y = np.asarray([CLASSES.index(r["outcome"]) for r in train], dtype=int)

    def objective(log_t):
        t = math.exp(float(log_t))
        p = softmax(x / t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))

    result = minimize_scalar(objective, bounds=(-2.0, 2.0), method="bounded")
    if not result.success or not math.isfinite(result.fun):
        return None
    return math.exp(float(result.x))


def evaluate_fixed_logistic_walk_forward(rows, initial_train_n=50, batch_size=5):
    """Evaluate the already-fixed production C=0.1 calibrator on later unseen folds.

    Every test batch is predicted by a calibrator trained strictly on earlier
    fixtures. Kickoffs are kept intact, and no hyperparameter is selected on
    these test observations. This is diagnostic evidence, not auto-promotion.
    """
    rows = sorted(rows, key=lambda r: (r["kickoff"], str(r["match_id"])))
    if len(rows) <= initial_train_n:
        return {"status": "INSUFFICIENT_ROWS", "n": len(rows),
                "initial_train_n": initial_train_n, "test_n": 0}
    cursor = min(initial_train_n, len(rows))
    # Never split fixtures sharing an identical kickoff at the initial boundary.
    if cursor and cursor < len(rows):
        boundary_kickoff = rows[cursor - 1]["kickoff"]
        while cursor < len(rows) and rows[cursor]["kickoff"] == boundary_kickoff:
            cursor += 1
    train = list(rows[:cursor])
    evaluated = []
    fold_reports = []
    while cursor < len(rows):
        start = cursor
        cutoff = rows[cursor]["kickoff"]
        # Keep all fixtures with the same kickoff in one batch.
        while cursor < len(rows) and rows[cursor]["kickoff"] == cutoff:
            cursor += 1
        while cursor < len(rows) and cursor - start < batch_size:
            next_cutoff = rows[cursor]["kickoff"]
            while cursor < len(rows) and rows[cursor]["kickoff"] == next_cutoff:
                cursor += 1
        test = rows[start:cursor]
        if set(r["outcome"] for r in train) != set(CLASSES):
            train.extend(test)
            continue
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                                   random_state=42)
        model.fit([log_features(r["probs"]) for r in train],
                  [r["outcome"] for r in train])
        raw_probs = [r["probs"] for r in test]
        calibrated_probs = _model_predictions(model, test)
        raw_score = metrics(test, raw_probs)
        calibrated_score = metrics(test, calibrated_probs)
        evaluated.extend((row, raw, calibrated)
                         for row, raw, calibrated in zip(test, raw_probs, calibrated_probs))
        fold_reports.append({
            "train_n": len(train), "test_n": len(test),
            "train_last_kickoff": train[-1]["kickoff"].isoformat(),
            "test_first_kickoff": test[0]["kickoff"].isoformat(),
            "test_last_kickoff": test[-1]["kickoff"].isoformat(),
            "raw": raw_score, "calibrated": calibrated_score,
            "brier_gain": round(raw_score["brier"] - calibrated_score["brier"], 6),
            "logloss_gain": round(raw_score["logloss"] - calibrated_score["logloss"], 6),
        })
        train.extend(test)
    if not evaluated:
        return {"status": "INSUFFICIENT_CLASS_COVERAGE", "n": len(rows),
                "initial_train_n": initial_train_n, "test_n": 0,
                "folds": fold_reports}
    test_rows = [item[0] for item in evaluated]
    raw_all = metrics(test_rows, [item[1] for item in evaluated])
    calibrated_all = metrics(test_rows, [item[2] for item in evaluated])
    brier_gain = raw_all["brier"] - calibrated_all["brier"]
    logloss_gain = raw_all["logloss"] - calibrated_all["logloss"]
    return {
        "status": "ROLLING_WALK_FORWARD_DIAGNOSTIC_ONLY",
        "method": "FIXED_MULTINOMIAL_LOGISTIC_C_0.1",
        "initial_train_n": initial_train_n,
        "test_n": len(test_rows),
        "folds_n": len(fold_reports),
        "raw": raw_all, "calibrated": calibrated_all,
        "brier_gain": round(brier_gain, 6),
        "logloss_gain": round(logloss_gain, 6),
        "passes_both_existing_gates": (
            brier_gain >= 0.002 and logloss_gain >= 0.005
        ),
        "folds": fold_reports,
        "note": "Fixed C=0.1; each fold uses only earlier outcomes; no promotion.",
    }


def evaluate_candidates(rows):
    train, holdout = _chronological_split(rows)
    if len(train) < 50 or len(holdout) < 20 or set(r["outcome"] for r in train) != set(CLASSES):
        return {"status": "INSUFFICIENT_CHRONOLOGICAL_SPLIT", "n": len(rows),
                "train_n": len(train), "holdout_n": len(holdout)}
    raw = metrics(holdout, [r["probs"] for r in holdout])
    candidates = []
    temperature = temperature_fit(train)
    if temperature is not None:
        p = softmax(np.asarray([log_features(r["probs"]) for r in holdout]) / temperature)
        temp_metrics = metrics(holdout, p.tolist())
        candidates.append({"method": "temperature_scaling", "temperature": round(temperature, 6),
                           "metrics": temp_metrics})
    for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=42)
        model.fit([log_features(r["probs"]) for r in train],
                  [r["outcome"] for r in train])
        candidates.append({"method": "multinomial_logistic", "C": c,
                           "metrics": metrics(holdout, _model_predictions(model, holdout))})
    for item in candidates:
        item["brier_gain"] = round(raw["brier"] - item["metrics"]["brier"], 6)
        item["logloss_gain"] = round(raw["logloss"] - item["metrics"]["logloss"], 6)
        item["passes_both_existing_gates"] = (
            item["brier_gain"] >= 0.002 and item["logloss_gain"] >= 0.005
        )
    return {"status": "DIAGNOSTIC_ONLY_NOT_PROMOTED", "n": len(rows),
            "train_n": len(train), "holdout_n": len(holdout),
            "raw_holdout": raw, "candidates": candidates,
            "note": "Candidates are not selected on holdout and none is persisted."}


if __name__ == "__main__":
    oof_rows = load_walk_forward_oof_forecasts(OOF_PATH)
    archived_rows = load_completed_forecasts()
    combined_rows, merge_audit = combine_archived_and_oof_forecasts(
        archived_rows, oof_rows
    )
    result = {
        "status": "DIAGNOSTIC_ONLY_NOT_PROMOTED",
        "dataset_sources": {
            "archived_raw_pre_match_n": len(archived_rows),
            "walk_forward_oof_n": len(oof_rows),
            "merge_audit": merge_audit,
        },
        "oof_only_candidate_holdout": evaluate_candidates(oof_rows),
        "combined_candidate_holdout": evaluate_candidates(combined_rows),
        "oof_only_fixed_method_rolling_walk_forward":
            evaluate_fixed_logistic_walk_forward(oof_rows),
        "combined_fixed_method_rolling_walk_forward":
            evaluate_fixed_logistic_walk_forward(combined_rows),
        "note": (
            "Diagnostic only. Combined evaluation uses the same deduplicated "
            "archive+OOF source as the production feedback trainer. No candidate "
            "is selected or persisted by this script."
        ),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/calibration_candidates.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("CALIBRATION_CANDIDATE_AUDIT :", json.dumps(result, sort_keys=True), flush=True)
