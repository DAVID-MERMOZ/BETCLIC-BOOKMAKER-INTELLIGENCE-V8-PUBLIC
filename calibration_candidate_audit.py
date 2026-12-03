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
    rows = load_walk_forward_oof_forecasts(OOF_PATH)
    result = evaluate_candidates(rows)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/calibration_candidates.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("CALIBRATION_CANDIDATE_AUDIT :", json.dumps(result, sort_keys=True), flush=True)
