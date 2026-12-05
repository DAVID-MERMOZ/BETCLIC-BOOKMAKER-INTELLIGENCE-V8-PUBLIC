"""Strict promotion gate for experimental hybrid forecasts.

A calibrated blend must beat both market-only and team-form-only baselines on
Brier and Log Loss and remain within the ECE tolerance of the market over the
same chronological walk-forward sample. Passing remains manual-review only.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("reports/hybrid_market_form_experiment.json")
OUTPUT = Path("reports/model_release_decision.json")
MIN_CHRONOLOGICAL_TEST = 30
ECE_TOLERANCE_VS_MARKET = 0.02


def _valid_metrics(metrics):
    if not isinstance(metrics, dict):
        return False
    try:
        brier = float(metrics["brier_score"])
        log_loss = float(metrics["log_loss"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return (0.0 <= brier <= 2.0 and log_loss >= 0.0)


def decide(source=SOURCE):
    decision = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "minimum_chronological_test_n": MIN_CHRONOLOGICAL_TEST,
        "production_enabled": False,
        "decision": "BLOCKED",
        "reason": "HYBRID_EVALUATION_REPORT_MISSING",
    }
    if not Path(source).is_file():
        return decision

    report = json.loads(Path(source).read_text(encoding="utf-8"))
    test_n = int(report.get("chronological_test_n") or 0)
    market = report.get("market_metrics") or {}
    team_form = report.get("team_form_metrics") or {}
    blends = report.get("blend_metrics") or {}
    calibrated_blends = report.get("calibrated_blend_metrics") or {}
    eligible = report.get("weights_better_on_both_metrics") or []

    decision.update({
        "hybrid_status": report.get("status"),
        "chronological_test_n": test_n,
        "market_metrics": market,
        "team_form_metrics": team_form,
        "eligible_blend_weights_vs_market": eligible,
        "eligible_blend_weights": [],
        "calibrated_blend_metrics": calibrated_blends,
        "ece_tolerance_vs_market": ECE_TOLERANCE_VS_MARKET,
        "production_enabled": False,
    })

    if test_n < MIN_CHRONOLOGICAL_TEST:
        decision["reason"] = "INSUFFICIENT_CHRONOLOGICAL_TEST_SAMPLE"
        return decision
    if not _valid_metrics(market):
        decision["reason"] = "INVALID_MARKET_BASELINE_METRICS"
        return decision
    if not _valid_metrics(team_form):
        decision["reason"] = "MISSING_OR_INVALID_TEAM_FORM_BASELINE_METRICS"
        return decision

    if not calibrated_blends:
        decision["reason"] = "CALIBRATED_BLEND_METRICS_MISSING"
        return decision
    try:
        market_ece = float(market["ece_top_label"])
    except (KeyError, TypeError, ValueError, OverflowError):
        decision["reason"] = "MISSING_MARKET_ECE_FOR_CALIBRATION_GATE"
        return decision
    if not 0.0 <= market_ece <= 1.0:
        decision["reason"] = "INVALID_MARKET_ECE_FOR_CALIBRATION_GATE"
        return decision

    valid_weights = []
    for weight, metrics in calibrated_blends.items():
        if not _valid_metrics(metrics):
            continue
        try:
            candidate_ece = float(metrics["ece_top_label"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not 0.0 <= candidate_ece <= 1.0:
            continue
        beats_market = (
            float(metrics["brier_score"]) < float(market["brier_score"])
            and float(metrics["log_loss"]) < float(market["log_loss"])
        )
        beats_team_form = (
            float(metrics["brier_score"]) < float(team_form["brier_score"])
            and float(metrics["log_loss"]) < float(team_form["log_loss"])
        )
        calibration_ok = candidate_ece <= market_ece + ECE_TOLERANCE_VS_MARKET
        if beats_market and beats_team_form and calibration_ok:
            try:
                valid_weights.append(float(weight))
            except (TypeError, ValueError, OverflowError):
                continue

    if not valid_weights:
        decision["reason"] = (
            "NO_CALIBRATED_BLEND_MEETS_BRIER_LOGLOSS_AND_ECE_GATES"
        )
        return decision

    decision["decision"] = "CANDIDATE_FOR_MANUAL_REVIEW"
    decision["reason"] = (
        "CHRONOLOGICAL_AND_CALIBRATION_GATES_PASSED_BUT_MANUAL_REVIEW_REQUIRED"
    )
    decision["eligible_blend_weights"] = sorted(set(valid_weights))
    decision["production_enabled"] = False
    return decision


def main():
    result = decide()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("VERROU PRODUCTION : reste ferme jusqu'a validation manuelle.")


if __name__ == "__main__":
    main()
