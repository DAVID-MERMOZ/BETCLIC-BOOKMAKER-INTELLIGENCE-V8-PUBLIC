"""Strict promotion gate for experimental hybrid forecasts.

A blend weight is selected on an earlier chronological segment and evaluated
once on a later untouched holdout. The fixed weight must beat both baselines on
Brier and Log Loss and remain within the market ECE tolerance. Passing remains
manual-review only.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("reports/hybrid_market_form_experiment.json")
OUTPUT = Path("reports/model_release_decision.json")
MIN_CHRONOLOGICAL_TEST = 90
MIN_SELECTION_N = 60
MIN_FINAL_HOLDOUT_N = 30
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


def _bootstrap_robustness(final_holdout):
    """Describe whether paired 95% bootstrap intervals favor the candidate.

    This is a review diagnostic only; it never opens the production gate.
    """
    comparisons = (
        final_holdout.get("paired_bootstrap_vs_market"),
        final_holdout.get("paired_bootstrap_vs_team_form"),
    )
    if not all(isinstance(item, dict) and item.get("available") is True
               for item in comparisons):
        return "NOT_AVAILABLE"
    for item in comparisons:
        for key in ("brier_difference_ci_95", "log_loss_difference_ci_95"):
            interval = item.get(key)
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                return "INVALID"
            try:
                upper = float(interval[1])
            except (TypeError, ValueError, OverflowError):
                return "INVALID"
            if upper >= 0:
                return "INCONCLUSIVE"
    return "ROBUST_IMPROVEMENT"


def decide(source=SOURCE):
    decision = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "minimum_chronological_test_n": MIN_CHRONOLOGICAL_TEST,
        "minimum_selection_n": MIN_SELECTION_N,
        "minimum_final_holdout_n": MIN_FINAL_HOLDOUT_N,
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
    final_holdout = report.get("final_holdout") or {}
    bootstrap_robustness = _bootstrap_robustness(final_holdout)

    decision.update({
        "hybrid_status": report.get("status"),
        "chronological_test_n": test_n,
        "market_metrics": market,
        "team_form_metrics": team_form,
        "eligible_blend_weights_vs_market": eligible,
        "eligible_blend_weights": [],
        "calibrated_blend_metrics": calibrated_blends,
        "final_holdout": final_holdout,
        "bootstrap_robustness": bootstrap_robustness,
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

    if not isinstance(final_holdout, dict) or not final_holdout:
        decision["reason"] = "FINAL_CHRONOLOGICAL_HOLDOUT_MISSING"
        return decision
    selection_n = int(final_holdout.get("selection_n") or 0)
    holdout_n = int(final_holdout.get("holdout_n") or 0)
    decision["selection_n"] = selection_n
    decision["final_holdout_n"] = holdout_n
    if selection_n < MIN_SELECTION_N or holdout_n < MIN_FINAL_HOLDOUT_N:
        decision["reason"] = "INSUFFICIENT_SELECTION_OR_FINAL_HOLDOUT_SAMPLE"
        return decision
    if final_holdout.get("passes_all_gates") is not True:
        decision["reason"] = final_holdout.get("reason") or "FINAL_CHRONOLOGICAL_HOLDOUT_FAILED"
        return decision

    try:
        selected_weight = float(final_holdout["selected_weight"])
    except (KeyError, TypeError, ValueError, OverflowError):
        decision["reason"] = "FINAL_HOLDOUT_SELECTED_WEIGHT_INVALID"
        return decision
    if not 0.0 < selected_weight < 1.0 or str(selected_weight) not in calibrated_blends:
        decision["reason"] = "FINAL_HOLDOUT_SELECTED_WEIGHT_NOT_TESTED"
        return decision

    selection_candidate = final_holdout.get("selected_weight_selection_metrics") or {}
    selection_market = final_holdout.get("selection_market_metrics") or {}
    selection_team = final_holdout.get("selection_team_form_metrics") or {}
    holdout_candidate = final_holdout.get("holdout_candidate_metrics") or {}
    holdout_market = final_holdout.get("holdout_market_metrics") or {}
    holdout_team = final_holdout.get("holdout_team_form_metrics") or {}
    metric_groups = (
        selection_candidate, selection_market, selection_team,
        holdout_candidate, holdout_market, holdout_team,
    )
    if not all(_valid_metrics(metrics) for metrics in metric_groups):
        decision["reason"] = "FINAL_HOLDOUT_METRICS_MISSING_OR_INVALID"
        return decision

    try:
        selection_candidate_ece = float(selection_candidate["ece_top_label"])
        selection_market_ece = float(selection_market["ece_top_label"])
        holdout_candidate_ece = float(holdout_candidate["ece_top_label"])
        holdout_market_ece = float(holdout_market["ece_top_label"])
    except (KeyError, TypeError, ValueError, OverflowError):
        decision["reason"] = "FINAL_HOLDOUT_ECE_METRICS_MISSING"
        return decision
    if not all(0.0 <= value <= 1.0 for value in (
        selection_candidate_ece, selection_market_ece,
        holdout_candidate_ece, holdout_market_ece
    )):
        decision["reason"] = "FINAL_HOLDOUT_ECE_METRICS_INVALID"
        return decision

    selection_pass = (
        selection_candidate["brier_score"] < selection_market["brier_score"]
        and selection_candidate["log_loss"] < selection_market["log_loss"]
        and selection_candidate["brier_score"] < selection_team["brier_score"]
        and selection_candidate["log_loss"] < selection_team["log_loss"]
        and selection_candidate_ece <= selection_market_ece + ECE_TOLERANCE_VS_MARKET
    )
    holdout_pass = (
        holdout_candidate["brier_score"] < holdout_market["brier_score"]
        and holdout_candidate["log_loss"] < holdout_market["log_loss"]
        and holdout_candidate["brier_score"] < holdout_team["brier_score"]
        and holdout_candidate["log_loss"] < holdout_team["log_loss"]
        and holdout_candidate_ece <= holdout_market_ece + ECE_TOLERANCE_VS_MARKET
    )
    if not selection_pass:
        decision["reason"] = "SELECTED_WEIGHT_FAILED_SELECTION_SEGMENT_RECHECK"
        return decision
    if not holdout_pass:
        decision["reason"] = "FINAL_CHRONOLOGICAL_HOLDOUT_FAILED_RECHECK"
        return decision

    valid_weights = [selected_weight]
    decision["decision"] = "CANDIDATE_FOR_MANUAL_REVIEW"
    decision["reason"] = (
        "FINAL_CHRONOLOGICAL_HOLDOUT_AND_CALIBRATION_GATES_PASSED_BUT_MANUAL_REVIEW_REQUIRED"
    )
    decision["eligible_blend_weights"] = sorted(set(valid_weights))
    decision["selected_weight"] = selected_weight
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
